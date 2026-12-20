"""Chop a compilation video into single-camera shots.

    python -m replay4d.split footage/my-play.mp4

Writes footage/<name>/shot_NNN.mp4, shots.csv (frame ranges + times) and contact.jpg
(first / middle / last frame of every shot) to eyeball which shots are the same play.

A hard cut is a big jump in color histogram between neighbouring frames, or a smaller one if the picture itself
also jumps: two angles of one field share their colors. Wipes and dissolves
change slowly, so we also compare each frame with the one GAP frames back; frames inside such a
transition are blends of two cameras, useless for measurement, and are dropped.
"""
import csv
import os
import sys
import cv2
import numpy as np

HARD, GAP, MIN_LEN = 0.4, 8, 15   # Bhattacharyya distance for a cut; gradual window; shortest shot kept (frames)


JUMP = 30     # gray levels: mean change of the blurred picture that makes 3/4 of HARD enough


def hist(f):
    h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h)


def dist(a, b):
    return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def look(f):
    """What find_shots needs of a frame: its colors, and a tiny blurred copy."""
    return hist(f), cv2.GaussianBlur(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA), (0, 0), 2).astype(np.float32)


def find_shots(looks):
    n, hs = len(looks), [h for h, _ in looks]
    jump = [0] + [np.abs(a - b).mean() for (_, a), (_, b) in zip(looks, looks[1:])]
    hard = [i for i in range(1, n) if dist(hs[i - 1], hs[i]) > HARD * (0.75 if jump[i] > JUMP else 1)]
    bad = np.zeros(n, bool)
    for i in range(GAP, n):
        # big change across the window but no hard cut inside it -> gradual transition
        if dist(hs[i - GAP], hs[i]) > HARD and not any(i - GAP < c <= i for c in hard):
            bad[i - GAP + 1:i] = True
    shots, start = [], 0
    for i in range(1, n + 1):
        if i == n or i in hard or bad[i] != bad[i - 1]:
            if not bad[start] and i - start >= MIN_LEN:
                shots.append((start, i - 1))
            start = i
    return shots


def main(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    hs = []
    while (ok := cap.read())[0]:
        hs.append(look(ok[1]))
    if not hs:
        raise SystemExit(f"cannot read any frames from {path}")
    shots = find_shots(hs)
    if not shots:
        raise SystemExit(f"no shot in {path} lasts {MIN_LEN} frames or more")

    out = os.path.splitext(path)[0]
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(path)
    W, H = int(cap.get(3)), int(cap.get(4))
    thumbs, k, writer, i = [], 0, None, 0
    keep = {f: s for s, (a, b) in enumerate(shots) for f in (a, (a + b) // 2, b)}
    while (ok := cap.read())[0]:
        f = ok[1]
        if k < len(shots) and i == shots[k][0]:
            writer = cv2.VideoWriter(f"{out}/shot_{k:03d}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if writer and k < len(shots) and shots[k][0] <= i <= shots[k][1]:
            writer.write(f)
            if i in keep:
                t = cv2.resize(f, (320, 180))
                cv2.putText(t, f"{k:03d} f{i} {i / fps:.1f}s", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                thumbs.append(t)
            if i == shots[k][1]:
                writer.release(); writer = None; k += 1
        i += 1

    with open(f"{out}/shots.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shot", "first_frame", "last_frame", "start_s", "end_s", "frames"])
        for s, (a, b) in enumerate(shots):
            w.writerow([s, a, b, round(a / fps, 2), round(b / fps, 2), b - a + 1])
    rows = [np.hstack(thumbs[j:j + 3]) for j in range(0, len(thumbs), 3)]
    cv2.imwrite(f"{out}/contact.jpg", np.vstack(rows))
    print(f"{len(shots)} shots from {i} frames at {fps:.2f} fps -> {out}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else sys.exit(__doc__))

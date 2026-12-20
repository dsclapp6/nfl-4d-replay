"""Draw a play as if three cameras had filmed it, then measure it with the real footage steps.

    python -m replay4d.drawn            # 8 plays, and how far off the answers are
    python -m replay4d.drawn --runs 1   # quicker

A red ball crosses the goal line by a pylon, at a moment and height known exactly. It is drawn the way
broadcasts show it: 640 x 360, a far live camera and two slow-motion replays at unknown speeds, joined into
one video. Then split, calib, track, ball, sync and the ball path of body.py run as they do on real footage.

shortcut: no players, graphics or motion blur, and the "marked" points are the truth plus 1.5 px. This is the
best case; real footage does worse. Finding people (people.py) is not covered.
"""
import argparse
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path
import cv2
import numpy as np
from replay4d import ball, body, call, calib, corner, geom, split, sync, track, video

SIZE, FPS, CROSS = (640, 360), 30.0, 170.0      # the ball's center is over the front of the goal line at live frame 170
MARK_PX, CELL = 1.5, 0.008                      # marking error (px), size of one pixel of the painted ground (m)
GROUND = (-12.0, -8.0, 24.0, 18.0)              # x0, y0, x1, y1 of the painted ground, m
# position, focal length (px), shot frame = c + rate * live frame, live frames filmed, half the ball's size in px or
# None, color balance (every camera has its own)
CAMERAS = [((24, 100, 22), 8000, 0.0, 1.0, (150, 180), None, (1, 1, 1)),
           ((-12, 23, 7), 2100, -290.0, 1.9, (154, 179), None, (0.75, 1, 1.25)),
           ((1.5, -6.5, 2.2), 700, -700.0, 4.4, (158, 179), [8, 8], (1.3, 1.1, 0.8))]


def ball_at(T):
    s = (np.asarray(T, float) - CROSS) / FPS
    return np.stack([-4 * s + 0.8 * s * s, 0.35 - 1.5 * s, 0.9 - 1.8 * s - 2 * s * s], -1)


def painted_ground(offset, rng):
    """The corner from straight above: mown grass with a texture that can be followed, and the paint."""
    x0, y0, x1, y1 = GROUND
    shape = int((y1 - y0) / CELL), int((x1 - x0) / CELL)
    grain = sum(cv2.resize(rng.normal(0, a, (shape[0] // n, shape[1] // n)), shape[::-1]) for a, n in ((14, 8), (12, 30)))
    img = np.array([60, 110, 55]) + grain[..., None]
    h, (shift, gap) = 2 * corner.IN, offset
    stripes = [(x0, -corner.BORDER, x1, 0), (-corner.GL_W, 0, 0, y1)]
    stripes += [(k * corner.YD + shift - h, gap, k * corner.YD + shift + h, y1 if k % 5 == 0 else gap + corner.MARK_LEN)
                for k in range(1, 26)]
    px = lambda v: int(round(v / CELL))
    for a, b, c, d in stripes:
        img[px(b - y0):px(d - y0), px(a - x0):px(c - x0)] = 235
    return np.clip(img, 0, 255).astype(np.uint8)


def picture(P, ground, X, balance, rng):
    """One frame: ground, pylon, ball, a little blur and noise. Drawn at double size, then halved."""
    P2 = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]) @ P     # pixel i becomes pixels 2i and 2i + 1
    W, H = 2 * SIZE[0], 2 * SIZE[1]
    M = P2[:, [0, 1, 3]] @ np.array([[CELL, 0, GROUND[0] + CELL / 2], [0, CELL, GROUND[1] + CELL / 2], [0, 0, 1]])
    img = cv2.warpPerspective(ground, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(60, 110, 55))
    back = np.linalg.inv(M)                                   # above the horizon there is no ground
    img[np.einsum("j,jhw->hw", back[2], np.stack([*np.meshgrid(np.arange(W), np.arange(H)), np.ones((H, W))])) < 0] = (150, 140, 130)
    p, h, C = corner.PYLON, corner.PYLON_H, -np.linalg.solve(P[:, :3], P[:, 3])
    sides = [((0, 0), (0, -p), 1.0), ((-p, 0), (-p, -p), 1.0), ((0, 0), (-p, 0), 0.85), ((0, -p), (-p, -p), 0.85)]
    faces = [(np.array([(*a, 0), (*b, 0), (*b, h), (*a, h)]), shade) for a, b, shade in sides]
    faces.append((np.array([(0, 0, h), (0, -p, h), (-p, -p, h), (-p, 0, h)]), 1.1))
    for quad, shade in sorted(faces, key=lambda f: -np.linalg.norm(f[0].mean(0) - C)):
        cv2.fillPoly(img, [np.round(geom.project(P2, quad)[0] * 16).astype(np.int32)],
                     tuple(shade * np.array([20, 125, 230])), cv2.LINE_AA, 4)
    (u, v), depth = (a[0] for a in geom.project(P2, X[None]))
    r = 2 * sync.focal(P, SIZE) * call.BALL.mean() / depth
    at = lambda du: (int(round((u + du) * 16)), int(round(v * 16)))
    cv2.circle(img, at(0), int(r * 16), (35, 35, 165), -1, cv2.LINE_AA, 4)
    if r > 10:                                                # close up, the ball has seams to follow
        for side in (-0.45, 0.45):
            cv2.ellipse(img, at(side * r), (int(r * 2), int(r * 11)), 0, 0, 360, (60, 60, 235), -1, cv2.LINE_AA, 4)
    img = cv2.GaussianBlur(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), (0, 0), 0.6)
    return np.clip(img * balance + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def marks(P, offset, rng, flip):
    """What a person would mark in this picture: every landmark in view, MARK_PX off."""
    pts = {}
    for name, kind, d in corner.landmarks():
        if name.startswith("yard numbers"):                   # not drawn
            continue
        if kind.endswith("line"):
            X = d[0] + np.outer(np.linspace(-6, 9, 300), d[1] - d[0])
        else:
            X = d[None]
        uv = geom.project(P, X + ([*offset, 0] if kind[0] == "g" else [0, 0, 0]))[0][geom.visible(P, X, SIZE)]
        uv = uv[[len(uv) // 20, -len(uv) // 20]] if kind.endswith("line") and len(uv) > 30 else uv
        if len(uv) and (kind[-2:] == "pt" or len(uv) == 2):
            pts[name] = flip(uv + rng.normal(0, MARK_PX, uv.shape)).tolist()
    return pts


def film(folder, seed):
    """Draw the play into <folder>/play.mp4. Returns, per camera: true matrices, marks, clock, ball marks."""
    rng = np.random.default_rng(seed)
    offset = np.array([rng.uniform(-0.15, 0.15), rng.uniform(0.05, 0.25)])       # no two fields have their yard marks in the same place
    ground, mirror, shots = painted_ground(offset, rng), seed % 2 == 1, []
    flip = lambda uv: uv * [-1, 1] + [SIZE[0] - 1, 0] if mirror else uv      # seen in a mirror, it is the other corner
    out = cv2.VideoWriter(str(folder / "play.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for C, f, c, m, (first, last), half, balance in CAMERAS:
        if shots:                                             # the live shot is the clock the replays are timed against
            c, m = c + rng.uniform(-9, 9), m * rng.uniform(0.95, 1.05)
        frames = np.arange(int(np.ceil(c + m * first)), int(c + m * last))
        live, Ps = (frames - c) / m, []
        for T in live:
            look = np.array([0.6, 0.5, 0.35]) + 0.35 * (ball_at(T) - ball_at(CROSS)) * [1, 1, 0.5]       # follows the ball, loosely
            Ps.append(geom.P_of(*geom.look_at(C, look, f * (1 + 0.004 * (T - CROSS)), SIZE)))
            img = picture(Ps[-1], ground, ball_at(T), balance, rng)
            out.write(img[:, ::-1] if mirror else img)
        key = len(frames) // 2
        ball_marks = [[k, *flip(geom.project(Ps[k], ball_at(live[k])[None])[0][0]).tolist()] for k in (key // 2, key, key + key // 2)]
        shots.append(dict(P=np.array(Ps), live=live, key=key, half=half, points=marks(Ps[key], offset, rng, flip), ball=ball_marks, clock=(c - frames[0], m)))
    out.release()
    return shots, offset, flip


def measure(folder, seed):
    """Draw a play, run every step on it, compare with the truth."""
    folder = Path(folder)
    shots, offset, flip = film(folder, seed)
    split.main(str(folder / "play.mp4"))
    d = folder / "play"
    names = [f"shot_{i:03d}" for i in range(len(shots))]
    found = [len(list(video.read_all(d / f"{n}.mp4"))) for n in names if (d / f"{n}.mp4").exists()]
    assert found == [len(s["live"]) for s in shots], f"cuts in the wrong places: {found}"
    cals = []
    for n, s in zip(names, shots):
        cals.append(str(d / f"{n}.f{s['key']}.clicks.json"))
        json.dump(dict(video=str(d / f"{n}.mp4"), frame=s["key"], size=SIZE, points=s["points"]), open(cals[-1], "w"))
    play = d / "play.json"
    json.dump(dict(title="drawn", shots={n: dict(ball=s["ball"], ball_half=s["half"]) for n, s in zip(names, shots)}), open(play, "w"))
    calib.main(cals)
    track.main([c.replace("clicks", "calib") for c in cals])
    ball.main(play)
    sync.main(play)

    seen, clocks = sync.load(play), sync.load_clocks(d / "sync.json")
    near = np.array([[0, 0, 0], [0, 0, corner.PYLON_H], [0, 2, 0], [corner.YD + offset[0], offset[1], 0]])
    camera_px, rate = [], []
    for q, s in zip(seen, shots):
        assert list(q.cam_frames) == list(range(len(s["live"]))), f"{q.name}: camera lost"
        camera_px.append(max(np.linalg.norm(flip(geom.project(a, near)[0]) - geom.project(b, near)[0], axis=1).max()
                             for a, b in zip(s["P"], q.P)))
        rate.append(clocks[q.name].rate(s["key"]) / s["clock"][1] - 1)
    t0 = shots[0]["live"][0]                                  # the first shot's frame 0 is this live frame
    times = np.arange(8, len(shots[0]["live"]) - 4, body.STEP)
    views = body.Views(seen, {q.name: (q.frames, q.uv[:, None], np.ones((len(q.frames), 1))) for q in seen})
    X = body.solve(views, clocks, times, 1, False)[:, 0]
    when, how, _ = call.ball_scores(times, X, np.ones(len(times), bool))
    fine = np.linspace(CROSS - 10, CROSS, 10001)              # the ball's front, not its center, makes the score
    truth = np.interp(0, call.BALL[0] - ball_at(fine)[:, 0], fine)
    at = np.array([np.interp(truth - t0, times, X[:, k]) for k in range(3)])
    assert how == "plane", how
    return dict(frames=when + t0 - truth, off=100 * (at - ball_at(truth)), camera_px=max(camera_px),
                rate=100 * np.abs(rate).max(), offset=100 * np.abs(seen[0].offset - offset).max())


def snap_error(seed):
    """How far (px, worst camera) the paint fit puts the ground 2 m along the goal line from where it is."""
    with tempfile.TemporaryDirectory() as folder:
        shots, _, flip = film(Path(folder), seed)
        frames, first, many, images = video.read_all(Path(folder) / "play.mp4"), 0, [], []
        for i, s in enumerate(shots):
            many.append(dict(video=str(i), frame=s["key"], size=SIZE, points=s["points"]))
            images.append(frames[first + s["key"]])
            first += len(s["live"])
    spot = np.array([[0.0, 2, 0]])
    return max(np.linalg.norm(flip(geom.project(s["P"][s["key"]], spot)[0])
                              - geom.project(geom.P_of(*calib.pose_of(cal)), spot @ calib.world_flip(cal["mirror"]))[0])
               for s, (cal, _) in zip(shots, calib.solve(many, images)))


def run(seed, quiet=True):
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO() if quiet else None):
        return measure(folder, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--keep", help="draw one play into this folder and show every step's output")
    a = ap.parse_args()
    if a.keep:
        os.makedirs(a.keep, exist_ok=True)
        return print(measure(a.keep, 0))
    if a.runs < 1:
        ap.error("--runs must be at least 1")
    print("play  crossing time   ball downfield   sideways   height   replay speed   cameras")
    rows = []
    for seed in range(a.runs):
        r = run(seed)
        rows.append([r["frames"], *r["off"], r["rate"], r["camera_px"]])
        print("{:3d}   {:+7.2f} frames {:+9.1f} cm {:+9.1f} cm {:+6.1f} cm {:9.2f}% off {:6.2f} px".format(seed, *rows[-1]), flush=True)
    size = np.abs(rows)
    for name, v in (("typical", np.median(size, 0)), ("worst", size.max(0))):
        print("{:8}{:5.2f} frames {:9.1f} cm {:9.1f} cm {:6.1f} cm {:9.2f}% off {:6.2f} px".format(name, *v))


if __name__ == "__main__":
    main()

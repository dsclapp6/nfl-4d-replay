"""Follow the ball through every shot of a play.

    python -m replay4d.ball footage/my-play/play.json

play.json lists the shots (the live one first) and a few frames where the ball's center was marked:
    {"title": "...", "shots": {"shot_000": {"ball": [[frame, u, v], ...], "ball_half": [w, h]}, ...}}
Between two marks the ball is followed from both, and the two tracks are blended, so each mark corrects
the drift of the other. Outside the marks it is followed until the match is lost, rather than guessed.
With ball_half (half its size in px) the ball's own texture is followed. Without it the ball is too small
for that, and the red/brown blob nearest the predicted position is taken: the glove and ball together.

shortcut: the color test assumes a red glove or a clearly brown ball; other plays need their own range.
shortcut: the blob's middle is behind the ball's, about 10 cm from its front. The close-ups outvote it, and call.py
counts it as doubt.

Saves <shot>.ball.npz: frames, uv (n,2).
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from replay4d import video

SEARCH = 0.08        # search radius, fraction of image width
MIN_AREA = 6         # px


def red_mask(img):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (((h[..., 0] <= 5) | (h[..., 0] >= 170)) & (h[..., 1] > 100) & (h[..., 2] > 60)).astype(np.uint8)


def follow(F, frames, seed):
    pos, vel, out, areas = np.array(seed, float), np.zeros(2), {}, []
    R = SEARCH * F[0].shape[1]
    for f in frames:
        guess = pos + vel
        n, lab, stats, cen = cv2.connectedComponentsWithStats(red_mask(F[f]))
        ok = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA]
        if not ok:
            break
        i = min(ok, key=lambda i: np.linalg.norm(cen[i] - guess))
        if np.linalg.norm(cen[i] - guess) > R:
            break
        area = stats[i, cv2.CC_STAT_AREA]
        if len(areas) >= 3 and not 0.4 < area / np.median(areas[-5:]) < 2.5:
            break      # blob suddenly changed size: hand hidden, tracker jumped to another red thing
        areas.append(area)
        vel = 0.5 * vel + 0.5 * (cen[i] - pos) if out else vel   # smoothed velocity
        pos = cen[i]
        out[f] = pos.copy()
    return out


def follow_template(F, frames, seed, half, search=25, min_score=0.8):
    """For close-up shots where the ball is big: follow the ball's own texture (normalized
    cross-correlation), template refreshed slowly as the ball turns. Stops when the match fades."""
    pos, vel, out = np.array(seed, float), np.zeros(2), {}
    hx, hy = half
    g = lambda f: cv2.cvtColor(F[f], cv2.COLOR_BGR2GRAY).astype(np.float32)
    x, y = np.round(pos).astype(int)
    tmpl = g(frames[0])[y - hy:y + hy + 1, x - hx:x + hx + 1]
    for f in frames:
        img = g(f)
        cx, cy = np.round(pos + vel).astype(int)
        x0, y0 = max(cx - hx - search, 0), max(cy - hy - search, 0)
        win = img[y0:cy + hy + search + 1, x0:cx + hx + search + 1]
        if win.shape[0] <= tmpl.shape[0] or win.shape[1] <= tmpl.shape[1]:
            break
        res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        if score < min_score:
            break
        new = np.array([x0 + mx + hx, y0 + my + hy], float)
        vel = 0.5 * vel + 0.5 * (new - pos) if out else vel
        pos = new
        out[f] = pos.copy()
        x, y = np.round(pos).astype(int)
        patch = img[y - hy:y + hy + 1, x - hx:x + hx + 1]
        if patch.shape == tmpl.shape:
            tmpl = 0.85 * tmpl + 0.15 * patch
    return out


def track(F, marks, half):
    """marks: {frame: (u, v)}. Returns {frame: uv} and the largest gap (px) between a track and the next mark."""
    fol = (lambda frames, seed: follow_template(F, frames, seed, half)) if half else (lambda frames, seed: follow(F, frames, seed))
    keys, drift = sorted(marks), 0.0
    out = fol(range(keys[0], -1, -1), marks[keys[0]]) | fol(range(keys[-1], len(F)), marks[keys[-1]])
    for a, b in zip(keys[:-1], keys[1:]):
        ahead, back = fol(range(a, b + 1), marks[a]), fol(range(b, a - 1, -1), marks[b])
        drift = max([drift] + [np.linalg.norm(t[k] - marks[k]) for t, k in ((ahead, b), (back, a)) if k in t])
        for f in range(a, b + 1):
            if f in ahead and f in back:
                out[f] = (ahead[f] * (b - f) + back[f] * (f - a)) / (b - a)
            elif f in ahead or f in back:
                out[f] = ahead[f] if f in ahead else back[f]
    return out, drift


def main(path):
    for name, shot in video.read_play(path)["shots"].items():
        if not shot.get("ball"):
            raise SystemExit(f"{name} has no ball marks in {path}; add one or two as the README shows")
        base = Path(path).parent / name
        F = video.read_all(f"{base}.mp4")
        (h, w), (hx, hy) = F[0].shape[:2], shot.get("ball_half") or (0, 0)
        for f, u, v in shot["ball"]:
            if not (0 <= f < len(F) and hx <= u < w - hx and hy <= v < h - hy):
                raise SystemExit(f"{name}: the ball mark {[f, u, v]} must be a frame from 0 to {len(F) - 1} and a spot well inside the picture")
        out, drift = track(F, {f: np.array([u, v], float) for f, u, v in shot["ball"]}, shot.get("ball_half"))
        if not out:
            raise SystemExit(f"{name}: nothing ball-colored near the marks")
        frames = np.array(sorted(out))
        np.savez(f"{base}.ball.npz", frames=frames, uv=np.array([out[f] for f in frames]))
        print(f"{name}: ball followed in {len(frames)} frames, {frames[0]}-{frames[-1]}"
              + (f"; tracks miss the next mark by up to {drift:.1f} px" if len(shot["ball"]) > 1 else ""))


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

"""Track the ball-carrying hand through a shot.

    python -m replay4d.ball shot_a.f12.calib.json 350 147 [shot_b.f30.calib.json 412 163 ...]

Args per shot: calib file, then the ball's pixel position in the calibrated frame (seed). From the
seed it walks forward and backward. Far shots: the red/brown blob nearest the predicted position
(last position + velocity) is the hand and ball, its centroid the measurement. Close-ups (big seed
blob): follow the ball's own texture instead, because the glove's offset from the ball centre
matters up close. Either way it stops when the match is lost, rather than guess.

shortcut: the colour test assumes a red glove or a clearly brown ball; other plays need their own range.
shortcut: far shots measure the glove + ball blob, about 10 cm off the ball's front.

Saves <calib>.ball.npz: frames, uv (n,2).
"""
import json
import sys
import cv2
import numpy as np
from replay4d import video

SEARCH = 0.08        # search radius, fraction of image width
MIN_AREA = 6         # px
CLOSE_UP = 300       # px: a seed blob bigger than this means the ball itself is big enough to follow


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


def follow_template(F, frames, seed, half=(18, 11), search=25, min_score=0.8):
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


def main(args):
    if not args or len(args) % 3:
        raise SystemExit(__doc__)
    for path, u, v in zip(args[::3], args[1::3], args[2::3]):
        cal = json.load(open(path))
        tracked = list(np.load(path.replace(".calib.json", ".track.npz"))["frames"])
        F, key, seed = video.read_all(cal["video"]), cal["frame"], (float(u), float(v))
        _, lab, stats, _ = cv2.connectedComponentsWithStats(red_mask(F[key]))
        blob = lab[int(seed[1]), int(seed[0])]       # 0 = background
        fol = follow_template if blob and stats[blob, cv2.CC_STAT_AREA] > CLOSE_UP else follow
        out = fol(F, [f for f in tracked if f >= key], seed)
        out.update(fol(F, [f for f in tracked if f <= key][::-1], seed))
        if not out:
            raise SystemExit(f"{path}: nothing ball-coloured near {seed} in frame {key}")
        frames = np.array(sorted(out))
        np.savez(path.replace(".calib.json", ".ball.npz"), frames=frames, uv=np.array([out[f] for f in frames]))
        print(f"{cal['video']}: ball tracked frames {frames[0]}-{frames[-1]} ({len(frames)} frames)")


if __name__ == "__main__":
    main(sys.argv[1:])

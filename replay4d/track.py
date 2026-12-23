"""Follow calibrated cameras through every frame of their shots.

    python -m replay4d.track footage/my-play/*.calib.json

Broadcast cameras pan, tilt and zoom, and some also move. Two things in the picture say how:
  texture  thousands of points on a grid are followed from each frame to the next. The ground and
           everything still moves as one sheet, so most of them agree on one image warp; players don't.
           Very exact from one frame to the next, but small errors add up.
  paint    the projected field lines must sit on the image's real edges. Rougher, but never drifts.
One solver then fits zoom, direction and position of all frames of a shot at once to the texture, the
paint and the clicks of every calibrated frame (a shot can have several).
Following the paint alone was tried first: it lost the close-up whenever few lines were in view.

Saves <shot>.track.npz: frames, P (n,3,4), mirror and offset (see calib.py), paint_px = median distance (px)
of projected paint to the nearest real edge (nan where no paint is in view). ~1 px is good.
"""
import sys
import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from replay4d import calib, geom, video

GRID = 12            # px between followed points
MIN_AGREE = 100      # points that must agree on the warp between two frames; fewer = the shot ends there
WARP_PX = 0.1        # px: how exact the frame-to-frame warp is
MIN_PAINT = 60       # projected paint points in view needed to use a frame's paint
MAX_BLIND = 40       # frames without paint before the texture alone is no longer trusted
STEP = np.r_[0.02, np.full(3, 0.05), np.full(3, 0.02)]     # loose limits per frame: log zoom, rad, m
FIXED = np.r_[np.ones(4), np.full(3, 0.005)]               # times this for cameras on a fixed mount
NUDGE = np.r_[1e-5, np.full(3, 1e-7), np.full(3, 1e-4)]    # finite-difference steps


def camera(x, size):
    """x = [log focal, rotation vector, camera position]."""
    R = geom.rotation(x[1:4])
    return geom.P_of(geom.K_of(np.exp(x[0]), size), R, -R @ x[4:7])


def move(H, uv):
    q = np.c_[uv, np.ones(len(uv))] @ H.T
    return q[:, :2] / q[:, 2:]


def follow_texture(frames, masks=calib.MASKS):
    """H[i] warps frame i-1 onto frame i (None where too few points agree)."""
    h, w = frames[0].shape[:2]
    pts = np.stack(np.meshgrid(np.arange(8, w, GRID), np.arange(8, h, GRID)), -1).reshape(-1, 1, 2).astype(np.float32)
    for x0, y0, x1, y1 in masks:
        u, v = pts[:, 0, 0] / w, pts[:, 0, 1] / h
        pts = pts[(u < x0) | (u > x1) | (v < y0) | (v > y1)]
    flow = lambda a, b, p: cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4)[:2]
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    out = [None]
    for a, b in zip(gray[:-1], gray[1:]):
        q, ok1 = flow(a, b, pts)
        back, ok2 = flow(b, a, q)
        ok = (ok1 & ok2).ravel().astype(bool) & (np.linalg.norm(back - pts, axis=2).ravel() < 0.4)
        H, agree = cv2.findHomography(pts[ok], q[ok], cv2.RANSAC, 0.7, maxIters=3000) if ok.sum() > MIN_AGREE else (None, None)
        out.append(H if H is not None and agree.sum() > MIN_AGREE else None)
    return out


def first_guess(warp, keys, X, size):
    """Carry the nearest calibrated camera through the texture warps: {frame: x}."""
    ground = np.delete(np.eye(4), 2, 1)                  # (x, y, 1) -> (x, y, 0, 1)
    probe = np.stack(np.meshgrid([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]), -1).reshape(-1, 2) * size
    runs = []
    for key, x_key in keys.items():
        found = {key: (0, x_key)}
        for step in (1, -1):
            x, i, blind = x_key, key, 0
            while 0 <= (j := i + step) < len(warp) and blind < MAX_BLIND:
                H = warp[max(i, j)]
                if H is None:
                    break
                H = H if step > 0 else np.linalg.inv(H)
                want, G = move(H, probe), np.linalg.inv(camera(x, size) @ ground)
                x, _ = geom.lm(x, lambda y: np.r_[(move(camera(y, size) @ ground @ G, probe) - want).ravel() / WARP_PX,
                                                  (y - x)[[0, 4, 5, 6]] / STEP[[0, 4, 5, 6]]], iters=8)
                i = j
                blind = 0 if geom.visible(camera(x, size), X, size).sum() >= MIN_PAINT else blind + 1
                found[i] = (abs(i - key), x)
        runs.append(found)
    return {i: min((r[i] for r in runs if i in r), key=lambda e: e[0])[1] for i in sorted(set().union(*runs))}


def solve_shot(start, warp, edges, clicks, X, size, masks=calib.MASKS):
    """Fit all frames at once. start {frame: x}; edges[i] distance to image edges; clicks {frame: f(x) -> px}."""
    idx = list(start)
    x = np.array([start[i] for i in idx])
    ground = np.delete(np.eye(4), 2, 1)
    probe = np.stack(np.meshgrid([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]), -1).reshape(-1, 2) * size
    paint = {}
    step = STEP * (FIXED if np.median(np.linalg.norm(x[:, 4:7], axis=1)) > calib.MOUNTED else 1)

    def alone(k, y):                                     # what one frame says about its own camera
        uv = geom.project(camera(y, size), X[paint[k]])[0] if len(paint[k]) else np.zeros((0, 2))
        r = calib.sample(edges[idx[k]], uv, trunc) / np.sqrt(max(len(uv), 1) / 40)      # ~40 independent edges
        return np.r_[r, clicks[idx[k]](y)] if idx[k] in clicks else r

    def between(k, y, z):                                # what the texture says about neighbours
        H = move(camera(z, size) @ ground @ np.linalg.inv(camera(y, size) @ ground), probe)
        return np.r_[((H - move(warp[idx[k + 1]], probe)) / WARP_PX).ravel(), (z - y) / step]

    def terms(x):
        return [alone(k, x[k]) for k in range(len(x))] + [between(k, x[k], x[k + 1]) for k in range(len(x) - 1)]

    for trunc in (6.0, calib.TRUNC):                     # coarse to fine: wide capture first, then precise
        for k, i in enumerate(idx):
            P = camera(x[k], size)
            seen = np.flatnonzero(calib.readable(P, X, size, masks))
            paint[k] = seen if len(seen) >= MIN_PAINT else seen[:0]
        r, lam = terms(x), 1e-3
        for _ in range(12):
            rows, cols, vals, at = [], [], [], 0
            for n, rn in enumerate(r):
                k = n if n < len(x) else n - len(x)
                for who in ((k,) if n < len(x) else (k, k + 1)):
                    J = np.empty((len(rn), 7))
                    for c in range(7):
                        y = x[who].copy()
                        y[c] += NUDGE[c]
                        J[:, c] = ((alone(k, y) if n < len(x) else between(k, *((y, x[k + 1]) if who == k else (x[k], y)))) - rn) / NUDGE[c]
                    a, b = np.indices(J.shape)
                    rows.append((a + at).ravel()); cols.append((b + 7 * who).ravel()); vals.append(J.ravel())
                at += len(rn)
            J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (at, x.size))
            A, g, cost = J.T @ J, J.T @ np.concatenate(r), sum(v @ v for v in r)
            while lam < 1e8:
                dx = spsolve((A + sp.diags(lam * A.diagonal() + 1e-9)).tocsc(), -g).reshape(x.shape)
                r2 = terms(x + dx)
                if (cost2 := sum(v @ v for v in r2)) < cost:
                    break
                lam *= 5
            else:
                break
            x, r, lam = x + dx, r2, lam / 3
            if cost - cost2 < 1e-3 * cost:
                break
    px = [float(np.median(calib.sample(edges[i], geom.project(camera(x[k], size), X[paint[k]])[0]))) if len(paint[k]) else np.nan
          for k, i in enumerate(idx)]
    return np.array(idx), x, np.array(px)


def track(cals):
    """cals: every calibration of one shot."""
    masks, frames = calib.settings(cals[0]["video"]), video.read_all(cals[0]["video"])
    size, mirror = tuple(cals[0]["size"]), cals[0]["mirror"]
    offset = np.mean([c["offset"] for c in cals], 0)
    X, keys, clicks = calib.paint_points(offset, mirror), {}, {}
    for c in cals:
        K, R, t = calib.pose_of(c)
        keys[c["frame"]] = np.r_[np.log(K[0, 0]), geom.rot_vector(R), -R.T @ t]
        marks = calib.read_marks(c["points"], c.get("place"))
        clicks[c["frame"]] = lambda y, marks=marks: calib.residuals(
            np.r_[np.exp(y[0]), y[1:4], -geom.rotation(y[1:4]) @ y[4:7], offset], size, marks, mirror) / calib.CLICK_SIGMA
    warp = follow_texture(frames, masks)
    start = first_guess(warp, keys, X, size)
    idx, x, px = solve_shot(start, warp, {i: calib.edge_distance(frames[i], masks) for i in start}, clicks, X, size, masks)
    return idx, np.array([camera(y, size) for y in x]), px


def main(paths):
    shots = {}
    for path in paths:
        cal = video.read_json(path)
        shots.setdefault(cal["video"], []).append(cal)
    for name, cals in shots.items():
        idx, P, px = track(cals)
        out = name.rsplit(".", 1)[0] + ".track.npz"
        np.savez(out, frames=idx, P=P, paint_px=px, mirror=cals[0]["mirror"], size=cals[0]["size"],
                 offset=np.mean([c["offset"] for c in cals], 0))
        C = np.array([-np.linalg.solve(p[:, :3], p[:, 3]) for p in P])
        print(f"{name}: frames {idx[0]}-{idx[-1]} from {len(cals)} calibrated frame(s); paint median {np.nanmedian(px):.2f} px, "
              f"worst {np.nanmax(px):.2f} px; camera moves {np.ptp(C, 0).max():.2f} m -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))

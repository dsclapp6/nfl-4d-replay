"""Follow a calibrated camera through the frames of its shot, by keeping the field's paint on the paint.

    python -m replay4d.track footage/my-play/*.calib.json

Broadcast cameras pan, tilt and zoom about a fixed point. So per frame only 4 numbers change: zoom f
and the rotation. Starting from the neighbouring frame, a solver nudges those 4 until the projected
paint edges (sideline, goal line, yard marks) sit on the image's real edges, coarse then fine.
Feature matching (ORB) was tried first and failed: it locks onto the players, not the grass.
shortcut: camera centre held at the key frame's. A cable cam moves, so its later frames carry the
error as a small rotation; fine for timing, refit position per frame for precise 3D.

Saves <calib>.track.npz: frames, P (n,3,4), paint_px = median distance (px) of projected paint to
the nearest real edge, per frame. That number is the drift check: ~1 px good, staying over 2.5 px lost.
"""
import json
import sys
import numpy as np
from replay4d import calib, geom, video

LOST_PX = 2.5        # px: a frame whose median paint distance is above this is a bad frame
LOST_RUN = 5         # this many bad frames in a row = tracking lost (one blurred frame is not)
MIN_PAINT = 150      # projected paint points inside the image needed to trust a frame


def camera(x, C, size):
    """x = [focal, rotation vector]; camera centre C fixed."""
    R = geom.rotation(x[1:4])
    return geom.P_of(geom.K_of(x[0], size), R, -R @ C)


def fit_frame(img, x, C, X, size):
    """Nudge x until the paint points X sit on img's edges. Returns x and the median miss (px)."""
    D = calib.edge_distance(img)
    seen = geom.visible(camera(x, C, size), X, size)
    if seen.sum() < MIN_PAINT:
        return x, np.nan
    for trunc in (12.0, 6.0, calib.TRUNC):     # coarse to fine: wide capture first, then precise
        x, _ = geom.lm(x, lambda x: calib.sample(D, geom.project(camera(x, C, size), X[seen])[0], trunc), iters=30)
    P = camera(x, C, size)
    seen = geom.visible(P, X, size)
    if seen.sum() < MIN_PAINT:
        return x, np.nan
    return x, float(np.median(calib.sample(D, geom.project(P, X[seen])[0])))


def track(cal):
    frames = video.read_all(cal["video"])
    size, key = tuple(cal["size"]), cal["frame"]
    K, R, t = calib.pose_of(cal)
    C = -R.T @ t
    X = calib.paint_points(cal["gap"], cal["mirror"])
    x_key = np.r_[K[0, 0], geom.rot_vector(R)]
    found = {key: (x_key, fit_frame(frames[key], x_key, C, X, size)[1])}
    for step in (1, -1):
        prev = cur = x_key
        bad = []                       # current run of bad frames: kept only if tracking recovers
        i = key + step
        while 0 <= i < len(frames) and len(bad) < LOST_RUN:
            x, px = fit_frame(frames[i], 2 * cur - prev, C, X, size)   # predict a steady pan/zoom
            if np.isnan(px):
                break
            found[i] = (x, px)
            bad = bad + [i] if px > LOST_PX else []
            prev, cur, i = cur, x, i + step
        for i in bad:
            del found[i]
    idx = np.array(sorted(found))
    return idx, np.array([camera(found[i][0], C, size) for i in idx]), np.array([found[i][1] for i in idx])


def main(paths):
    for path in paths:
        cal = json.load(open(path))
        frames, P, paint = track(cal)
        out = path.replace(".calib.json", ".track.npz")
        np.savez(out, frames=frames, P=P, paint_px=paint)
        print(f"{cal['video']}: tracked frames {frames[0]}-{frames[-1]} (key {cal['frame']}), "
              f"paint median {np.median(paint):.2f} px, worst {np.nanmax(paint):.2f} px -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))

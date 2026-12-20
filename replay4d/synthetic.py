"""Synthetic sideline in/out call: the whole method on a play whose truth is known.

A pass comes down near the sideline. Four virtual cameras film it at 60 fps. We calibrate each
camera blind from field-line points, triangulate the ball frame by frame, fit a ballistic arc,
find the sub-frame touchdown spot, and call IN/OUT. Repeating it with fresh noise (Monte Carlo)
tells us how much to trust the call. Ground truth is known, so every error is measured.

    python -m replay4d.synthetic                 # lands 5 cm inside the line
    python -m replay4d.synthetic --land-y -0.02  # 2 cm onto the line (out)
    python -m replay4d.synthetic --sync-ms 5     # cameras out of sync by ~5 ms
"""
import argparse
import numpy as np
from replay4d import geom

FPS, G, BALL_R = 60.0, 9.81, 0.085   # shortcut: ball is a sphere of the football's short-axis radius
SIZE = (1920, 1080)
FLIGHT_T = 1.6   # s from release to touchdown
PX_CLICK, PX_BALL, DROP = 1.0, 1.5, 0.15   # landmark noise, ball-detection noise (px), occlusion rate

# name, position, aim point, focal length (px): broadcast high side, end zone, far side, down-the-line.
RIG = [
    ("near-high", (65, -35, 18), (65, 5, 0), 2400),
    ("end-zone", (112, 10, 12), (65, 3, 0), 3500),
    ("far-high", (55, 85, 25), (65, 2, 0), 3600),
    ("down-line", (30, -4, 8), (65, 0, 0), 3000),
]


def throw(land_x, land_y, T=FLIGHT_T, start=(40.0, 30.0, 1.9)):
    """Gravity-only arc that touches ground at (land_x, land_y) after T s. Returns frame times, positions, velocities.

    shortcut: no air drag/spin; a real spiral loses ~10-20% speed, so real data needs a drag term in fit_arc.
    """
    p0 = np.array(start)
    v0 = np.array([(land_x - p0[0]) / T, (land_y - p0[1]) / T, (BALL_R - p0[2] + G * T * T / 2) / T])
    t = np.arange(0, T, 1 / FPS)   # stops before touchdown: contact falls between frames
    acc = np.array([0, 0, -G])
    return t, p0 + np.outer(t, v0) + np.outer(t * t, acc / 2), v0 + np.outer(t, acc)


def fit_arc(t, X):
    """Least squares: x, y linear in t, z parabola with known g. Returns p0, v0."""
    Y = X + np.outer(t * t, [0, 0, G / 2])    # remove the known gravity term -> linear in (p0, v0)
    (p0, v0), *_ = np.linalg.lstsq(np.stack([np.ones_like(t), t], 1), Y, rcond=None)
    return p0, v0


def touchdown(p0, v0):
    """Time and ground spot where the ball center comes down to BALL_R (the later root)."""
    a, b, c = -G / 2, v0[2], p0[2] - BALL_R
    tc = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return tc, p0[:2] + v0[:2] * tc


def trial(rng, cams, t, X, V, sync_ms=0.0):
    """One full noisy run: calibrate -> detect -> triangulate -> fit -> touchdown."""
    land = geom.field_landmarks()
    est, calib = [], []
    for K, R, tv in cams:
        P = geom.P_of(K, R, tv)
        vis = geom.visible(P, land, SIZE)
        clicks = geom.project(P, land[vis])[0] + rng.normal(0, PX_CLICK, (vis.sum(), 2))
        Ke, Re, te, rms = geom.calibrate(land[vis], clicks, SIZE)
        est.append(geom.P_of(Ke, Re, te))
        calib.append((Ke, Re, te, rms, int(vis.sum())))

    dts = rng.normal(0, sync_ms / 1000, len(cams))   # camera labels a frame t but really saw t + dt
    ts, pts, reproj, nviews = [], [], [], []
    for i in range(len(t)):
        Ps, uvs = [], []
        for (K, R, tv), Pe, dt in zip(cams, est, dts):
            Xi = (X[i] + V[i] * dt)[None]
            Pt = geom.P_of(K, R, tv)
            if not geom.visible(Pt, Xi, SIZE)[0] or rng.random() < DROP:
                continue   # out of frame or occluded
            Ps.append(Pe)
            uvs.append(geom.project(Pt, Xi)[0][0] + rng.normal(0, PX_BALL, 2))
        if len(Ps) >= 2:
            Xe, r = geom.triangulate(Ps, uvs)
            ts.append(t[i]); pts.append(Xe); reproj.append(r); nviews.append(len(Ps))
    ts, pts = np.array(ts), np.array(pts)
    p0, v0 = fit_arc(ts, pts)
    tc, spot = touchdown(p0, v0)
    return dict(calib=calib, ts=ts, pts=pts, reproj=np.array(reproj), nviews=np.array(nviews),
                p0=p0, v0=v0, tc=tc, spot=spot)


def report(runs, cams, t, X, truth, a):
    r, T = runs[0], FLIGHT_T
    print(f"Ground truth: touchdown at t={T * 1000:.1f} ms, x={truth[0]:.3f} m, "
          f"{truth[1] * 100:+.1f} cm from sideline -> {'IN' if truth[1] >= 0 else 'OUT'}\n")
    print("Calibration (run 1)       pts  reproj   focal err   position err   angle err")
    for (name, *_), (K, R, tv), (Ke, Re, te, rms, n) in zip(RIG, cams, r["calib"]):
        C, Ce = -R.T @ tv, -Re.T @ te
        ang = np.degrees(np.arccos(np.clip((np.trace(Re @ R.T) - 1) / 2, -1, 1)))
        print(f"  {name:<12}{n:>15}  {rms:5.2f}px  {100 * (Ke[0, 0] / K[0, 0] - 1):+8.2f}%"
              f"  {100 * np.linalg.norm(Ce - C):10.1f} cm  {ang:8.3f} deg")

    idx = np.searchsorted(t, r["ts"])
    err3d = np.linalg.norm(r["pts"] - X[idx], axis=1)
    fit = r["p0"] + np.outer(r["ts"], r["v0"]) + np.outer(r["ts"] ** 2, [0, 0, -G / 2])
    errfit = np.linalg.norm(fit - X[idx], axis=1)
    print(f"\nBall (run 1): {len(r['ts'])}/{len(t)} frames seen by >=2 cams "
          f"(mean {r['nviews'].mean():.1f} views), reprojection {r['reproj'].mean():.2f} px")
    print(f"  3D error per frame: raw triangulation {100 * np.median(err3d):.1f} cm median, "
          f"after arc fit {100 * np.median(errfit):.1f} cm median")
    print(f"  last frame at {t[-1] * 1000:.1f} ms; touchdown estimated at {r['tc'] * 1000:.1f} ms "
          f"(true {T * 1000:.1f}) -> sub-frame timing error {1000 * (r['tc'] - T):+.2f} ms")

    spots = np.array([q["spot"] for q in runs])
    ys, xs = spots[:, 1], spots[:, 0]
    p_in = np.mean(ys >= 0)
    call = "IN" if np.median(ys) >= 0 else "OUT"
    conf = max(p_in, 1 - p_in)
    print(f"\nMonte Carlo over {len(runs)} runs (sync jitter {a.sync_ms} ms):")
    print(f"  sideline distance {100 * ys.mean():+.2f} cm +/- {100 * ys.std():.2f} cm (1 sd)  "
          f"[bias {100 * (ys.mean() - truth[1]):+.2f} cm]")
    print(f"  downfield spot error {100 * np.abs(xs - truth[0]).mean():.1f} cm mean, "
          f"touchdown time +/- {1000 * np.std([q['tc'] for q in runs]):.2f} ms")
    verdict = call if conf >= 0.95 else "TOO CLOSE TO CALL"
    print(f"  CALL: {verdict}  ({100 * conf:.1f}% of runs agree on {call}; truth is "
          f"{'IN' if truth[1] >= 0 else 'OUT'})")
    return spots


def plot(runs, cams, t, X, truth, spots, out, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(121, projection="3d")
    L = 91.44
    for y in (0, geom.FIELD_W):
        ax.plot([-9.14, L + 9.14], [y, y], [0, 0], "k-", lw=1)
    for x in np.arange(0, 101, 10) * geom.YD:
        ax.plot([x, x], [0, geom.FIELD_W], [0, 0], color="0.75", lw=0.6)
    ax.plot(*X.T, "g-", lw=2, label="true path")
    r = runs[0]
    ax.scatter(*r["pts"].T, s=6, c="r", label="triangulated (run 1)")
    for (name, *_), (K, R, tv) in zip(RIG, cams):
        C = -R.T @ tv
        ax.scatter(*C, marker="^", s=60, c="b")
        ax.plot(*np.stack([C, C + 8 * R[2]]).T, "b-", lw=1)
        ax.text(*C, " " + name, fontsize=8)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title("Field, cameras and ball")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_box_aspect((130, 130, 30))

    ax2 = fig.add_subplot(122)
    ax2.axhspan(-0.3, 0, color="0.9", label="sideline (out)")
    ax2.axhline(0, color="k", lw=1)
    ax2.scatter(spots[:, 0], spots[:, 1], s=6, alpha=0.5, label="estimated touchdown (each run)")
    ax2.scatter(*truth, marker="x", s=120, c="g", label="true touchdown")
    ax2.set_xlim(truth[0] - 0.3, truth[0] + 0.3); ax2.set_ylim(-0.15, 0.25)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x downfield (m)"); ax2.set_ylabel("y from sideline inner edge (m)")
    ax2.set_title("Top-down at the touchdown spot")
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nSaved {out}")
    if show:
        plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--land-x", type=float, default=65.0)
    ap.add_argument("--land-y", type=float, default=0.05, help="m from sideline inner edge; < 0 is out")
    ap.add_argument("--sync-ms", type=float, default=0.0, help="per-camera clock error (1 sd)")
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="open the plot window too")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    cams = [geom.look_at(C, tgt, f, SIZE) for _, C, tgt, f in RIG]
    t, X, V = throw(a.land_x, a.land_y)
    truth = np.array([a.land_x, a.land_y])
    runs = [trial(rng, cams, t, X, V, a.sync_ms) for _ in range(a.trials)]
    spots = report(runs, cams, t, X, truth, a)
    plot(runs, cams, t, X, truth, spots, "synthetic.png", a.show)


if __name__ == "__main__":
    main()

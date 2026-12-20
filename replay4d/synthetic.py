"""A simulated sideline call, to check the camera geometry where the truth is known.

A pass comes down near the sideline. Four virtual cameras film it at 60 fps. We calibrate each
camera blind from field-line points, triangulate the ball frame by frame, fit a flight slowed by
air, find the sub-frame touchdown spot, and call IN/OUT. Passes that lose 10, 15 and 20% of their
speed to the air are each repeated with fresh noise (Monte Carlo).

This shares only the camera geometry (geom.py) with the rebuild of a real play. A real play has rougher
marks, replays at unknown speeds and a carried ball, so this accuracy does not apply to it.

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
LOSSES = 0.10, 0.15, 0.20   # share of its speed a pass loses to the air in FLIGHT_T
DRAG = 0.004, 0.002  # 1/m: air drag a pass is expected to have, and how unsure that is
AGREE = 0.95         # share of runs that must agree
PX_CLICK, PX_BALL, DROP = 1.0, 1.5, 0.15   # landmark noise, ball-detection noise (px), occlusion rate

# name, position, aim point, focal length (px): broadcast high side, end zone, far side, down-the-line.
RIG = [
    ("near-high", (65, -35, 18), (65, 5, 0), 2400),
    ("end-zone", (112, 10, 12), (65, 3, 0), 3500),
    ("far-high", (55, 85, 25), (65, 2, 0), 3600),
    ("down-line", (30, -4, 8), (65, 0, 0), 3000),
]


def fly(p0, v0, k, t):
    """Position and velocity at times t of a ball slowed by gravity and by air drag, k * speed^2 (k in 1/m).
    p0, v0 (..., 3) and k (...) may hold many balls at once. Returns two (len(t), ..., 3) arrays."""
    k = np.asarray(k)[..., None]
    acc = lambda v: -k * np.linalg.norm(v, axis=-1, keepdims=True) * v - [0, 0, G]
    x, v, now, out = np.array(p0, float), np.array(v0, float), 0.0, []
    for goal in t:
        n = max(1, int(np.ceil((goal - now) * FPS - 1e-9)))
        h = (goal - now) / n
        for _ in range(n):                                   # Runge-Kutta steps of at most one frame
            a1 = acc(v); a2 = acc(v + h / 2 * a1); a3 = acc(v + h / 2 * a2); a4 = acc(v + h * a3)
            x, v = x + h * v + h * h / 6 * (a1 + a2 + a3), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        now = goal
        out.append((x, v))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def throw(land_x, land_y, loss=0.15, T=FLIGHT_T, start=(40.0, 30.0, 1.9)):
    """A pass that touches the ground at (land_x, land_y) after T s, having lost this share of its speed over
    the ground to the air. Returns frame times, positions, velocities, drag."""
    p0, goal = np.array(start), np.array([land_x, land_y, BALL_R])
    v0, k = (goal - p0) / T + [0, 0, G * T / 2], 0.0
    ground = lambda v: np.linalg.norm(v[:2])
    for _ in range(40):                                      # aim, see where it lands, correct
        X, V = fly(p0, v0, k, [T])
        v0 = v0 - (X[0] - goal) / T
        k += (loss - (1 - ground(V[0]) / ground(v0))) / (T * ground(v0))
    t = np.arange(0, T, 1 / FPS)                             # stops before touchdown: contact falls between frames
    return t, *fly(p0, v0, k, t), k


def fit_arc(t, X, drag=DRAG):
    """The flight p0, v0, k that passes closest to the points. drag: what k is expected to be, and how far off
    that could be; the points decide where they can."""
    guess = np.stack([np.ones_like(t), t], 1)
    p0, v0 = np.linalg.lstsq(guess, X + np.outer(t * t, [0, 0, G / 2]), rcond=None)[0]
    z, step = np.r_[p0, v0, drag[0]], np.r_[np.full(6, 1e-4), 1e-5]
    for _ in range(4):                                       # Gauss-Newton
        Z = z + np.vstack([np.zeros(7), np.diag(step)])
        Y = fly(Z[:, :3], Z[:, 3:6], Z[:, 6], t)[0]
        r = (Y[:, 0] - X).ravel()
        J = ((Y[:, 1:] - Y[:, :1]) / step[:, None]).transpose(0, 2, 1).reshape(-1, 7)
        sigma = max(np.sqrt(r @ r / len(r)), 1e-6)
        prior = np.r_[np.zeros(6), 1 / drag[1]]
        z = z - np.linalg.lstsq(np.vstack([J / sigma, prior]), np.r_[r / sigma, (z[6] - drag[0]) / drag[1]], rcond=None)[0]
    return z[:3], z[3:6], z[6]


def touchdown(p0, v0, k):
    """Time and ground spot where the ball center comes down to BALL_R."""
    tc = (v0[2] + np.sqrt(v0[2] ** 2 + 2 * G * max(p0[2] - BALL_R, 0))) / G       # without air, then Newton steps
    for _ in range(6):
        X, V = fly(p0, v0, k, [tc])
        tc += (X[0, 2] - BALL_R) / -V[0, 2]
    return tc, fly(p0, v0, k, [tc])[0][0, :2]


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
    believed = max(rng.normal(*DRAG), 0.0)           # nobody measured the air, so each run starts from another belief
    p0, v0, k = fit_arc(ts, pts, (believed, DRAG[1]))
    tc, spot = touchdown(p0, v0, k)
    return dict(calib=calib, ts=ts, pts=pts, reproj=np.array(reproj), nviews=np.array(nviews),
                p0=p0, v0=v0, k=k, tc=tc, spot=spot)


def report(r, cams, t, X, truth):
    """What one run got right and wrong, step by step."""
    T = FLIGHT_T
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
    fit = fly(r["p0"], r["v0"], r["k"], r["ts"])[0]
    errfit = np.linalg.norm(fit - X[idx], axis=1)
    print(f"\nBall (run 1): {len(r['ts'])}/{len(t)} frames seen by >=2 cams "
          f"(mean {r['nviews'].mean():.1f} views), reprojection {r['reproj'].mean():.2f} px")
    print(f"  3D error per frame: raw triangulation {100 * np.median(err3d):.1f} cm median, "
          f"after arc fit {100 * np.median(errfit):.1f} cm median")
    print(f"  last frame at {t[-1] * 1000:.1f} ms; touchdown estimated at {r['tc'] * 1000:.1f} ms "
          f"(true {T * 1000:.1f}) -> sub-frame timing error {1000 * (r['tc'] - T):+.2f} ms")



def verdict(runs):
    """(call, share of runs that agree). Too close when the spread of the runs covers the line."""
    y = np.array([q["spot"][1] for q in runs])
    p_in = np.mean(y >= 0)
    sure = max(p_in, 1 - p_in) >= AGREE and abs(y.mean()) > 2 * y.std()
    return ("IN" if p_in >= 0.5 else "OUT") if sure else "TOO CLOSE TO CALL", max(p_in, 1 - p_in)


def summary(by_loss, truth, a):
    print(f"\nEvery pass rebuilt {a.trials} times (camera clocks off by {a.sync_ms:g} ms):")
    print("  speed lost   from the sideline         downfield   touchdown time   call")
    for loss, runs in by_loss.items():
        spots, tc = np.array([q["spot"] for q in runs]), np.array([q["tc"] for q in runs])
        y = 100 * spots[:, 1]
        call, agree = verdict(runs)
        print(f"  {loss:>6.0%}      {y.mean():+6.1f} +/- {y.std():.1f} cm (1 sd)   +/- {100 * spots[:, 0].std():.1f} cm"
              f"      +/- {1000 * tc.std():.2f} ms   {call} ({agree:.0%} agree)")
    calls = {verdict(runs)[0] for runs in by_loss.values()}
    print(f"  CALL: {calls.pop() if len(calls) == 1 else 'TOO CLOSE TO CALL'}   (truth: {100 * truth[1]:+.1f} cm, "
          f"{'IN' if truth[1] >= 0 else 'OUT'})")


def plot(runs, cams, t, X, truth, out, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spots = np.array([q["spot"] for q in runs])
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
    ap.add_argument("--land-x", type=float, default=65.0, help="m from the goal line")
    ap.add_argument("--land-y", type=float, default=0.05, help="m from sideline inner edge; < 0 is out")
    ap.add_argument("--sync-ms", type=float, default=0.0, help="per-camera clock error (1 sd)")
    ap.add_argument("--trials", type=int, default=100, help="runs per pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true", help="open the plot window too")
    a = ap.parse_args()
    if a.trials < 20:
        ap.error("--trials must be at least 20, or the spread means nothing")
    if a.sync_ms < 0:
        ap.error("--sync-ms cannot be negative")
    if abs(a.land_x - 65) > 10 or not -3 <= a.land_y <= 10:
        ap.error("the cameras are aimed at the sideline 65 m out: --land-x 55 to 75, --land-y -3 to 10")

    rng = np.random.default_rng(a.seed)
    cams = [geom.look_at(C, tgt, f, SIZE) for _, C, tgt, f in RIG]
    truth, by_loss = np.array([a.land_x, a.land_y]), {}
    for loss in LOSSES:
        t, X, V, _ = throw(a.land_x, a.land_y, loss)
        by_loss[loss] = [trial(rng, cams, t, X, V, a.sync_ms) for _ in range(a.trials)]
        if loss == LOSSES[0]:
            report(by_loss[loss][0], cams, t, X, truth)
    summary(by_loss, truth, a)
    plot([r for runs in by_loss.values() for r in runs], cams, t, X, truth, "synthetic.png", a.show)


if __name__ == "__main__":
    main()

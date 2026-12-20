"""Put every shot on one clock, rebuild the ball in 3D and find when it meets the goal-line plane.

    python -m replay4d.sync live.calib.json replay_a.calib.json [replay_b.calib.json ...]

The first shot must be the live one. Replays are slow motion at an unknown rate and start at an
unknown moment, so replay frame = c + m * (live frame) with c, m unknown. At the right (c, m) the
sight lines to the ball from different cameras meet at one 3D point; wrong timing makes them miss.
Grid search every pair of shots. With two replays, any two of those three pairs already fix all the
timing, so start from each choice, refine on all three pairs, and keep the one all cameras agree on.

Needs per shot: <calib>.track.npz (track.py) and <calib>.ball.npz (ball.py).
Saves next to the live shot: <calib>.sync.json (timing, 3D path, crossings) and <calib>.sync.jpg
(every camera at the same live moments, to check the timing by eye).
"""
import itertools
import json
import os
import sys
import cv2
import numpy as np
from replay4d import calib, corner, video

CAP = 8.0              # px, per view: a miss beyond this counts as an outlier. In each camera's own
                       # pixels, not angle: an angular cap saturated for the close-up and hid timing
MIN_OVERLAP = 8        # shared samples needed to score a timing
RATES = np.geomspace(0.5, 16, 120)     # slow-motion factors tried
NEAR = 1.5             # m: fit the path this close to the goal line
LEADING = [("ball centre", 0.0), ("leading surface, ball side-on", 0.085),      # m ahead of the centre:
           ("leading surface, ball nose-first", 0.14)]                          # half width, half length


class Shot:
    def __init__(self, path):
        self.cal = json.load(open(path))
        cam = np.load(path.replace(".calib.json", ".track.npz"))
        ball = np.load(path.replace(".calib.json", ".ball.npz"))
        self.name = os.path.splitext(os.path.basename(self.cal["video"]))[0]
        self.cam_frames, self.P = cam["frames"], cam["P"]
        self.frames, self.uv = ball["frames"].astype(float), ball["uv"]

    def at(self, f):
        """Ball pixel (interpolated), camera (nearest tracked frame) and validity at fractional frames."""
        ok = (f >= self.frames[0]) & (f <= self.frames[-1])
        uv = np.c_[np.interp(f, self.frames, self.uv[:, 0]), np.interp(f, self.frames, self.uv[:, 1])]
        i = np.clip(np.searchsorted(self.cam_frames, np.round(f)), 0, len(self.cam_frames) - 1)
        return uv, self.P[i], ok


# ---- timing ----------------------------------------------------------------------------------

def triangulate(uvs, Ps):
    """Many moments at once. uvs: per view (N,2); Ps: per view (N,3,4). Returns X (N,3) and the
    reprojection miss (N, views) in pixels."""
    A = np.concatenate([np.stack([uv[:, :1] * P[:, 2] - P[:, 0], uv[:, 1:] * P[:, 2] - P[:, 1]], 1)
                        for uv, P in zip(uvs, Ps)], 1)
    Xh = np.linalg.svd(A)[2][:, -1]
    Xh = Xh / Xh[:, 3:]
    miss = []
    for uv, P in zip(uvs, Ps):
        p = np.einsum("nij,nj->ni", P, Xh)
        miss.append(np.linalg.norm(p[:, :2] / p[:, 2:] - uv, axis=1))
    return Xh[:, :3], np.stack(miss, 1)


def score(a, b, c, m):
    """How badly shot b (frame = c + m * frame of a) disagrees with shot a about the ball (px^2).
    Samples at both shots' frames, so a slow-motion replay isn't judged on a few live frames."""
    t = np.r_[a.frames, (b.frames - c) / m]
    uv_a, P_a, ok_a = a.at(t)
    uv_b, P_b, ok_b = b.at(c + m * t)
    ok = ok_a & ok_b
    if ok.sum() < MIN_OVERLAP:
        return np.inf
    _, miss = triangulate([uv_a[ok], uv_b[ok]], [P_a[ok], P_b[ok]])
    return float(np.mean(np.minimum(miss, CAP) ** 2))


def search(a, b, rates):
    """Best (cost, c, m) of b relative to a: coarse grid over rate and offset, then fine."""
    def grid(rates, offsets):
        return min((score(a, b, c, m), c, m) for m in rates for c in offsets(m))
    _, c0, m0 = grid(rates, lambda m: np.arange(b.frames[0] - m * a.frames[-1], b.frames[-1] - m * a.frames[0], 1.0))
    mid = (a.frames[0] + a.frames[-1]) / 2       # vary the rate while keeping b's frame at mid fixed
    return grid(m0 * np.linspace(0.92, 1.08, 33),
                lambda m: c0 + (m0 - m) * mid + np.arange(-2, 2.01, 0.1))


def refine_together(live, a, b, x):
    """Coordinate descent on x = (c_a, m_a, c_b, m_b), scored on all three pairs. Returns cost, x."""
    def cost(x):
        m_ab = x[3] / x[1]
        return score(live, a, *x[:2]) + score(live, b, *x[2:]) + score(a, b, x[2] - m_ab * x[0], m_ab)
    x = np.array(x)
    steps = np.array([1.0, 0.02 * x[1], 1.0, 0.02 * x[3]])
    best = cost(x)
    for _ in range(6):
        improved = np.isfinite(best)
        while improved:
            improved = False
            for i, sign in itertools.product(range(4), (-1, 1)):
                y = x.copy()
                y[i] += sign * steps[i]
                if (c := cost(y)) < best:
                    x, best, improved = y, c, True
        steps /= 2.5
    return best, x


def find_timing(shots):
    """{shot name: (c, m)}, with shot frame = c + m * live frame."""
    live, reps = shots[0], shots[1:]
    timing = {live.name: (0.0, 1.0)}
    for r in reps:
        cost, c, m = search(live, r, RATES)
        if not np.isfinite(cost):
            raise SystemExit(f"{r.name}: its ball track never overlaps {live.name}'s")
        timing[r.name] = (c, m)
        print(f"{r.name} against live: {m:.2f}x slow motion, sight lines miss by {np.sqrt(cost):.2f} px RMS")
    if len(reps) == 2:
        a, b = reps
        (ca, ma), (cb, mb) = timing[a.name], timing[b.name]
        cost, c, m = search(a, b, np.geomspace(1 / 16, 16, 200))       # b frame = c + m * a frame
        print(f"{b.name} against {a.name}: {m:.2f}x, sight lines miss by {np.sqrt(cost):.2f} px RMS")
        starts = {"each against live": (ca, ma, cb, mb),
                  f"{b.name} via {a.name}": (ca, ma, c + m * ca, m * ma),
                  f"{a.name} via {b.name}": ((cb - c) / m, mb / m, cb, mb)}
        print("all three pairs together, starting from:")
        fits = []
        for name, x in starts.items():
            fits.append(refine_together(live, a, b, x))
            print(f"  {name:<26} {fits[-1][1][1]:.2f}x and {fits[-1][1][3]:.2f}x, miss {np.sqrt(fits[-1][0] / 3):.2f} px RMS")
        x = min(fits, key=lambda f: f[0])[1]
        timing[a.name], timing[b.name] = tuple(x[:2]), tuple(x[2:])
    for r in reps:
        print(f"{r.name} frame = {timing[r.name][0]:.2f} + {timing[r.name][1]:.3f} x live frame")
    return timing


# ---- 3D path and plane -----------------------------------------------------------------------

def ball_path(shots, timing):
    """Ball centre in corner coordinates at every quarter live frame that 2+ cameras saw it."""
    t = np.arange(np.ceil(shots[0].frames[0]) - 20, shots[0].frames[-1] + 20, 0.25)
    obs = [s.at(timing[s.name][0] + timing[s.name][1] * t) for s in shots]
    T, X = [], []
    for i in range(len(t)):
        seen = [(uv[i:i + 1], P[i:i + 1]) for uv, P, ok in obs if ok[i]]
        if len(seen) >= 2:
            T.append(t[i])
            X.append(triangulate(*zip(*seen))[0][0])
    return np.array(T), np.array(X).reshape(-1, 3) @ calib.world_flip(shots[0].cal["mirror"])


def fit_path(T, X):
    """Quadratic in time per axis near the goal line (a dive is close to ballistic over ~0.3 s).
    Returns coefficients (3,3), scatter (3,) in m, and the time span used; None if too few points."""
    near = np.abs(X[:, 0]) < NEAR
    if near.sum() < 6:
        return None
    T, X = T[near], X[near]
    fit = np.array([np.polyfit(T, X[:, k], 2) for k in range(3)])
    return fit, np.std(X - position(fit, T), axis=0), (T[0], T[-1])


def position(fit, t):
    return np.stack([np.polyval(c, t) for c in fit], -1)


def crossings(fit, span):
    """When each part of the ball reaches the goal-line plane x = 0: [(label, live frame, centre xyz)]."""
    t = np.linspace(span[0], span[1] + 2, 2000)
    out = []
    for label, ahead in LEADING:
        hit = np.flatnonzero(np.diff(np.sign(position(fit, t)[:, 0] - ahead)) < 0)
        if len(hit):
            out.append((label, t[hit[0]], position(fit, t[hit[0]])))
    return out


def report(shots, timing):
    """Print the 3D path and plane crossings; returns them as a JSON-ready dict."""
    T, X = ball_path(shots, timing)
    path = fit_path(T, X)
    if path is None:
        raise SystemExit("the ball is seen by 2+ cameras at too few moments near the goal line")
    fit, scatter, span = path
    found = crossings(fit, span)
    print(f"\nBall in 3D at {len(T)} moments, live frames {T[0]:.1f}-{T[-1]:.1f}; scatter about the fitted path "
          + ", ".join(f"{k} {100 * s:.0f} cm" for k, s in zip("xyz", scatter)))
    print("Reaches the goal-line plane (ball centre: + = inbounds of the sideline):")
    for label, tc, (_, y, z) in found:
        print(f"  {label:<33} live frame {tc:.1f}   {100 * y:+4.0f} cm   {100 * z:3.0f} cm up")
    print(f"  (the pylon covers {-100 * corner.PYLON:.0f}..0 cm and is {100 * corner.PYLON_H:.0f} cm tall)")
    if len(shots) > 2:
        print("Same timing, two cameras at a time (how much the answer leans on any one shot):")
        for pair in itertools.combinations(shots, 2):
            p = fit_path(*ball_path(pair, timing))
            hits = crossings(p[0], p[2]) if p else []
            names = " + ".join(s.name for s in pair)
            print(f"  {names:<33} " + (f"centre at live frame {hits[0][1]:.1f}, {100 * hits[0][2][1]:+.0f} cm, "
                                       f"{100 * hits[0][2][2]:.0f} cm up" if hits else "no crossing in view"))
    return dict(cameras={s.name: calib.centre_of(s.cal).tolist() for s in shots},
                timing={k: list(v) for k, v in timing.items()}, t=T.tolist(), ball=X.tolist(),
                fit=fit.tolist(), scatter=scatter.tolist(), span=list(span),
                crossings=[dict(part=p, t=tc, ball=x.tolist()) for p, tc, x in found])


def strip(shots, timing, moments, out):
    """Rows = cameras, columns = shared live moments, with the goal line and pylon drawn in."""
    rows = []
    for s in shots:
        F = video.read_all(s.cal["video"])
        c, m = timing[s.name]
        tiles = []
        for t in moments:
            f = int(np.clip(round(c + m * t), 0, len(F) - 1))
            img = cv2.resize(F[f], None, fx=2, fy=2)
            if s.cam_frames[0] <= f <= s.cam_frames[-1]:
                calib.draw(img, s.P[np.searchsorted(s.cam_frames, f)], s.cal["mirror"], s.cal["gap"])
            img = cv2.resize(img, (480, 270))
            cv2.putText(img, f"{s.name} f{f} = live {t:.1f}", (6, 22), 0, 0.6, (0, 0, 255), 2)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(out, np.vstack(rows))


def main(paths):
    if len(paths) < 2:
        raise SystemExit(__doc__)
    shots = [Shot(p) for p in paths]
    timing = find_timing(shots)
    result = report(shots, timing)
    base = paths[0].replace(".calib.json", "")
    with open(base + ".sync.json", "w") as fh:
        json.dump(result, fh, indent=1)
    middle = result["crossings"][0]["t"] if result["crossings"] else np.mean(result["span"])
    strip(shots, timing, middle + np.array([-3, -2, -1, 0, 1, 2]), base + ".sync.jpg")
    print(f"\n-> {base}.sync.json, {base}.sync.jpg")


if __name__ == "__main__":
    main(sys.argv[1:])

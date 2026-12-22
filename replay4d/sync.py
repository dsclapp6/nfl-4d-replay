"""Put every shot of a play on one clock.

    python -m replay4d.sync footage/my-play/play.json

Replays are slow motion at an unknown rate and start at an unknown moment, so
    replay frame = c + m * (live frame)            with c, m unknown.
At the right (c, m) the sight lines to the ball from different cameras meet at one 3D point; wrong timing
makes them miss. Every pair of shots is searched on a grid. Three replays need only three of the six pairs
to fix all the timing, so each such choice is tried, the best are refined on all pairs at once, and the
one all cameras agree on wins.

The first shot in play.json must be the live one. Needs <shot>.track.npz and <shot>.ball.npz.
Saves <play folder>/sync.json: {shot: [frames, live frames]}. One steady speed per replay is only a first guess;
body.py lets the speed change during a replay.
"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from replay4d import calib, video

CAP = 0.25             # m: a miss beyond this counts as an outlier
MIN_OVERLAP = 8        # shared samples needed to score a timing
RATES = np.geomspace(0.5, 16, 120)     # slow-motion factors tried
PAIR_RATES = np.geomspace(1 / 16, 16, 200)


class Shot:
    """One camera's view: cameras, ball track, and what they need to be read at fractional frames."""

    def __init__(self, base, blob=False):
        for step in ("track", "ball"):
            if not Path(f"{base}.{step}.npz").exists():
                raise SystemExit(f"{base}.{step}.npz is missing; run the {step} step first")
        cam, ball = video.read_arrays(f"{base}.track.npz"), video.read_arrays(f"{base}.ball.npz")
        self.blob = blob                                     # the ball was followed together with the glove
        self.name, self.video = Path(base).name, f"{base}.mp4"
        self.mirror = bool(cam["mirror"])
        F = calib.world_flip(self.mirror)                    # so that P takes plain corner coordinates
        self.P = np.concatenate([cam["P"][:, :, :3] @ F, cam["P"][:, :, 3:]], 2)
        self.cam_frames, self.size, self.offset = cam["frames"], cam["size"], cam["offset"]
        self.frames, self.uv = ball["frames"].astype(float), ball["uv"]

    def camera(self, f):
        """Camera matrices at fractional frames, and whether the camera is known there."""
        f = np.asarray(f, float)
        i = np.clip(np.searchsorted(self.cam_frames, np.round(f)), 0, len(self.cam_frames) - 1)
        return self.P[i], (f >= self.cam_frames[0] - 0.5) & (f <= self.cam_frames[-1] + 0.5)

    def at(self, f):
        """Ball pixel, camera and validity at fractional frames."""
        uv = np.c_[np.interp(f, self.frames, self.uv[:, 0]), np.interp(f, self.frames, self.uv[:, 1])]
        P, ok = self.camera(f)
        return uv, P, ok & (f >= self.frames[0]) & (f <= self.frames[-1])


class Clock:
    """Turns frames of one shot into live frames and back. Operators change speed mid-replay, so it is a line
    that may bend at a few known frames."""

    def __init__(self, frames, live):
        self.frames, self.at = np.array(frames, float), np.array(live, float)

    @classmethod
    def steady(cls, c, m):
        return cls([c, c + 100 * m], [0, 100])

    def _convert(self, v, x, y):
        v = np.asarray(v, float)
        i = np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)        # the first and last pieces run on forever
        return y[i] + (v - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])

    def live(self, f):
        return self._convert(f, self.frames, self.at)

    def frame(self, t):
        return self._convert(t, self.at, self.frames)

    def rate(self, f):
        """Replay frames per live frame around frame f."""
        return 2 / (self.live(np.asarray(f, float) + 1) - self.live(np.asarray(f, float) - 1))


def save_clocks(path, clocks):
    json.dump({k: [c.frames.tolist(), c.at.tolist()] for k, c in clocks.items()}, open(path, "w"), indent=1)


def load_clocks(path):
    return {k: Clock(*v) for k, v in video.read_json(path).items()}


def load(path):
    play = video.read_play(path)
    shots = [Shot(Path(path).parent / name, blob=not shot.get("ball_half")) for name, shot in play["shots"].items()]
    if len({s.mirror for s in shots}) > 1:
        raise SystemExit("the shots disagree on which corner of the field this is; recheck the field marks")
    return shots


def focal(P, size):
    return np.linalg.norm(P[..., 0, :3] - size[0] / 2 * P[..., 2, :3], axis=-1)


def triangulate(uvs, Ps, focals):
    """Many moments at once. uvs: per view (N,2); Ps: per view (N,3,4); focals: per view (N,).
    Returns X (N,3) and how far each sight line passes from it, (N, views) in meters."""
    A = np.concatenate([np.stack([uv[:, :1] * P[:, 2] - P[:, 0], uv[:, 1:] * P[:, 2] - P[:, 1]], 1) / f[:, None, None]
                        for uv, P, f in zip(uvs, Ps, focals)], 1)            # dividing by f turns px * depth into m
    X = np.linalg.solve(np.einsum("nki,nkj->nij", A[:, :, :3], A[:, :, :3]), -np.einsum("nki,nk->ni", A[:, :, :3], A[:, :, 3])[..., None])[..., 0]
    r = np.einsum("nki,ni->nk", A[:, :, :3], X) + A[:, :, 3]
    return X, np.linalg.norm(r.reshape(len(X), -1, 2), axis=2)


def score(a, b, c, m):
    """How badly shot b (frame = c + m * frame of a) disagrees with shot a about the ball (m^2).
    Samples at both shots' frames, so a slow-motion replay isn't judged on a few live frames."""
    t = np.r_[a.frames, (b.frames - c) / m]
    uv_a, P_a, ok_a = a.at(t)
    uv_b, P_b, ok_b = b.at(c + m * t)
    ok = ok_a & ok_b
    if ok.sum() < MIN_OVERLAP:
        return np.inf
    _, miss = triangulate([uv_a[ok], uv_b[ok]], [P_a[ok], P_b[ok]], [focal(P_a[ok], a.size), focal(P_b[ok], b.size)])
    return float(np.mean(np.minimum(miss, CAP) ** 2))


def search(a, b, rates):
    """Best (cost, c, m) of b relative to a: coarse grid over rate and offset, then fine."""
    def grid(rates, offsets):
        return min((score(a, b, c, m), c, m) for m in rates for c in offsets(m))
    _, c0, m0 = grid(rates, lambda m: np.arange(b.frames[0] - m * a.frames[-1], b.frames[-1] - m * a.frames[0], max(1.0, m / 3)))
    mid = (a.frames[0] + a.frames[-1]) / 2       # vary the rate while keeping b's frame at mid fixed
    return grid(m0 * np.linspace(0.92, 1.08, 33),
                lambda m: c0 + (m0 - m) * mid + np.arange(-2, 2.01, 0.1) * max(1.0, m / 3))


def refine(shots, x):
    """Coordinate descent on x = [(c, m) per replay], scored on all pairs. Returns cost, x."""
    def cost(x):
        T = np.vstack([[0.0, 1.0], x])
        return sum(score(shots[i], shots[j], T[j, 0] - T[j, 1] / T[i, 1] * T[i, 0], T[j, 1] / T[i, 1])
                   for i, j in itertools.combinations(range(len(shots)), 2))
    x = np.array(x, float)
    steps = np.stack([np.ones(len(x)), 0.02 * x[:, 1]], 1)
    best = cost(x)
    mid = np.mean(shots[0].frames)
    for _ in range(6):
        improved = np.isfinite(best)
        while improved:
            improved = False
            for i, k, sign in itertools.product(range(len(x)), (0, 1), (-1, 1)):
                y = x.copy()
                y[i, k] += sign * steps[i, k]
                if k == 1:
                    y[i, 0] -= sign * steps[i, 1] * mid      # turn about the middle, not about frame 0
                if (c := cost(y)) < best:
                    x, best, improved = y, c, True
        steps /= 2.5
    return best, x


def find_timing(shots):
    """{shot name: (c, m)}, with shot frame = c + m * live frame."""
    n, pairs = len(shots), {}
    for i, j in itertools.combinations(range(n), 2):
        cost, c, m = search(shots[i], shots[j], PAIR_RATES if i else RATES)
        if np.isfinite(cost):
            pairs[i, j] = (c, m)
            print(f"  {shots[j].name} against {shots[i].name}: {m:.2f}x, sight lines miss by {100 * np.sqrt(cost):.1f} cm RMS")
    fits = []
    for tree in itertools.combinations(pairs, n - 1):
        T = {0: (0.0, 1.0)}
        for _ in tree:                                       # walk outward from the live shot
            for i, j in tree:
                c, m = pairs[i, j]
                if i in T and j not in T:
                    T[j] = (c + m * T[i][0], m * T[i][1])
                elif j in T and i not in T:
                    T[i] = ((T[j][0] - c) / m, T[j][1] / m)
        if len(T) == n:
            fits.append(refine(shots, [T[k] for k in range(1, n)]))
    if not fits or not np.isfinite(min(f[0] for f in fits)):
        raise SystemExit("the ball tracks never overlap in time; every shot must show the ball at a shared moment")
    cost, x = min(fits, key=lambda f: f[0])
    print(f"  all {len(shots)} together: {100 * np.sqrt(cost / (n * (n - 1) / 2)):.1f} cm RMS")
    return {s.name: tuple(map(float, v)) for s, v in zip(shots, [(0.0, 1.0), *x])}


def main(path):
    timing = find_timing(load(path))
    for name, (c, m) in timing.items():
        print(f"{name} frame = {c:.2f} + {m:.3f} x live frame")
    save_clocks(Path(path).parent / "sync.json", {k: Clock.steady(*v) for k, v in timing.items()})


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

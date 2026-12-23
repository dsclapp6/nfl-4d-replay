"""Place the ball when one camera sees it well and no other does, so that sight lines alone say little about how far away it is.

    python -m replay4d.oneway footage/my-play/play.json

One picture gives the ball's direction and tilt well and its distance badly. The distance comes from the player: the hands
that hold the ball belong to a body whose shoe is planted on the grass and whose arm hits the pylon (see held() in body.py).
It gets less certain away from the moments a limb touches something whose place is known. How far it may be off is carried
into the ball's stated error, which is therefore long along the line of sight.

A second camera that sees the ball only as a small blob still helps: its "middle" marks fix the distance where it has them.

Marks live in <play folder>/ball_marks.json, the shot that sees the ball well first: {shot: {"stripe": {frame: [[x, y], ...]}, "rim": {frame: [[x, y], ...]},
"far": {...},
"middle": {frame: [x, y]}}}. "stripe" points lie on the painted ring near the end that faces the camera, "far" points on the other one, "rim" points on the ball's
edge, and "middle" is the middle of a ball in plain view. Between marks the ball stays with the hands,
or with one of them if the first shot says "hold": ["wrist_l"]. "until": 40 says the ball is still in hand, out of sight, up to that live
moment; without it nothing is claimed after the last mark.
Needs bodies.npz. Saves <play folder>/outline.npz, like outline.py, with the spread of place and tilt at every moment.
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from replay4d import outline, sync, video
from replay4d.body import STEP
from replay4d.people import J

STRIPE = 0.058                    # m from the ball's middle to its painted ring, give or take STRIPE_OFF
STRIPE_OFF = 0.008
MARK, RIM, MIDDLE = 1.0, 1.2, 3.0  # px: how exactly each kind of mark can be read
DEPTH = 0.12                      # m: the ball against the hands, and the hands against the planted shoe, along the sight line, for the play as a whole
WANDER = 0.05                     # m: and from one moment to the next
DRIFT, MOST = 0.03, 0.30          # m per live frame away from the nearest moment a limb touched something whose place is known, up to MOST
HANDS = 0.12                      # m: the ball's middle from the middle of both wrists, while it is out of sight
SHOE, FOOT = 0.04, 0.08            # m: from a toe joint to the edge of the shoe, and how far off a planted foot may be: two cameras 80 degrees apart miss each other by about this
MOVE, TILT = 0.012, 0.12          # m and radians per half live frame, twice: how sharply path and tilt may bend


def ring(P, c, a, end=1):
    """The painted ring near one end of the ball in the picture: (73, 2) px."""
    e = np.cross(a, [0.3, 0.2, 0.9])
    e /= np.linalg.norm(e)
    s = np.linspace(0, 2 * np.pi, 73)[:, None]
    X = c + end * STRIPE * a + np.interp(STRIPE, outline.SLICE, outline.RADIUS) * (np.cos(s) * e + np.sin(s) * np.cross(a, e))
    q = np.c_[X, np.ones(len(X))] @ P.T
    return q[:, :2] / q[:, 2:]


def off_line(uv, L):
    """From the nearest spot on the polyline L to uv, in px."""
    d = np.diff(L, axis=0)
    s = np.clip(((uv - L[:-1]) * d).sum(1) / (d ** 2).sum(1), 0, 1)
    gap = uv - L[:-1] - s[:, None] * d
    return gap[(gap ** 2).sum(1).argmin()]


def fit(P, live, marks, t, hands, pins=(), also=(), tries=((0.4, -0.2), (1.4, -0.5), (6.6, -0.2))):
    """also: [(camera, moment, middle)] from other shots. pins: live moments when a limb touched something whose place is known. P, live: camera and moment of every frame. hands (len(t), 3): the middle of the wrists that hold the ball."""
    n, N = len(t), outline.normals(64)
    eye = -np.linalg.solve(P[0][:, :3], P[0][:, 3])
    far = hands - eye
    u = far / np.linalg.norm(far, axis=1, keepdims=True)
    side = np.stack([np.cross(u, [0, 0, 1.0]), np.cross(u, np.cross(u, [0, 0, 1.0]))], 1)
    frames = {k: {int(f): np.atleast_2d(np.array(v, float)) for f, v in marks.get(k, {}).items() if t[0] <= live[int(f)] <= t[-1]} for k in ("stripe", "far", "rim", "middle")}
    marked = np.array(sorted({float(live[f]) for v in frames.values() for f in v}))
    alone = np.clip(np.abs(t[:, None] - marked).min(1) / 2, 0, 1)                     # 1 where no mark is near: only then the hands say where it is

    def at(x, f):
        return moment(x, live[f])

    def moment(x, when):
        k = np.clip((when - t[0]) / STEP, 0, n - 1.001)
        i, q = int(k), k % 1
        c, e = x[:3 * n].reshape(n, 3), x[3 * n:5 * n].reshape(n, 2)
        return (1 - q) * c[i] + q * c[i + 1], outline.axis((1 - q) * e[i] + q * e[i + 1])

    def residuals(x):
        c, e, shift = x[:3 * n].reshape(n, 3), x[3 * n:5 * n].reshape(n, 2), x[5 * n]
        out = []
        for kind, end in (("stripe", 1), ("far", -1)):
            for f, points in frames[kind].items():
                L = ring(P[f], *at(x, f), end)
                out += [off_line(p, L) / MARK for p in points]
        for f, points in frames["rim"].items():
            m, a = at(x, f)
            reach = outline.edge(P[f][None], m[None], a[None], N)[0][0]
            out.append((points @ N.T - reach).max(1) / RIM)
        for f, points in frames["middle"].items():
            q = P[f] @ np.r_[at(x, f)[0], 1]
            out.append((points[0] - q[:2] / q[2]) / MIDDLE)
        for Q, when, uv in also:
            q = Q @ np.r_[moment(x, when)[0], 1]
            out.append((uv - q[:2] / q[2]) / MIDDLE)
        d = c - hands
        out += [((d * u).sum(1) - shift) / WANDER, [shift / DEPTH], (np.einsum("nki,ni->nk", side, d) * alone[:, None] / HANDS).ravel(),
                (np.diff(c, 2, axis=0) / MOVE).ravel(), (np.diff(e, 2, axis=0) / TILT).ravel(), (np.diff(e, axis=0) / 0.4).ravel()]
        return np.concatenate([np.ravel(v) for v in out])

    # every mark touches two moments and every other term at most three, so most of the matrix is empty
    size = 5 * n + 1
    def jac(x):
        base, J_ = residuals(x), np.zeros((len(residuals(x)), size))
        h = 1e-5
        for start in range(3):                                                      # moments three apart share a step: no residual sees two of them
            for q in range(5):
                k = np.arange(start, n, 3)
                col = 3 * k + q if q < 3 else 3 * n + 2 * k + q - 3
                y = x.copy()
                y[col] += h
                d = (residuals(y) - base) / h
                J_[:, col] = np.where(owner[:, k], d[:, None], 0)
        y = x.copy()
        y[-1] += h
        J_[:, -1] = (residuals(y) - base) / h
        return J_

    rows = []
    for kind in ("stripe", "far", "rim", "middle"):
        for f, points in frames[kind].items():
            k = int(np.clip((live[f] - t[0]) / STEP, 0, n - 1.001))
            rows += [{k, k + 1}] * (len(points) * (1 if kind == "rim" else 2))
    for _, when, _ in also:
        k = int(np.clip((when - t[0]) / STEP, 0, n - 1.001))
        rows += [{k, k + 1}] * 2
    rows += [{k} for k in range(n)] + [set()] + [{k} for k in range(n) for _ in range(2)]
    rows += [{k, k + 1, k + 2} for k in range(n - 2) for _ in range(3)] + [{k, k + 1, k + 2} for k in range(n - 2) for _ in range(2)]
    rows += [{k, k + 1} for k in range(n - 1) for _ in range(2)]
    owner = np.zeros((len(rows), n), bool)
    for i, ks in enumerate(rows):
        owner[i, list(ks)] = True

    best = None
    for tilt in tries:
        x = np.r_[hands.ravel(), np.tile(tilt, n), 0]
        r = least_squares(residuals, x, jac=jac, loss="soft_l1", f_scale=2.0, x_scale=np.r_[np.full(3 * n, .02), np.full(2 * n, .1), .05], max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    A = jac(best.x)
    V = np.linalg.inv(A.T @ A + 1e-9 * np.eye(size))
    spot = np.array([np.r_[3 * k:3 * k + 3, 3 * n + 2 * k:3 * n + 2 * k + 2] for k in range(n)])
    spread = np.array([V[np.ix_(k, k)] for k in spot])
    spread[:, [0, 1, 2], [0, 1, 2]] += STRIPE_OFF ** 2
    away = np.abs(t[:, None] - np.array(pins or [np.inf])).min(1)
    spread[:, :3, :3] += np.minimum(DRIFT * away, MOST)[:, None, None] ** 2 * u[:, :, None] * u[:, None]
    return dict(t=t, ball=best.x[:3 * n].reshape(n, 3), tilt=best.x[3 * n:5 * n].reshape(n, 2), spread=spread, cost=best.cost, shift=best.x[-1],
                marked=np.array(sorted(frames["stripe"] | frames["far"] | frames["rim"])), miss=residuals(best.x)[:2 * sum(len(v) for k in ("stripe", "far") for v in frames[k].values())])


def footing(step, d, draws=4000):
    """How far inside the sideline the outer edge of a planted shoe is, as draws in m. step, from play.json: {"foot": "r", "planted":
    [first, last live moment]}, for the step that decides a catch."""
    now = (d["t"] >= step["planted"][0]) & (d["t"] <= step["planted"][1])
    near = min(np.median(d["p0"][now, J[f"{n}_{step['foot']}"], 1]) for n in ("toe", "heel", "small_toe")) - SHOE
    return near + np.random.default_rng(0).normal(0, np.hypot(FOOT, outline.LINE_OFF), draws)


def main(path):
    folder = Path(path).parent
    shots, clocks, marks = sync.load(path), sync.load_clocks(folder / "sync.json"), video.read_json(folder / "ball_marks.json")
    d = video.read_arrays(folder / "bodies.npz")
    name, m = next(iter(marks.items()))
    s = next(s for s in shots if s.name == name)
    frames = s.cam_frames
    hands = d["p0"][:, [J[w] for w in m.get("hold", ("wrist_l", "wrist_r"))]].mean(1)
    kernel = np.array([1, 2, 3, 2, 1]) / 9
    hands = np.stack([np.convolve(np.pad(v, 2, "edge"), kernel, "valid") for v in hands.T], 1)
    touched = [c for c in video.read_play(path).get("contacts", []) if c["player"] == 0 and c["at"][0] is not None]
    pins = [float(clocks[c["shot"]].live(np.mean(c["frames"]))) for c in touched]
    also = [(o.camera(np.array([float(f)]))[0][0], float(clocks[o.name].live(float(f))), np.array(uv, float)) for o in shots if o is not s for f, uv in marks.get(o.name, {}).get("middle", {}).items()]
    pins += [when for _, when, _ in also]
    o = fit(s.camera(frames)[0], clocks[name].live(frames), m, d["t"], hands, pins, also)
    seen, which = clocks[name].live(np.array(sorted({int(f) for k, v in m.items() if k not in ("hold", "until") for f in v}), float)), shots.index(s)
    use = (d["t"] >= seen[0] - 1) & (d["t"] <= max(seen[-1] + 1, m.get("until", 0)))                    # nothing is claimed about the ball outside the marked pictures
    o.update({k: o[k][use] for k in ("t", "ball", "tilt", "spread")})
    o["until"] = max(seen[-1], m.get("until", 0))
    np.savez(folder / "outline.npz", **o, shot=np.full(len(o["marked"]), which), frame=o["marked"])
    goal, side = outline.ranges(o, clocks[name].live(o["marked"]))
    print(f"cost {o['cost']:.1f}; stripe marks missed by {np.median(np.abs(o['miss'])) * MARK:.1f} px; depth moved {100 * o['shift']:.0f} cm")
    for f, g, y in zip(o["marked"], goal, side):
        (a, b), (c, e) = (100 * np.percentile(v, [5, 95]) for v in (g, y))
        print(f"  frame {f}: front {a:+.0f} to {b:+.0f} cm before the goal line, over it in {(g < 0).mean():.0%}; near side {c:+.0f} to {e:+.0f} cm inside the sideline")
    verdict = dict(verdict="undetermined", reason="Every camera looks from the same side, so how far along the line of sight the ball was cannot be settled.")
    if step := video.read_play(path).get("step"):
        inside = footing(step, d)
        lo, hi = np.percentile(inside, [5, 95])
        print(f"  the foot that comes down with the ball: {100 * lo:+.0f} to {100 * hi:+.0f} cm inside the sideline")
        verdict = dict(verdict="in bounds" if lo > 0 else "out of bounds" if hi < 0 else "undetermined", foot=[lo, hi], reason=f"The foot that comes down with the ball in hand is {100 * lo:.0f} to {100 * hi:.0f} cm inside the sideline.")
    (folder / "call.json").write_text(json.dumps(verdict))


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

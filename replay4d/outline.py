"""Fit the ball's true outline: where its middle is, which way its long axis points, and how sure both are.

    python -m replay4d.outline footage/my-play/play.json

ball.py follows a red-brown blob, which is often the glove as well as the ball. This step looks for the leather alone.
A ball's shape is known: 28.3 cm long, 17.1 cm wide, round about its long axis. So for any place and tilt the edge it
would show in a picture is known too, and one path of places and tilts has to match the edges in every camera at once.
  1. Every pixel near the ball is called leather, glove or background, by its color next to a few pictures marked by hand.
  2. Along 32 directions, find where the picture goes from leather to background near where the drawn edge lies.
     Edges covered by a hand, a helmet or the pylon are left out, not guessed.
  3. Move the path until drawn and seen edges meet. The replays' clocks and, for shots marked "loose", the camera's
     aim in each picture are fitted along. Repeat 2 and 3 with a shorter reach.

Marks live in <play folder>/ball_marks.json: {shot: {"use": [first, last live frame], "loose": px,
"frames": {frame: {"leather": [[x, y], ...], "gloves": [[[x, y], ...], ...], "rim": [[x, y], ...], "clear": [[x, y], ...]}}}}. "leather" and
"gloves" are outlines that teach the colors. "rim" points lie on the ball's edge, for moments when color is not enough.
"clear" points show what lies behind the ball, so the ball cannot reach that far.
Needs bodies.npz. Saves <play folder>/outline.npz and the refined clocks in sync.json.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from replay4d import sync, video
from replay4d.body import STEP

HALF, WIDE = 0.1415, 0.0855            # m: half length and half width
SLICE = HALF * np.sin(np.linspace(-1, 1, 33) * np.pi / 2)
RADIUS = WIDE * np.maximum(0, 1 - (SLICE / HALF) ** 2) ** 0.6
INNER = np.sqrt((SLICE[:, None] - SLICE) ** 2 + RADIUS ** 2).min(1)            # the largest sphere around each spot on the long axis that stays inside
ROUND = 32                             # directions in which the edge is looked for
SAMPLE = 0.25                          # px between looks along each direction
DEEP = 0.1                             # of the ball's length: how far in from the edge it must still be leather
KNOTS = 7                              # places where a replay's clock may change speed
EDGE_PX = 1.0                          # px: how exactly an edge can be read
LINE_OFF = 0.02                        # m: the painted lines themselves, which every camera was placed by, may be off by this
CAMERA_OFF = 0.03                      # m near the pylon: a whole camera may be off by this, as in call.py
MOVE, TILT = 0.01, 0.12                # m and radians per half live frame, twice: how sharply path and tilt may bend (0.01 is 3.7 g, about what an arm can do)


def normals(n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[np.cos(a), np.sin(a)]


def axis(e):
    """Unit vectors along the ball from (azimuth, elevation)."""
    return np.stack([np.cos(e[..., 1]) * np.cos(e[..., 0]), np.cos(e[..., 1]) * np.sin(e[..., 0]), np.sin(e[..., 1])], -1)


def edge(P, c, a, N):
    """Where the ball ends in a picture in the directions N (k, 2): how far along each (m, k), and the points (m, k, 2).
    P (m, 3, 4), middles c (m, 3), long axes a (m, 3). Treats the camera as flat across the ball itself."""
    h = np.einsum("mij,mj->mi", P[:, :, :3], c) + P[:, :, 3]
    uv = h[:, :2] / h[:, 2:]
    turn = (P[:, :2, :3] - uv[:, :, None] * P[:, 2:, :3]) / h[:, 2, None, None]
    d = np.einsum("ki,mij->mkj", N, turn)
    along = np.einsum("mkj,mj->mk", d, a)
    across = np.sqrt(np.maximum((d ** 2).sum(2) - along ** 2, 1e-12))
    reach = along[..., None] * SLICE + across[..., None] * RADIUS
    z = reach.argmax(2)
    out = SLICE[z][..., None] * a[:, None] + (RADIUS[z] / across)[..., None] * (d - along[..., None] * a[:, None])
    return uv @ N.T + reach.max(2), uv[:, None] + np.einsum("mij,mkj->mki", turn, out)


def reach(a, d):
    """How far the ball's surface lies from its middle in the direction d, for long axes a (n, 3)."""
    along = a @ np.asarray(d, float)
    return (np.abs(along)[:, None] * SLICE + np.sqrt(np.maximum(1 - along ** 2, 0))[:, None] * RADIUS).max(1)


def ranges(o, at, draws=400):
    """The ball at live moments `at` with its error: (len(at), draws) distances in m from its nearest point to the goal line
    (below 0: over it) and to the sideline (below 0: some of it is over the line)."""
    rng, goal, side = np.random.default_rng(0), [], []
    for x in at:
        k = np.clip((x - o["t"][0]) / STEP, 0, len(o["t"]) - 1.001)
        i, q = int(k), k % 1
        mean, V = ((1 - q) * v[i] + q * v[i + 1] for v in (np.c_[o["ball"], o["tilt"]], o["spread"]))
        v = rng.multivariate_normal(mean, V, draws, method="eigh")
        a = axis(v[:, 3:])
        off = rng.normal(0, LINE_OFF, (2, draws))
        goal.append(v[:, 0] - reach(a, [1, 0, 0]) + off[0])
        side.append(v[:, 1] - reach(a, [0, 1, 0]) + off[1])
    return np.array(goal), np.array(side)


def crossed(o, by, pylon=0.0, draws=40000):
    """The share of rebuilds in which the ball broke the goal line, over or inside the pylon, no later than each live moment
    in `by`. pylon: how far it stands outside the sideline, in m. A rebuild keeps one error all the way through."""
    rng = np.random.default_rng(0)
    z, off, at = rng.normal(size=(draws, 5)), rng.normal(0, LINE_OFF, (2, draws)), np.arange(o["t"][0], max(by) + 0.01, STEP / 4)
    past, inside = [], []
    for x in at:
        k = np.clip((x - o["t"][0]) / STEP, 0, len(o["t"]) - 1.001)
        i, q = int(k), k % 1
        mean, V = ((1 - q) * v[i] + q * v[i + 1] for v in (np.c_[o["ball"], o["tilt"]], o["spread"]))
        v = mean + z @ np.linalg.cholesky(V + 1e-12 * np.eye(5)).T
        a = axis(v[:, 3:])
        past.append(v[:, 0] - reach(a, [1, 0, 0]) + off[0] < 0)
        inside.append(v[:, 1] + reach(a, [0, 1, 0]) + off[1] > -pylon)
    first = np.argmax(past, 0)
    good = np.array(inside)[first, np.arange(draws)]
    return [float((np.array(past)[at <= x + 1e-6].any(0) & good).mean()) for x in by]


# ---- which pixels are leather -------------------------------------------------------------------

def feature(img):
    i = cv2.GaussianBlur(img, (0, 0), 0.6).astype(np.float32)
    return np.concatenate([i, cv2.cvtColor(i / 255, cv2.COLOR_BGR2HSV)[..., 1:2] * 60], -1)


def teach(film, frames):
    """A color classifier for one shot from its marked pictures: 0 background, 1 leather, 2 glove."""
    X, Y = [], []
    for f, m in frames.items():
        if "leather" not in m:
            continue
        img, shapes = film[int(f)], [np.round(np.array(p)).astype(np.int32) for p in [m["leather"], *m.get("gloves", [])]]
        what = np.zeros(img.shape[:2], np.uint8)
        for p in shapes[1:]:
            cv2.fillPoly(what, [p], 2)
        cv2.fillPoly(what, [shapes[0]], 1)
        x, y, w, h = cv2.boundingRect(np.concatenate(shapes))
        close, near = np.zeros_like(what), np.zeros_like(what)
        near[max(0, y - h):y + 2 * h, max(0, x - w):x + 2 * w] = 1
        cv2.fillConvexPoly(close, cv2.convexHull(np.concatenate(shapes)), 1)
        near[cv2.dilate(close, np.ones((9, 9) if w > 45 else (5, 5))) > 0] = 0
        F = feature(img)
        for c, here in ((0, near == 1), (1, what == 1), (2, what == 2)):
            X.append(F[here])
            Y.append(np.full(here.sum(), c))
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y)
    pick = np.concatenate([np.random.default_rng(0).choice(np.flatnonzero(Y == c), 1500) for c in np.unique(Y)])
    near = cv2.ml.KNearest_create()
    near.train(X[pick], cv2.ml.ROW_SAMPLE, Y[pick].astype(np.float32))
    return near


def classify(model, img, x0, y0, x1, y1):
    """Share of background, leather and glove for every pixel of a window."""
    F = feature(img)[y0:y1, x0:x1]
    votes = model.findNearest(F.reshape(-1, 4), 25)[2]
    R = np.stack([(votes == c).mean(1) for c in range(3)], 1).reshape(*F.shape[:2], 3).astype(np.float32)
    H = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[y0:y1, x0:x1]
    R[(H[..., 0] >= 6) & (H[..., 0] <= 22) & (H[..., 1] > 110) & (H[..., 2] > 170)] = 1, 0, 0        # the pylon's orange
    return R


def look(shares, corner, points, N, size, reach):
    """How far out from each drawn edge point the real edge lies, in px; NaN where no clean edge shows. size: px of ball length."""
    deep = max(2, DEEP * size)
    at = np.arange(-reach - deep - 1, reach + 4.01, SAMPLE)
    XY = points[:, None] + N[:, None] * at[None, :, None] - corner
    back, leather, glove = (map_coordinates(shares[..., c], [XY[..., 1], XY[..., 0]], order=1, mode="constant", cval=-1) for c in range(3))
    out, n = np.full(len(N), np.nan), int(deep / SAMPLE)
    for k, (o, l, g) in enumerate(zip(back, leather, glove)):
        for j in np.flatnonzero((o[:-1] < 0.5) & (o[1:] >= 0.5)):
            d = at[j] + SAMPLE * (0.5 - o[j]) / (o[j + 1] - o[j])
            if (abs(d) <= reach and j >= n and j + 8 < len(at) and not abs(d) >= abs(out[k]) and o[j - n:j - 2].min() >= 0
                    and l[j - n:j - 1].mean() > 0.8 and g[j - n:j - 1].max() < 0.4 and o[j + 3:j + 8].min() > 0.6):
                out[k] = d
    return out


# ---- the fit ------------------------------------------------------------------------------------

def fit(shots, films, clocks, marks, path, start, rounds=14, say=print):
    """path: (t, middles) to start near; start: (azimuth, elevation) to start from, or one per moment of path. Returns a dict."""
    hand = {s.name: [int(f) for f, m in marks[s.name]["frames"].items() if "rim" in m] for s in shots}
    known = [x for s in shots for x in (*marks[s.name]["use"], *clocks[s.name].live(np.array(hand[s.name], float)))]
    t0, t1 = np.floor(min(known)), np.ceil(max(known))
    t = np.arange(t0 - 1, t1 + 1.01, STEP)
    n, N, N2 = len(t), normals(ROUND), normals(96)
    at = lambda v: np.stack([np.interp(t, path[0], x) for x in np.asarray(v).T], 1)
    B, E0 = at(path[1]), at(np.broadcast_to(start, (len(path[0]), 2)))
    models = {s.name: teach(films[s.name], marks[s.name]["frames"]) for s in shots}
    use, rims = [], []
    for i, s in enumerate(shots):
        for f in s.cam_frames.astype(int):
            live, m = float(clocks[s.name].live(f)), marks[s.name]["frames"].get(str(f), {})
            rim = m.get("rim")
            if t[0] + 1 < live < t[-1] - 1 and (rim or marks[s.name]["use"][0] <= live <= marks[s.name]["use"][1]):
                rims += [(len(use), p, 1) for p in rim or []] + [(len(use), p, 0) for p in m.get("clear", [])]
                use.append((i, f, s.camera([f])[0][0], live, float(clocks[s.name].rate(f)), rim is None))
    which, frame, P, live0, rate, free = (np.array(v) for v in zip(*use))
    M, knots, others = len(use), np.linspace(t[0], t[-1], KNOTS), len(shots) - 1
    slack = np.array([marks[s.name].get("loose", 0) for s in shots], float)
    loose = np.flatnonzero(slack[which])
    RI, RP, on = (np.array(v) for v in zip(*rims)) if rims else (np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int))
    e1, e2 = 5 * n, 5 * n + KNOTS * others
    px = np.array([sync.focal(p, shots[i].size) / (p[2] @ np.r_[B[np.abs(t - l).argmin()], 1]) for i, p, l in zip(which, P, live0)])        # px per m

    def parts(x):
        return x[:3 * n].reshape(n, 3), x[3 * n:e1].reshape(n, 2), x[e1:e2].reshape(others, KNOTS), x[e2:].reshape(-1, 2)

    def drawn(x, dirs, only=slice(None)):
        c, e, late, aim = parts(x)
        live = (live0 + np.array([np.interp(l, knots, late[i - 1]) if i else 0 for i, l in zip(which, live0)]))[only]
        k = np.clip((live - t[0]) / STEP, 0, n - 1.001)
        j, q = k.astype(int), (k % 1)[:, None]
        far, points = edge(P[only], (1 - q) * c[j] + q * c[j + 1], axis((1 - q) * e[j] + q * e[j + 1]), dirs)
        move = np.zeros((M, 2))
        move[loose] = aim
        move = move[only]
        return far + move @ dirs.T, points + move[:, None], j

    def off_rim(x):
        d = (RP @ N2.T - drawn(x, N2, RI)[0]).max(1) if len(RI) else np.zeros(0)
        return np.where(on, d, np.minimum(d, 0))

    def residuals(x, seen, weight):
        c, e, late, aim = parts(x)
        near = np.flatnonzero(np.diff(loose) == 1)
        return np.r_[((drawn(x, N)[0] - seen) * weight).ravel(), 0.85 * off_rim(x) / EDGE_PX,
                     (np.diff(c, 2, axis=0) / MOVE).ravel(), (np.diff(e, 2, axis=0) / TILT).ravel(), (np.diff(e, axis=0) / 0.4).ravel(),
                     late.ravel() / 1.5, (np.diff(late, axis=1) / 0.4).ravel(), (c - B).ravel() / 0.5, (aim / slack[which[loose], None]).ravel(), ((aim[near + 1] - aim[near]) / 2).ravel()]

    def pattern(j, rows):
        S = lil_matrix((rows, e2 + 2 * len(loose)), dtype=int)
        order = {m: a for a, m in enumerate(loose)}
        for lo, hi, m in [(m * ROUND, (m + 1) * ROUND, m) for m in range(M)] + [(M * ROUND + a, M * ROUND + a + 1, m) for a, m in enumerate(RI)]:
            a, b = max(j[m] - 2, 0), min(j[m] + 4, n)
            S[lo:hi, 3 * a:3 * b] = S[lo:hi, 3 * n + 2 * a:3 * n + 2 * b] = 1
            if which[m]:
                S[lo:hi, e1 + KNOTS * (which[m] - 1):e1 + KNOTS * which[m]] = 1
            if m in order:
                S[lo:hi, e2 + 2 * order[m]:e2 + 2 * order[m] + 2] = 1
        r = M * ROUND + len(RI)
        for k in range(3 * (n - 2)):
            S[r + k, [k, k + 3, k + 6]] = 1
        r += 3 * (n - 2)
        for k in range(2 * (n - 2)):
            S[r + k, [3 * n + k, 3 * n + k + 2, 3 * n + k + 4]] = 1
        r += 2 * (n - 2)
        for k in range(2 * (n - 1)):
            S[r + k, [3 * n + k, 3 * n + k + 2]] = 1
        r += 2 * (n - 1)
        for k in range(KNOTS * others):
            S[r + k, e1 + k] = 1
        r += KNOTS * others
        S[r:r + others * (KNOTS - 1), e1:e2] = 1
        r += others * (KNOTS - 1)
        for k in range(3 * n):
            S[r + k, k] = 1
        S[r + 3 * n:, e2:] = 1
        return S.tocsr()

    shares = {}
    def seen_edges(points, reach):
        out = np.full((M, ROUND), np.nan)
        for m in np.flatnonzero(free):
            name, size = shots[which[m]].name, 2 * HALF * px[m]
            if m not in shares:
                h, (u, v) = int(0.65 * size + 20), points[m].mean(0).astype(int)
                H, W = films[name][frame[m]].shape[:2]
                x0, y0, x1, y1 = np.clip([u - h, v - h, u + h, v + h], 0, [W, H, W, H])
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                shares[m] = classify(models[name], films[name][frame[m]], x0, y0, x1, y1), np.array([x0, y0])
            out[m] = look(*shares[m], points[m], N, size, max(2.5, reach * min(1, size / 60)))
        return out

    x = np.r_[B.ravel(), E0.ravel(), np.zeros(KNOTS * others + 2 * len(loose))]
    scale = np.r_[np.full(3 * n, .02), np.full(2 * n, .1), np.full(KNOTS * others, .2), np.full(2 * len(loose), 2.)]
    for it in range(rounds):
        _, points, j = drawn(x, N)
        gap = seen_edges(points, np.interp(it, [0, 0.8 * rounds], [14, 6]))
        there = np.isfinite(gap)
        share = np.sqrt(np.maximum(there.sum(1) / 8, 1) * np.maximum(rate / 2, 1))              # nearby edges and slowed pictures repeat each other
        weight = np.where(there, 1 / (EDGE_PX * share[:, None]), 0)
        seen = np.where(there, np.einsum("mki,ki->mk", points, N) + gap, 0)
        S = pattern(j, len(residuals(x, seen, weight)))
        r = least_squares(residuals, x, jac_sparsity=S, args=(seen, weight), loss="soft_l1", f_scale=1.5, max_nfev=8, x_scale=scale)
        x = r.x
    c, e, late, aim = parts(x)
    far, points, _ = drawn(x, N)
    miss = np.where(there, far - seen, np.nan)
    say(f"  cost {r.cost:.0f}; drawn edge misses the seen one by " + ", ".join(f"{s.name} {np.nanmedian(np.abs(miss[which == i])):.2f}" for i, s in enumerate(shots)) + " px")
    # How sure: the fit's own curvature, with room for every camera being off as a whole.
    J = np.asarray(r.jac.todense())
    shift = np.zeros((len(J), 2 * len(shots)))
    for m in range(M):
        shift[m * ROUND:(m + 1) * ROUND, 2 * which[m]:2 * which[m] + 2] = -N * weight[m][:, None] * CAMERA_OFF * px[m]
    back = N2[(RP @ N2.T - drawn(x, N2, RI)[0]).argmax(1)] if len(RI) else np.zeros((0, 2))
    for a, m in enumerate(RI):
        shift[M * ROUND + a, 2 * which[m]:2 * which[m] + 2] = 0.85 * back[a] * CAMERA_OFF * px[m] / EDGE_PX
    A = np.c_[J, shift]
    H = A.T @ A
    H[np.arange(J.shape[1], len(H)), np.arange(J.shape[1], len(H))] += 1
    V = np.linalg.pinv(H)
    spot = np.array([np.r_[3 * k:3 * k + 3, 3 * n + 2 * k:3 * n + 2 * k + 2] for k in range(n)])
    return dict(t=t, ball=c, tilt=e, spread=np.array([V[np.ix_(k, k)] for k in spot]), cost=r.cost, knots=knots, late=late,
                shot=which, frame=frame, aim=np.array([aim[np.flatnonzero(loose == m)[0]] if m in loose else [0, 0] for m in range(M)]),
                edge=points, miss=miss, rim_shot=which[RI][on == 1], rim_miss=off_rim(x)[on == 1], scale=px)


def main(path):
    folder = Path(path).parent
    shots, clocks, marks = sync.load(path), sync.load_clocks(folder / "sync.json"), video.read_json(folder / "ball_marks.json")
    films, d = {s.name: video.read_all(s.video) for s in shots}, video.read_arrays(folder / "bodies.npz")
    if (folder / "outline.npz").exists():
        old = video.read_arrays(folder / "outline.npz")
        tries = [((old["t"], old["ball"]), old["tilt"])]
    else:
        tries = [((d["t"], d["ball"]), (a, -0.5)) for a in (-0.8, 0.0, 0.8)]                     # a ball looks nearly the same end for end
    best = min((fit(shots, films, clocks, marks, *start) for start in tries), key=lambda r: r["cost"])
    for i, s in enumerate(shots[1:]):
        f = clocks[s.name].frame(best["knots"])
        clocks[s.name] = sync.Clock(f, best["knots"] + best["late"][i])
    sync.save_clocks(folder / "sync.json", clocks)
    np.savez(folder / "outline.npz", **best)


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

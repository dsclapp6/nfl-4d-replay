"""Rebuild the players and the ball in 3D over time.

    python -m replay4d.body footage/my-play/play.json

A joint's pixel only says "somewhere on this sight line". The 3D position comes from asking for everything
at once: at every half live frame, each joint should
  - lie on the sight lines of every camera that sees it (surer joints count more, outliers less),
  - keep its distance to its neighbors, because bones don't stretch (lengths are solved too, left = right),
  - move without impossible jerks, and not sink into the ground.
Steps: pick the ball carrier (the wrist nearest the ball) and link everyone else between cameras by where
their feet are; solve; look again in every frame right where the solution says the body is, which recovers
the frames where the search for people failed; solve again.
Replays change speed while they run, so each replay's clock is fitted to the body rebuilt from the other cameras.

Needs <shot>.track.npz, .ball.npz, .people.npz and sync.json. Saves <play folder>/bodies.npz: t, ball (n,3),
ball_seen (n), and per person i: p<i> (n,26,3), seen<i> (n,26) = how many cameras saw the joint; carrier is 0.
"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solveh_banded
from replay4d import people, sync, video
from replay4d.people import J, JOINTS

STEP = 0.5             # live frames between solved moments
LEAD, TAIL = 45, 25    # live frames rebuilt before the first and after the last ball sighting
N = len(JOINTS)
EDGE = 6               # px: joints this close to the picture's edge are ignored
HEIGHT = 1.85          # m: starting guess for body size, only a loose pull
# bone -> length as a fraction of height. Besides the limbs, a few ties keep shoulders, hips and head in shape.
LENGTHS = {"head_top neck": .18, "neck pelvis": .29, "neck shoulder": .11, "shoulder elbow": .17, "elbow wrist": .15,
           "pelvis hip": .055, "hip knee": .24, "knee ankle": .235, "ankle toe": .13, "ankle heel": .06,
           "ankle small_toe": .11, "toe small_toe": .04, "shoulder hip": .29, "head_top nose": .11, "head_top ear": .09,
           "head_top eye": .085, "neck ear": .13, "neck nose": .13}
PAIRS = {"shoulder_l shoulder_r": .21, "hip_l hip_r": .11, "ear_l ear_r": .085, "eye_l eye_r": .04}
TRUNK = {J[n] for n in ("neck", "pelvis", "hip_l", "hip_r", "shoulder_l", "shoulder_r", "head_top")}
MIRROR = [J[n[:-2] + {"_l": "_r", "_r": "_l"}[n[-2:]]] if n[-2:] in ("_l", "_r") else J[n] for n in JOINTS]


def bones():
    """[(joint a, joint b, which length)], starting lengths in m. Left and right share one length."""
    out, start = [], []
    for k, (name, frac) in enumerate((LENGTHS | PAIRS).items()):
        a, b = name.split()
        start.append(frac * HEIGHT)
        if name in PAIRS:
            out.append((J[a], J[b], k))
        else:
            for side in ("_l", "_r"):
                pair = tuple(J[n] if n in J else J[n + side] for n in (a, b))
                if (*pair, k) not in out:
                    out.append((*pair, k))
    return out, np.array(start)


# ---- observations -------------------------------------------------------------------------------

class Views:
    """What every camera saw of one thing with n points: per shot, frames (m,), uv (m,n,2), weight (m,n)."""

    def __init__(self, shots, seen):
        self.shots, self.seen = shots, seen          # seen: {shot name: (frames, uv, weight)}

    def rows(self, timing, t):
        """Linear equations A X = b in meters: (time index, share of the next index, point, row (2,3), b (2,), weight)."""
        for s in self.shots:
            if s.name not in self.seen or not len(self.seen[s.name][0]):
                continue
            f, uv, w = self.seen[s.name]
            at, rate = (timing[s.name].live(f) - t[0]) / STEP, timing[s.name].rate(f)
            P, ok = s.camera(f)
            ok &= (at >= 0) & (at <= len(t) - 1.001)
            for i in np.flatnonzero(ok):
                foc = sync.focal(P[i], s.size)
                A = (uv[i][:, :, None] * P[i][2] - P[i][None, :2]) / foc              # (n, 2, 4)
                k = int(at[i])
                yield s, f[i], k, at[i] - k, A[:, :, :3], -A[:, :, 3], w[i] / np.sqrt(max(rate[i], 1))   # slow motion repeats itself


def robust(r, scale):
    """Weight of a residual: 1 when small, fading once it is well beyond `scale`."""
    return 1 / (1 + (r / scale) ** 2)


def solve_near(H, g):
    """Solve H x = g, where each moment is only tied to the next two, so all of symmetric H sits near its diagonal."""
    H = H.tocoo()
    up, u = H.col >= H.row, int((H.col - H.row).max())
    band = np.zeros((u + 1, H.shape[0]))
    np.add.at(band, (u + H.row[up] - H.col[up], H.col[up]), H.data[up])
    return solveh_banded(band, g, check_finite=False)


def solve(views, timing, t, n, skeleton, rounds=12, sigma=0.035, X=None, extra=None):
    """Positions (len(t), n, 3) of n points. skeleton: use bones and different limits for trunk and limbs.
    extra: (sparse E, e) adds the weighted equations E X = e."""
    T, dim = len(t), len(t) * n * 3
    obs = list(views.rows(timing, t))
    # acceleration limits in m / live frame^2 (a hand can reach about 100 m/s^2, a hip about 30)
    acc = np.array([0.04 if skeleton and j in TRUNK else 0.10 for j in range(n)]) * STEP ** 2
    links, length = bones() if skeleton else ([], np.zeros(0))
    prior = length.copy()
    D = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(T - 2, T))
    smooth = sp.kron(D, sp.kron(sp.diags(1 / acc), sp.identity(3)))
    ks, shares = np.array([o[2] for o in obs]), np.array([o[3] for o in obs])
    A, b, w = (np.array([o[q] for o in obs]) for q in (4, 5, 6))                          # (m,n,2,3) (m,n,2) (m,n)
    m, ii, jj = len(obs), *np.meshgrid(np.arange(len(obs)), np.arange(n), indexing="ij")
    row = (2 * (ii * n + jj))[..., None, None] + np.arange(2)[:, None]
    col = lambda k: 3 * (k[:, None] * n + jj)[..., None, None] + np.arange(3)
    r0, c0, c1 = (np.broadcast_to(v, (m, n, 2, 3)).ravel() for v in (row, col(ks), col(ks + 1)))
    S = sp.csr_matrix((np.r_[(A * (1 - shares)[:, None, None, None]).ravel(), (A * shares[:, None, None, None]).ravel()],
                       (np.r_[r0, r0], np.r_[c0, c1])), (2 * m * n, dim))
    fresh = X is None
    for it in range(rounds):
        loose = fresh and it < 3                                  # first find the place, then the shape
        weight = w / sigma
        if X is not None:
            miss = np.linalg.norm((S @ X.ravel() - b.ravel()).reshape(m, n, 2), axis=2)
            weight = weight * np.sqrt(robust(miss, 0.5 if loose else 3 * sigma))
        W = np.repeat(weight.ravel(), 2)
        M = sp.diags(W) @ S
        H, g = M.T @ M + smooth.T @ smooth, M.T @ (W * b.ravel())
        if extra:
            H, g = H + extra[0].T @ extra[0], g + extra[0].T @ extra[1]
        if X is not None:
            rr, cc, vv, rhs, q = [], [], [], [], 0
            def add(idx, rows, target):                                                   # idx, rows (k, c), target (k,)
                nonlocal q
                k, c = idx.shape
                rr.append(np.repeat(np.arange(q, q + k), c)); cc.append(idx.ravel()); vv.append(rows.ravel()); rhs.append(target)
                q += k
            time = np.arange(T)[:, None]
            for a, e, which in links:
                d = X[:, a] - X[:, e]
                u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
                idx = np.c_[3 * (time * n + a) + np.arange(3), 3 * (time * n + e) + np.arange(3)]
                tight = 0.06 if loose else 0.015
                add(idx, np.c_[u, -u] / tight, np.full(T, length[which] / tight))
            low = np.argwhere(X[:, :, 2] < 0.02)                                          # ground: stay at or above 2 cm
            add(3 * (low[:, :1] * n + low[:, 1:]) + 2, np.full((len(low), 1), 1 / 0.01), np.full(len(low), 0.02 / 0.01))
            L = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), (q, dim))
            H, g = H + L.T @ L, g + L.T @ np.concatenate(rhs)
        X = solve_near(H + sp.identity(dim) * 1e-6, g).reshape(T, n, 3)
        if len(length) and it:                                    # lengths: what the sight lines suggest, pulled to a body
            sure = np.zeros((T, n))
            np.add.at(sure, (ks, jj.T), (w * (miss < 0.1)).T if it > 1 else w.T)
            got, trust = np.zeros(len(length)), np.zeros(len(length))
            for a, e, which in links:
                c = np.minimum(sure[:, a], sure[:, e])
                got[which] += c @ np.linalg.norm(X[:, a] - X[:, e], axis=1)
                trust[which] += c.sum()
            pull = 0.1 * max(trust.max(), 1)
            length = np.clip((got + pull * prior) / (trust + pull), 0.8 * prior, 1.25 * prior)
    return X


def held(contacts, player, timing, t):
    """Equations for solve()'s `extra` from what the pictures show a player touching. contacts, from play.json: [{"player": 0,
    "joint": "toe_r", "shot": name, "frames": [first, last], "at": [x, y, z], null where unknown, "off": m, "still": true}].
    Cameras that look from nearly the same direction cannot tell how far away a player is; a shoe on the grass can."""
    rows, target = [], []
    def add(entries, value, off):
        rows.append([(c, v / off) for c, v in entries])
        target.append(value / off)
    for c in contacts:
        if c.get("player", 0) != player:
            continue
        a, b = (timing[c["shot"]].live(np.array(c["frames"], float)) - t[0]) / STEP
        ks = [k for k in range(int(np.ceil(a - 0.5)), int(np.floor(b + 0.5)) + 1) if 0 <= k < len(t)]
        for k in ks:
            i = 3 * (k * N + J[c["joint"]])
            for q, v in enumerate(c.get("at", (None,) * 3)):
                if v is not None:
                    add([(i + q, 1)], v, c.get("off", 0.02))
            if c.get("still") and k + 1 in ks:
                for q in range(3):
                    add([(i + q, -1), (i + 3 * N + q, 1)], 0, 0.004)
    if not rows:
        return None
    at = [(r, c, v) for r, row in enumerate(rows) for c, v in row]
    r, c, v = map(np.array, zip(*at))
    return sp.csr_matrix((v, (r, c)), (len(rows), len(t) * N * 3)), np.array(target)


def misses(views, timing, t, X):
    """[(shot, frame, (n,) miss in m, (n,) weight)]."""
    return [(s, f, np.linalg.norm(np.einsum("nij,nj->ni", A, (1 - q) * X[k] + q * X[k + 1]) - b, axis=1), w)
            for s, f, k, q, A, b, w in views.rows(timing, t)]


def unswap(views, timing, t, X):
    """Networks mix up left and right on small or turned bodies: flip a whole frame where that fits better."""
    flips = 0
    for s in views.shots:
        if s.name not in views.seen:
            continue
        f, uv, w = views.seen[s.name]
        one = lambda uv, w: {g: (r, q) for _, g, r, q in misses(Views([s], {s.name: (f, uv, w)}), timing, t, X)}
        now, other = one(uv, w), one(uv[:, MIRROR], w[:, MIRROR])
        cost = lambda e: (np.minimum(e[0], 0.4) * e[1]).sum()
        for i, g in enumerate(f):
            if g in now and cost(other[g]) < 0.7 * cost(now[g]):
                uv[i], w[i] = uv[i][MIRROR], w[i][MIRROR]
                flips += 1
    return flips


def align(s, pairs, clock, t, reach=8.0):
    """The clock of shot s that makes solved points fit its pictures best. pairs: [(Views, X, weight)]; X should
    come from the other cameras only, or the shot just confirms itself. Also returns the miss in m."""
    grid = np.arange(t[0], t[-1] - STEP, 0.1)
    frames, tables = [], []
    for v, X, weight in pairs:
        if s.name not in v.seen:
            continue
        f, uv, w = v.seen[s.name]
        P, ok = s.camera(f)
        k = ((grid - t[0]) / STEP).astype(int)
        q = ((grid - t[0]) / STEP - k)[:, None, None]
        Y = (1 - q) * X[k] + q * X[k + 1]                                        # (grid, n, 3)
        for i in np.flatnonzero(ok & (np.abs(clock.live(f) - np.clip(clock.live(f), grid[0], grid[-1])) == 0)):
            A = (uv[i][:, :, None] * P[i][2] - P[i][None, :2]) / sync.focal(P[i], s.size)
            miss = np.linalg.norm(np.einsum("nij,gnj->gni", A[:, :, :3], Y) + A[:, :, 3], axis=2)
            frames.append(f[i])
            tables.append(weight * np.minimum(miss, 0.4) ** 2 @ w[i])
            tables[-1] = np.r_[tables[-1], weight * w[i].sum()]
    frames, tables = np.array(frames), np.array(tables)
    total, tables = tables[:, -1].sum(), tables[:, :-1]
    lo, hi = frames.min(), frames.max()
    knots = np.linspace(lo, hi, max(2, round((clock.live(hi) - clock.live(lo)) / 4) + 1))
    start = clock.live(knots)

    def cost(v):
        if np.diff(v).min() < 0.05 or np.abs(v - start).max() > reach:
            return np.inf
        g = np.clip((np.interp(frames, knots, v) - grid[0]) / 0.1, 0, len(grid) - 1.001)
        k, row = g.astype(int), np.arange(len(frames))
        fit = ((1 - g + k) * tables[row, k] + (g - k) * tables[row, k + 1]).sum() / total
        bend = np.diff(v, 2) / np.diff(v).mean()
        return fit + 0.002 * (bend @ bend)                                       # change speed only for a reason

    moves = [*np.eye(len(knots)), np.ones(len(knots)), np.linspace(-1, 1, len(knots))]
    moves += [(np.arange(len(knots)) >= i).astype(float) for i in range(1, len(knots))]
    best, v = cost(start), start
    for step in (1.0, 0.4, 0.15, 0.05):
        moved = True
        while moved:
            moved = False
            for d, sign in itertools.product(moves, (-1, 1)):
                if (e := cost(v + sign * step * d)) < best - 1e-9:
                    best, v, moved = e, v + sign * step * d, True
    return sync.Clock(knots, v), np.sqrt(best)


def settle_clocks(shots, ball, body, timing, t, rounds=2):
    """Fit every replay's clock against the body and ball rebuilt from the other cameras, the least slowed first."""
    if len(shots) < 3:
        return timing                                # one other camera leaves depth open, and a clock would bend to fit that
    timing = dict(timing)
    slow = sorted((s for s in shots[1:] if s.name in body.seen), key=lambda s: timing[s.name].rate(s.frames.mean()))
    def fit(s, others):
        X = solve(Views(others, body.seen), timing, t, N, True, rounds=8)
        B = solve(Views(others, ball.seen), timing, t, 1, False, rounds=6)
        near = [(o.name, timing[o.name].live(o.frames[[0, -1]])) for o in others]
        lo, hi = min(q[0] for _, q in near), max(q[1] for _, q in near)
        f, uv, w = ball.seen[s.name]
        use = (timing[s.name].live(f) > lo) & (timing[s.name].live(f) < hi)       # the ball only where others see it
        only = Views([s], {s.name: (f[use], uv[use], w[use])})
        timing[s.name], miss = align(s, [(body, X, 1.0), (only, B, 5.0)], timing[s.name], t)
        return miss
    known = [shots[0], *slow[:1]]
    for s in slow[1:]:
        fit(s, known)
        known.append(s)
    for k in range(rounds):
        for s in slow:
            miss = fit(s, [o for o in known if o is not s])
            if k == rounds - 1:
                r = timing[s.name].rate(timing[s.name].frames[:-1] + 1)
                print(f"  {s.name}: {r.min():.1f}x to {r.max():.1f}x slow motion, misses the other cameras' body by {100 * miss:.1f} cm RMS", flush=True)
    return timing


# ---- who is who ---------------------------------------------------------------------------------

def load_people(shots):
    return {s.name: video.read_arrays(Path(s.video).with_suffix(".people.npz")) for s in shots}


def on_ground(P, uv, z=0.1):
    """Where the sight line through each pixel meets height z. uv (n,2), P (n,3,4)."""
    H = np.stack([P[:, :, 0], P[:, :, 1], P[:, :, 2] * z + P[:, :, 3]], 2)
    q = np.linalg.solve(H, np.c_[uv, np.ones(len(uv))][..., None])[..., 0]
    return q[:, :2] / q[:, 2:]


def carrier_rows(s, d):
    """Rows of the person holding the ball: the track whose wrist is nearest it, plus, where the ball is not
    followed, the same track id as in the nearest frame where it is."""
    rows, last = {}, None
    wrist = lambda i: np.linalg.norm(d["kp"][i][[J["wrist_l"], J["wrist_r"]]] - ball, axis=1).min()
    size = lambda i: np.ptp(d["kp"][i], 0).max()
    for f in np.unique(d["frame"]):
        here = np.flatnonzero(d["frame"] == f)
        if s.frames[0] <= f <= s.frames[-1]:
            ball = s.at(np.array([f]))[0][0]
            i = min(here, key=wrist)
            if wrist(i) < 0.2 * size(i):
                rows[f], last = i, d["person"][i]
    for order in (sorted(np.unique(d["frame"])), sorted(np.unique(d["frame"]), reverse=True)):
        last = None
        for f in order:
            if f in rows:
                last = d["person"][rows[f]]
            elif last is not None:
                i = np.flatnonzero((d["frame"] == f) & (d["person"] == last))
                if len(i):
                    rows[f] = i[0]
    return rows


def others(shots, timing, data, taken, t, named=()):
    """Link the remaining tracks between cameras by where their feet are. Returns [{shot: row indices}],
    only people that two cameras agree on. named: [{shot: person id}] linked by hand, which come first."""
    named = [{s.name: np.flatnonzero(np.isin(data[s.name]["person"], who[s.name])) for s in shots if s.name in who} for who in named]
    taken = {s.name: {**taken[s.name], **{("named", i): i for g in named for i in g.get(s.name, ())}} for s in shots}
    feet = [J[n] for n in ("ankle_l", "ankle_r", "heel_l", "heel_r")]
    tracks = []
    for s in shots:
        d = data[s.name]
        for pid in np.unique(d["person"]):
            i = np.flatnonzero((d["person"] == pid) & ~np.isin(np.arange(len(d["person"])), list(taken[s.name].values())))
            P, ok = s.camera(d["frame"][i])
            ok &= d["score"][i][:, feet].min(1) > 0.3
            tau = timing[s.name].live(d["frame"][i])
            ok &= (tau >= t[0]) & (tau <= t[-1])
            if ok.sum() >= 6:
                tracks.append((s.name, i, tau[ok], on_ground(P[ok], d["kp"][i[ok]][:, feet].mean(1))))
    links = []
    for a, b in itertools.combinations(tracks, 2):
        lo, hi = max(a[2][0], b[2][0]), min(a[2][-1], b[2][-1])
        if a[0] != b[0] and hi - lo > 4:
            u = np.linspace(lo, hi, 20)
            at = lambda q: np.stack([np.interp(u, q[2], q[3][:, k]) for k in (0, 1)], 1)
            if (gap := np.median(np.linalg.norm(at(a) - at(b), axis=1))) < 0.7:
                links.append((gap, a, b))
    groups = []
    for _, a, b in sorted(links, key=lambda e: e[0]):
        hits = [g for g in groups if any(e is a or e is b for e in g)]
        merged = [a, b] + [e for g in hits for e in g if e is not a and e is not b]
        groups = [g for g in groups if not any(g is h for h in hits)] + [merged]
    return named + [{name: np.concatenate([e[1] for e in g if e[0] == name]) for name in {e[0] for e in g}} for g in groups]


def weights(kp, score, size):
    """Trust in each joint. At the picture's edge the rest of the limb is cut off and the network only guesses."""
    inside = ((kp > EDGE) & (kp < np.asarray(size) - EDGE)).all(-1)
    return np.where(inside & (score > people.GOOD), score.clip(0, 1), 0)


def as_views(shots, data, rows):
    seen = {}
    for s in shots:
        if s.name in rows and len(rows[s.name]):
            d, i = data[s.name], np.asarray(rows[s.name])
            i = i[np.argsort(d["frame"][i])]
            seen[s.name] = (d["frame"][i].astype(float), d["kp"][i].copy(), weights(d["kp"][i], d["score"][i], s.size))
    return Views(shots, seen)


def look_again(finder, films, shots, timing, t, X):
    """Run the joint network in every frame exactly where the 3D solution says this person is."""
    seen = {}
    for s in shots:
        f = np.arange(len(films[s.name]))
        at = (timing[s.name].live(f) - t[0]) / STEP
        f, at = f[(at >= 0) & (at < len(t) - 1)], at[(at >= 0) & (at < len(t) - 1)]
        P, ok = s.camera(f)
        out = []
        for i in np.flatnonzero(ok):
            k = int(at[i])
            Y = (1 - at[i] + k) * X[k] + (at[i] - k) * X[k + 1]
            uvw = np.c_[Y, np.ones(N)] @ P[i].T
            kp = uvw[:, :2] / uvw[:, 2:]
            inside = ((kp > 0) & (kp < s.size)).all(1) & (uvw[:, 2] > 0)
            if inside.mean() < 0.5 or np.ptp(kp, 0).max() < 25:
                continue
            a = people.body_angle(kp)
            q, score = finder.pose(films[s.name][f[i]], *people.body_box(kp, np.ones(N), a), a)
            if np.median(np.linalg.norm(q - kp, axis=1)) < 0.25 * np.ptp(kp, 0).max():     # else it found someone else
                out.append((f[i], q, weights(q, score, s.size)))
        if out:
            seen[s.name] = tuple(np.array(v, float) for v in zip(*out))
    return Views(shots, seen)


# ---- the whole play -----------------------------------------------------------------------------

def sightings(views, timing, t, X):
    """The live moment of every picture, and which points it saw within 10 cm of the solution: (m,), (m, n)."""
    found = [(float(timing[s.name].live(f)), (miss < 0.10) & (w > 0)) for s, f, miss, w in misses(views, timing, t, X)]
    return np.array([at for at, _ in found]), np.array([saw for _, saw in found], bool).reshape(-1, X.shape[1])


def count_seen(views, timing, t, X):
    """How many cameras saw each point at each moment, give or take one solved moment."""
    out = np.zeros(X.shape[:2], int)
    for s in views.shots:
        hit = np.zeros(X.shape[:2], bool)
        for at, saw in zip(*sightings(Views([s], views.seen), timing, t, X)):
            k = int(round((at - t[0]) / STEP))
            hit[max(0, k - 1):k + 2] |= saw
        out += hit
    return out


def in_view(s, views, timing, t, X, live):
    """Which points this one camera really saw at the given live moments: (len(live), n)."""
    k = np.clip(np.round((np.asarray(live) - t[0]) / STEP).astype(int), 0, len(t) - 1)
    return count_seen(Views([s], views.seen), timing, t, X)[k] > 0


def summary(name, shots, views, timing, t, X):
    parts = []
    for s in shots:
        e = [(miss[w > 0]) for _, _, miss, w in misses(Views([s], views.seen), timing, t, X)]
        if e:
            parts.append(f"{s.name} {100 * np.median(np.concatenate(e)):.1f}")
    print(f"  {name}: typical sight-line miss in cm: " + ", ".join(parts), flush=True)


def build(path, finder=None):
    """play.json may add "players": [{shot: person id}], people linked between cameras by hand (a list of ids where the search lost and found somebody), and "clocks": "fixed" when
    outline.py has already timed the shots on the ball, and "contacts", see held().
    Where the ball is not followed in every shot: "carrier": {shot: person id} and "span": [first, last live frame]."""
    shots, play = sync.load(path), video.read_play(path)
    settle = settle_clocks if play.get("clocks") != "fixed" else lambda shots, ball, body, timing, t, rounds=2: timing
    folder = Path(path).parent
    timing = sync.load_clocks(folder / "sync.json")
    live = [play["span"]] if "span" in play else [timing[s.name].live(s.frames[[0, -1]]) for s in shots]
    t = np.arange(np.floor(min(a for a, _ in live)) - LEAD, np.ceil(max(b for _, b in live)) + TAIL, STEP)
    data = load_people(shots)
    who = play.get("carrier")
    taken = {s.name: carrier_rows(s, data[s.name]) if who is None else dict(enumerate(np.flatnonzero(np.isin(data[s.name]["person"], who[s.name])))) for s in shots}
    ball = Views(shots, {s.name: (s.frames, s.uv[:, None], np.ones((len(s.frames), 1))) for s in shots})
    first = as_views(shots, data, {k: list(v.values()) for k, v in taken.items()})
    touches = play.get("contacts", [])
    unswap(first, timing, t, solve(first, timing, t, N, True, extra=held(touches, 0, timing, t)))
    timing = settle(shots, ball, first, timing, t)
    groups = [{k: list(v.values()) for k, v in taken.items()}] + others(shots, timing, data, taken, t, play.get("players", ()))
    finder = finder or people.Finder()
    films = {s.name: video.read_all(s.video) for s in shots}
    views, Xs = [], []
    for g in groups:
        v = as_views(shots, data, g)
        hold = held(touches, len(Xs), timing, t)
        X = solve(v, timing, t, N, True, extra=hold)
        unswap(v, timing, t, X)
        X = solve(v, timing, t, N, True, X=X, extra=hold)
        v = look_again(finder, films, shots, timing, t, X)
        if not v.seen:
            continue
        unswap(v, timing, t, X)
        views.append(v)
        Xs.append(solve(v, timing, t, N, True, X=X, extra=hold))
    timing = settle(shots, ball, views[0], timing, t, rounds=1)
    Xb = solve(ball, timing, t, 1, False)
    Xs = [solve(v, timing, t, N, True, X=X, rounds=6, extra=held(touches, i, timing, t)) for i, (v, X) in enumerate(zip(views, Xs))]
    summary("ball", shots, ball, timing, t, Xb)
    for i, (v, X) in enumerate(zip(views, Xs)):
        summary("ball carrier" if i == 0 else f"player {i}", shots, v, timing, t, X)
    return dict(shots=shots, timing=timing, t=t, ball=ball, Xb=Xb, views=views, Xs=Xs)


def ball_acceleration(t, B, fps):
    """(down, sideways) in m/s^2 of the steady curve closest to the ball's path."""
    s = (t - t.mean()) / fps
    bend = 2 * np.polyfit(s, B, 2)[0]
    return -bend[2], np.linalg.norm(bend[:2])


def print_acceleration(r):
    """A path can fit every camera and still be impossible: badly timed replays bend it."""
    seen = count_seen(r["ball"], r["timing"], r["t"], r["Xb"])[:, 0] > 1
    if seen.sum() < 8:
        return
    down, side = ball_acceleration(r["t"][seen], r["Xb"][seen, 0], video.fps(r["shots"][0].video))
    print(f"the ball's path curves at {down:.0f} m/s^2 down and {side:.0f} sideways (gravity alone is 9.8 and 0; arms can add to both)"
          + ("\nWARNING: that is more than arms do; the timing is probably off" if max(abs(down), side) > 40 else ""))


def main(path):
    r = build(path)
    folder = Path(path).parent
    sync.save_clocks(folder / "sync.json", r["timing"])
    print_acceleration(r)
    out = dict(t=r["t"], ball=r["Xb"][:, 0], ball_seen=count_seen(r["ball"], r["timing"], r["t"], r["Xb"])[:, 0])
    for i, (v, X) in enumerate(zip(r["views"], r["Xs"])):
        out[f"p{i}"], out[f"seen{i}"] = X, count_seen(v, r["timing"], r["t"], X)
        for name, (f, uv, w) in v.seen.items():
            out[f"obs{i}_{name}_f"], out[f"obs{i}_{name}_uv"], out[f"obs{i}_{name}_w"] = f, uv, w
    np.savez(folder / "bodies.npz", **out)


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

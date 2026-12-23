"""Where is the ball while nobody can see it?

Cameras lose the ball in a pile, but they still say a lot about it. This module turns all of that into a probability of
where the ball is, in every frame:

  sightings       a camera that sees the ball puts it on one line of sight
  blocked views   a camera with a clear view of a spot, and no ball there, rules the spot out. Where bodies block it, it says
                  nothing. So the ball has to be in the space no camera can see into
  who has it      the ball sits against somebody's forearm or chest and moves with them. It can change hands or come loose
  motion          held, it goes where the arm goes; loose, it falls and is stopped by whatever it hits

It is a particle filter: thousands of guesses, each with a place and a holder, move forward in time and are weighed by the
evidence. A second pass runs backward, so a sighting after the pile opens also corrects the frames before it. The answer is
a few hundred whole paths of the ball. Where they agree the ball is known; where they spread, it is not.

    r = track(t, cameras, X, sigma, sightings)

t (T,) s. cameras: [P (T,3,4)]. X (T,p,26,3) the solved bodies, sigma (T,p,26) how far off each joint may be, in m.
sightings: [(uv (T,2) with nan where the camera did not find the ball, showing (T,) the share of the ball's outline that
shows, error in px of a ball in full view)].
"""
from dataclasses import dataclass
import numpy as np
from replay4d.people import J

HALF = 0.140, 0.085                                # m: half length and half width of a football
N, PATHS = 4000, 400                               # guesses going forward, paths drawn going back
TAU = 0.35                                         # s: how long an error in a body lasts; evidence that hangs on it counts once per TAU
GRIP, ON_CHEST = 0.035, 0.10                       # m: how much a held ball wanders against the arm, and against the chest
SLIP = 1.0                                         # s: how fast it wanders; errors in the arm itself come and go in TAU
SOFT = 0.06                                        # m: how far a ball presses into the rounded sticks the bodies are made of
DROP, PICK, SWITCH, PASS = 0.12, 1.2, 0.5, 0.10    # per s: comes loose, is picked up, other arm of the same player, somebody else
LOST = 2e-4                                        # per frame: anything else
SEEN = 0.92                                        # a camera with a clear view finds the ball this often
ROUGH = 0.02                                       # m: what none of this accounts for, so the stated region is as wide as it should be. Fitted on plays 12-23
STRAY = 0.02                                       # and this often what it finds is something else
PART = 0.06                                        # m: how far the middle of a half-hidden ball seems to move
AGAIN = 0.4                                        # a sighting in full view partly repeats the last one's error; one of a half-hidden ball repeats it for TAU
REST, KICK, CREEP = 4.0, 0.4, 0.012                 # a loose ball comes to rest in the pile, is knocked free (per s), and creeps this far a frame at rest, m
SHAKE, STOP = 18.0, 0.25                           # loose: m/s^2 of pushes and kicks, and s until a pile stops it
CLEAR, AIR, FASTEST = 0.05, 2.0, 30.0               # loose and this far from everybody (m) it only falls: m/s^2 of anything but gravity, and m/s at most
AT = np.array([0.0, 0.0, 0.075])                   # a held ball's usual place in the forearm frame, before this play says otherwise

# a body as rounded sticks: joint, joint, radius in m
STICKS = [(J[a], J[b], r) for a, b, r in (
    ("neck", "pelvis", .15), ("shoulder_l", "shoulder_r", .11), ("hip_l", "hip_r", .13), ("shoulder_l", "hip_l", .10), ("shoulder_r", "hip_r", .10),
    ("head_top", "neck", .115), *[(f"{a}_{s}", f"{b}_{s}", r) for s in "lr" for a, b, r in (
        ("shoulder", "elbow", .055), ("elbow", "wrist", .045), ("hip", "knee", .085), ("knee", "ankle", .06), ("heel", "toe", .045))])]


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def holds(X, sigma):
    """The places a ball can be held, as moving frames: for every player the left forearm, the right one and the chest.
    Returns origin (T,h,3), axes (T,h,3,3) with rows, and how far off each may be (T,h)."""
    up = unit(X[:, :, J["neck"]] - X[:, :, J["pelvis"]])
    left = unit(X[:, :, J["shoulder_l"]] - X[:, :, J["shoulder_r"]])
    front = unit(np.cross(left, up))
    left = np.cross(up, front)
    O, A, S = [], [], []
    for s in "lr":
        sh, el, wr = (X[:, :, J[f"{n}_{s}"]] for n in ("shoulder", "elbow", "wrist"))
        along = unit(wr - el)
        side = unit(np.cross(unit(el - sh), along) + 0.15 * np.cross(up + front, along))   # out of the elbow's plane
        O.append(el + along * 0.27)
        A.append(np.stack([along, side, np.cross(along, side)], -2))
        S.append(np.sqrt((0.2 * sigma[:, :, J[f"elbow_{s}"]] ** 2 + 0.8 * sigma[:, :, J[f"wrist_{s}"]] ** 2)))
    O.append(X[:, :, J["neck"]] * .55 + X[:, :, J["pelvis"]] * .45 + front * .2)
    A.append(np.stack([up, left, front], -2))
    S.append(np.sqrt((sigma[:, :, J["neck"]] ** 2 + sigma[:, :, J["pelvis"]] ** 2) / 2))
    T = len(X)
    return np.stack(O, 2).reshape(T, -1, 3), np.stack(A, 2).reshape(T, -1, 3, 3), np.stack(S, 2).reshape(T, -1)


class Blocked:
    """For one camera, how far it can see in every direction near the ball: the nearest body on each line of sight."""

    def __init__(self, P, X, sigma, middle, reach=1.6, cell=0.02):
        # a picture plane facing the camera through `middle`, in m
        self.C = -np.linalg.solve(P[:, :3], P[:, 3])
        self.ahead = unit(middle - self.C)
        self.right = unit(np.cross(self.ahead, [0, 0, 1.0]))
        self.down = np.cross(self.ahead, self.right)
        self.dist, self.cell, self.n = np.linalg.norm(middle - self.C), cell, int(2 * reach / cell)
        self.depth = np.full((self.n, self.n), np.inf)
        self.soft = np.zeros((self.n, self.n))
        for a, b, r in STICKS:
            A, B = X[:, a], X[:, b]
            m = max(2, int(np.ceil(np.linalg.norm(A - B, axis=1).max() / (0.6 * r))) + 1)
            s = np.linspace(0, 1, m)[:, None, None]
            C = ((1 - s) * A + s * B).reshape(-1, 3)
            off = np.tile((sigma[:, a] + sigma[:, b]) / 2, m)
            u, v, z = self.look(C)
            scale = self.dist / z
            for u_, v_, z_, k, e in zip(u, v, z, r * scale / cell, off):
                x0, x1, y0, y1 = int(u_ - k), int(u_ + k) + 2, int(v_ - k), int(v_ + k) + 2
                if x1 <= 0 or y1 <= 0 or x0 >= self.n or y0 >= self.n or z_ < 1:
                    continue
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.n), min(y1, self.n)
                q = 1 - ((np.arange(x0, x1)[None] - u_) ** 2 + (np.arange(y0, y1)[:, None] - v_) ** 2) / k ** 2
                d = np.where(q > 0, z_ - r * np.sqrt(np.maximum(q, 0)), np.inf)
                patch = self.depth[y0:y1, x0:x1]
                near = d < patch
                patch[near] = d[near]
                self.soft[y0:y1, x0:x1][near] = e

    def look(self, X):
        """Cell across, cell down, and distance along the view."""
        d = X - self.C
        z = d @ self.ahead
        return (d @ self.right) / z * self.dist / self.cell + self.n / 2, (d @ self.down) / z * self.dist / self.cell + self.n / 2, z

    # points on a ball as the camera sees it, in m; the ball's own direction is unknown, so a disk in between its two sizes
    DISK = np.array([(0, 0)] + [(r * np.cos(a), r * np.sin(a)) for r, k in ((.055, 5), (.09, 8)) for a in np.arange(k) * 2 * np.pi / k])

    def clear(self, X, rng):
        """Share of a ball at each X that the camera can see, 0 to 1, allowing for the bodies being a little off."""
        u, v, z = self.look(X)
        off = self.soft[np.clip(v, 0, self.n - 1).astype(int), np.clip(u, 0, self.n - 1).astype(int)]
        jig = rng.normal(size=(len(X), 3)) * np.maximum(off, .02)[:, None]
        zoom = (self.dist / z / self.cell)[:, None]
        a = (u[:, None] + (jig[:, :1] + self.DISK[:, 0]) * zoom).astype(int)
        b = (v[:, None] + (jig[:, 1:2] + self.DISK[:, 1]) * zoom).astype(int)
        inside = (a >= 0) & (b >= 0) & (a < self.n) & (b < self.n)
        d = np.where(inside, self.depth[np.clip(b, 0, self.n - 1), np.clip(a, 0, self.n - 1)], np.inf)
        return (d > z[:, None] + jig[:, 2:] - .02).mean(1)


def found(clear):
    """Chance that a camera reports the ball when it sees this share of it."""
    s = np.clip((clear - .10) / .40, 0, 1)
    return SEEN * s * s * (3 - 2 * s)


def inside(x, X, sigma):
    """Log of how possible it is to be this deep inside a body, given how far off the bodies may be; and how far the nearest one is."""
    a, b, r = (np.array(q) for q in zip(*STICKS))
    A, B = X[:, a].reshape(-1, 3), X[:, b].reshape(-1, 3)
    off = ((sigma[:, a] + sigma[:, b]) / 2).ravel()
    r = np.tile(r, len(X))
    near = np.linalg.norm((A + B) / 2 - x.mean(0), axis=1) < 1.2 + 3 * x.std(0).max()
    if not near.any():
        return np.zeros(len(x)), np.full(len(x), 9.0)
    A, B, off, r = A[near], B[near], off[near], r[near]
    d = B - A
    s = np.clip(((x @ d.T) - (A * d).sum(1)) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    gap2 = (x * x).sum(1)[:, None] - 2 * (x @ A.T + s * (x @ d.T)) + (A * A).sum(1) + 2 * s * (A * d).sum(1) + s * s * (d * d).sum(1)
    gap = np.sqrt(np.maximum(gap2, 0)) - r - HALF[1]
    deep = np.maximum(-SOFT - gap, 0)
    return -.5 * np.minimum((deep / np.sqrt(.04 ** 2 + off ** 2)) ** 2, 12).max(1), (gap - off).min(1)


def cross(uvs, Ps):
    """The point closest to several lines of sight, and its covariance per px^2."""
    A = np.concatenate([uv[:, None] * P[2] - P[:2] for uv, P in zip(uvs, Ps)])
    X = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]
    G = []
    for P in Ps:
        w = P[2, :3] @ X + P[2, 3]
        uv = (P[:2, :3] @ X + P[:2, 3]) / w
        G.append((P[:2, :3] - uv[:, None] * P[2, :3]) / w)
    G = np.concatenate(G)
    return X, np.linalg.inv(G.T @ G + 1e-9 * np.eye(3)), np.sqrt(np.mean([((P[:2] @ np.r_[X, 1]) / (P[2] @ np.r_[X, 1]) - uv) ** 2 for uv, P in zip(uvs, Ps)]))


def fixes(cameras, sightings, T, most=12.0):
    """Frames where two cameras or more agree on a place: (T,3), nan elsewhere."""
    out = np.full((T, 3), np.nan)
    for k in range(T):
        see = [c for c, (uv, _, _) in enumerate(sightings) if np.isfinite(uv[k, 0])]
        while len(see) > 1:
            x, _, miss = cross([sightings[c][0][k] for c in see], [cameras[c][k] for c in see])
            if miss < most:
                out[k] = x
                break
            if len(see) == 2:
                break
            # leave out the camera whose absence helps most
            rest = [[c for c in see if c != o] for o in see]
            see = min(rest, key=lambda r: cross([sightings[c][0][k] for c in r], [cameras[c][k] for c in r])[2])
    return out


LOOSE, LYING = -1, -2                               # nobody has it: moving, or at rest on the ground or on somebody


@dataclass
class Result:
    paths: np.ndarray                               # (PATHS, T, 3)
    holder: np.ndarray                              # (PATHS, T): player, or -1 for loose
    fixes: np.ndarray                               # (T, 3) where two cameras pin it down
    clear: np.ndarray                               # (T, cameras) share of the ball each camera should see, averaged over the paths


def track(t, cameras, X, sigma, sightings, seed=0, n=N, paths=PATHS, blocked=True, bodies=True, back=True, drop=DROP):
    """See the top of this file. blocked, bodies and back switch off one kind of evidence, to measure what it is worth.
    drop: how often a held ball comes loose, per s; a pass that was just caught does so far more often than a carried ball."""
    rng = np.random.default_rng(seed)
    T, dt, once = len(t), float(np.median(np.diff(t))), float(np.median(np.diff(t))) / TAU
    O, A, S = holds(X, sigma)
    H = O.shape[1]
    who, chest = np.arange(H) // 3, np.arange(H) % 3 == 2
    fix = fixes(cameras, sightings, T)
    # the middle of the part that shows is not the middle of the ball
    scale = [np.linalg.norm(P[:, 0, :3], axis=1) / np.abs(np.einsum("ti,ti->t", P[:, 2], np.c_[np.tile(np.nanmedian(fix, 0), (T, 1)), np.ones(T)])) for P in cameras]
    err = [np.sqrt(px ** 2 + (PART * np.clip(1.15 - show, .15, 1) * z) ** 2) for (_, show, px), z in zip(sightings, scale)]
    again = [once + (AGAIN - once) * np.clip((show - .5) / .4, 0, 1) for _, show, _ in sightings]
    start = int(np.flatnonzero(np.isfinite(fix[:, 0]))[0])

    # where a held ball sits against each arm and chest, learned from the frames in which it was seen
    rest = np.where(chest[:, None], [-.05, 0, .02], AT)
    ok = np.isfinite(fix[:, 0])
    local = np.einsum("thij,thj->thi", A[ok], fix[ok][:, None] - O[ok])
    gap = np.linalg.norm(local, axis=2)
    touch = gap < np.where(chest, .35, .22)
    for h in range(H):
        m = touch[:, h].sum()
        rest[h] = (np.median(local[touch[:, h], h], 0) * m + rest[h] * 6) / (m + 6) if m > 3 else rest[h]
    spread = np.sqrt(np.where(chest, ON_CHEST, GRIP) ** 2 + S ** 2)                      # (T,H)
    drift = np.sqrt(np.where(chest, ON_CHEST, GRIP) ** 2 * (1 - np.exp(-2 * dt / SLIP)) + S ** 2 * (1 - np.exp(-2 * dt / TAU)))
    keep = np.sqrt(1 - (drift / spread) ** 2)
    if not bodies:                                  # no idea who has it: everything is a loose ball
        spread = drift = np.full_like(spread, 9.0)

    place = lambda k, h, o: O[k, h] + np.einsum("nij,ni->nj", A[k, h], o)
    offset = lambda k, h, x: np.einsum("nij,nj->ni", A[k, h], x - O[k, h])

    def held(k, h, x):
        """Mean and spread of the place at k+1 of a ball held at x in frame k."""
        o = rest[h] + keep[k + 1, h][:, None] * (offset(k, h, x) - rest[h])
        return place(k + 1, h, o), drift[k + 1, h]

    def loose(k, x, v):
        """Speed one frame later of a loose ball, and how far that may be off, m/s. In the air it only falls; against a body it is stopped and pushed."""
        air = (inside(x, X[k], sigma[k])[1] > CLEAR if bodies else np.zeros(len(x), bool))[:, None]
        v = np.where(np.linalg.norm(v, axis=1, keepdims=True) > np.where(air, FASTEST, 9), 0, v)
        return v * np.where(air, 1, np.exp(-dt / STOP)) + np.where(x[:, 2:] > .13, [0, 0, -9.81 * dt], 0), np.where(air, AIR, SHAKE) * dt

    speed, pinned = np.zeros((T, 3)), np.flatnonzero(np.isfinite(fix[:, 0]))      # as the cameras saw it, over the nearest five frames
    for k in range(T):
        near = pinned[np.abs(pinned - k) <= 2]
        if len(near) > 1:
            speed[k] = (fix[near[-1]] - fix[near[0]]) / (near[-1] - near[0]) / dt + [0, 0, -9.81 * dt * (k - (near[0] + near[-1]) / 2)]

    def grab(k, x):
        """Log chance of each hold taking a ball at x: near an arm or a chest."""
        d = np.linalg.norm(x[:, None] - (O[k] + np.einsum("hij,hi->hj", A[k], rest)), axis=2)
        return -.5 * (d / np.maximum(1.5 * spread[k], .10)) ** 2

    def weigh(k, x, h, views):
        L = np.zeros(len(x))
        for c, (uv, _, _) in enumerate(sightings):
            P = cameras[c][k]
            share = views[c].clear(x, rng)
            see = found(share)
            if np.isfinite(uv[k, 0]):
                q = np.c_[x, np.ones(len(x))] @ P.T
                e2 = ((q[:, :2] / q[:, 2:] - uv[k]) ** 2).sum(1)
                s2 = err[c][k] ** 2
                hit = .95 * np.exp(-.5 * e2 / s2) / (2 * np.pi * s2) + .05 * np.exp(-.5 * e2 / s2 / 9) / (2 * np.pi * 9 * s2)
                L += again[c][k] * np.log(hit + STRAY / 4e5) + once * np.log(.03 + see)
            elif blocked:
                L += once * np.log(1 - see)
        if bodies:
            within, gap = inside(x, X[k], sigma[k])
            L += once * within - np.where((h == LYING) & (gap > .06) & (x[:, 2] > .16), 3, 0)     # at rest, but on nothing
        return L + np.where(x[:, 2] < HALF[1] - .02, -20, 0)

    def fresh(k, m, near=None):
        """m guesses straight from this frame's sightings, and how likely it was to draw each."""
        see = [c for c, (uv, _, _) in enumerate(sightings) if np.isfinite(uv[k, 0])]
        if np.isfinite(fix[k, 0]):
            C = cross([sightings[c][0][k] for c in see], [cameras[c][k] for c in see])[1] * max(err[c][k] for c in see) ** 2 * 2 + 1e-4 * np.eye(3)
            at = fix[k]
        elif see and near is not None:              # one camera: anywhere along its line of sight, at about the right distance
            c = see[0]
            P = cameras[c][k]
            eye = -np.linalg.solve(P[:, :3], P[:, 3])
            d = unit(np.linalg.solve(P[:, :3], np.r_[sightings[c][0][k], 1]))
            d = d * np.sign(d @ (near - eye))
            z = d @ (near - eye)
            at = eye + d * z
            C = .35 ** 2 * np.outer(d, d) + (err[c][k] * z / np.linalg.norm(P[0, :3])) ** 2 * 2 * np.eye(3) + 1e-4 * np.eye(3)
        else:
            return None, None
        x = rng.multivariate_normal(at, C, m)
        d = x - at
        return x, -.5 * np.einsum("ni,ij,nj->n", d, np.linalg.inv(C), d) - .5 * np.log(np.linalg.det(C)) - 1.5 * np.log(2 * np.pi)

    ROOM = np.log(1 / 60.0)                         # 1 / m^3: a ball that is anywhere at all near the play

    def choose(k, x):
        """A hold, or loose (-1), for each x."""
        g = np.exp(grab(k, x)) if bodies else np.zeros((len(x), H))
        p = np.c_[g / 3, np.full(len(x), .1)]
        p /= p.sum(1, keepdims=True)
        return (p.cumsum(1) > rng.random((len(x), 1))).argmax(1) % (H + 1), p

    x, _ = fresh(start, n)
    h, _ = choose(start, x)
    h = np.where(h == H, LOOSE, h)
    v = speed[start] + rng.normal(size=(n, 3))
    views = [None] * T
    middle = fix[start]
    log = []                                        # (x, v, h, weight) per frame
    w = np.full(n, 1 / n)
    fade = 1 - np.exp(-dt * np.array([drop, PICK, SWITCH, PASS, REST, KICK]))
    for k in range(start, T):
        if k > start:
            pick = np.searchsorted(np.cumsum(w), (np.arange(n) + rng.random()) / n).clip(0, n - 1)
            x, v, h = x[pick], v[pick], h[pick]
            before = k - 1
            u, new = rng.random(n), h.copy()
            free = h < 0
            if bodies:
                near = grab(before, x)
                take = np.exp(near).max(1)
                go = free & (u < fade[1] * take)                                           # picked up
                same = who[None] == who[np.maximum(h, 0)][:, None]
                swap = ~free & (u > 1 - fade[2])                                            # other arm, or chest
                give = ~free & (u > 1 - fade[2] - fade[3]) & ~swap
                pool = np.where(go[:, None], 0, np.where(swap[:, None], np.where(same, 0, -np.inf), np.where(same, -np.inf, 0)))
                move = np.flatnonzero(go | swap | give)
                if len(move):
                    gum = near[move] + pool[move] + rng.gumbel(size=(len(move), H))
                    new[move] = gum.argmax(1)
                new[~free & (u < fade[0])] = LOOSE
                new[~free & (u < fade[0] / 2)] = LYING
            u = rng.random(n)
            new[free & (h == LOOSE) & (new < 0) & (u < fade[4])] = LYING
            new[free & (h == LYING) & (new < 0) & (u < fade[5])] = LOOSE
            is_free = new == LOOSE
            y, vel = x.copy(), v.copy()
            a = np.flatnonzero(new >= 0)
            m, s = held(before, new[a], x[a])
            y[a] = m + rng.normal(size=(len(a), 3)) * np.maximum(s, .002)[:, None]
            vel[a] = (y[a] - x[a]) / dt
            a = np.flatnonzero(new == LYING)
            y[a], vel[a] = x[a] + rng.normal(size=(len(a), 3)) * CREEP, 0
            f = np.flatnonzero(is_free)
            m, s = loose(before, x[f], v[f])
            vel[f] = m + rng.normal(size=(len(f), 3)) * s
            y[f] = x[f] + vel[f] * dt
            y[:, 2] = np.maximum(y[:, 2], HALF[1] - .01)
            x, v, h = y, vel, new
            base = np.zeros(n)
            z, q = fresh(k, n // 10, middle)
            if z is not None:                       # some guesses come straight from the cameras, in case all others are wrong
                m = len(z)
                g, _ = choose(k, z)
                x, v, h = np.r_[x[m:], z], np.r_[v[m:], speed[k] + rng.normal(size=(m, 3))], np.r_[h[m:], np.where(g == H, rng.integers(-2, 0, m), g)]
                base = np.r_[np.zeros(n - m), np.log(LOST) + ROOM - q + np.log(n / m)]
            middle = np.median(x, 0)
        else:
            base = np.zeros(n)
        views[k] = [Blocked(P[k], X[k], sigma[k], middle) for P in cameras]
        L = base + weigh(k, x, h, views[k])
        w = np.exp(L - L.max())
        w /= w.sum()
        log.append((x, v, h, w))

    # backward: draw whole paths, each step weighed by how well it leads to the next one
    M = paths
    xs, hs = np.zeros((M, T, 3)), np.full((M, T), -1)
    x, v, h, w = log[-1]
    j = rng.choice(n, M, p=w)
    if not back:
        for k in range(start, T):
            x, v, h, w = log[k - start]
            j = rng.choice(n, M, p=w)
            xs[:, k], hs[:, k] = x[j], h[j]
    else:
        xn, vn, hn = x[j], v[j], h[j]
        xs[:, -1], hs[:, -1] = xn, hn
        for k in range(T - 2, start - 1, -1):
            x, v, h, w = log[k - start]
            top = rng.choice(n, 1200, p=w)          # weight is in the draw
            x, v, h = x[top], v[top], h[top]
            like = np.full((M, len(top)), LOST * np.exp(ROOM))
            near = grab(k, x) if bodies else None
            for g in np.unique(hn):
                row = np.flatnonzero(hn == g)
                if g == LYING:
                    d2 = ((xn[row][:, None] - x) ** 2).sum(2)
                    p = np.where(h == LYING, 1 - fade[5], np.where(h == LOOSE, fade[4], fade[0] / 2))
                    like[row] += p * np.exp(-.5 * d2 / CREEP ** 2) / ((2 * np.pi) ** 1.5 * CREEP ** 3)
                elif g == LOOSE:
                    step, s = loose(k, x, v)
                    # the push that explains the next place must also explain the next speed; the place alone is softened
                    d2 = ((xn[row][:, None] - x - step * dt) ** 2).sum(2)
                    s = np.maximum(s[:, 0] * dt, .006)
                    p = np.where(h == LOOSE, 1 - fade[4], np.where(h == LYING, fade[5], fade[0] / 2))
                    like[row] += p * np.exp(-.5 * d2 / s ** 2) / ((2 * np.pi) ** 1.5 * s ** 3)
                else:
                    m, s = held(k, np.full(len(x), g), x)
                    s = np.maximum(s, .004)
                    d2 = ((xn[row][:, None] - m) ** 2).sum(2)
                    stay = h == g
                    kin = (h >= 0) & (who[np.maximum(h, 0)] == who[g])
                    p = np.where(stay, 1.0, np.where(h < 0, fade[1], np.where(kin, fade[2], fade[3])) * np.exp(near[:, g]))
                    like[row] += p * np.exp(-.5 * d2 / s ** 2) / ((2 * np.pi) ** 1.5 * s ** 3)
            c = like.cumsum(1)
            j = (c > rng.random((M, 1)) * c[:, -1:]).argmax(1)
            xn, vn, hn = x[j], v[j], h[j]
            xs[:, k], hs[:, k] = xn, hn
    known = np.flatnonzero(np.isfinite(fix[:, 0]))
    wait = np.abs(np.arange(T)[:, None] - known).min(1) * dt
    xs += rng.normal(size=(M, 1, 3)) * ROUGH * np.minimum(wait / .1, 1)[:, None]
    xs[:, :start], hs[:, :start] = xs[:, start:start + 1], hs[:, start:start + 1]
    clear = np.array([[v.clear(xs[:, k], rng).mean() for v in views[k]] if views[k] else [0] * len(cameras) for k in range(T)])
    return Result(xs, np.where(hs < 0, -1, hs // 3), fix, clear)


# ---- reading the answer -------------------------------------------------------------------------

def density(paths, at, wide=None):
    """Smoothed probability density of the ball at the points `at` (m,3), from the paths' places in one frame (n,3)."""
    n = len(paths)
    C = np.cov(paths.T) * n ** (-2 / 7) + (.012 ** 2) * np.eye(3)
    d = at[:, None] - paths
    return np.exp(-.5 * np.einsum("mni,ij,mnj->mn", d, np.linalg.inv(C), d)).mean(1) / np.sqrt(np.linalg.det(2 * np.pi * C))


def share_needed(paths, truth):
    """The smallest region, as a share of probability, that would hold the truth: under 0.5 means the 50% region has it."""
    return float((density(paths, paths) > density(paths, truth[None])[0]).mean())


def best(paths):
    """One place for each frame: the middle of the paths. paths (n,T,3)."""
    m = paths.mean(0)
    for _ in range(20):                             # the geometric median: a few far-off paths do not pull it
        w = 1 / np.maximum(np.linalg.norm(paths - m, axis=2), .003)
        m = (paths * w[..., None]).sum(0) / w.sum(0)[:, None]
    return m

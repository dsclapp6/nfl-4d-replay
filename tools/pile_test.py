"""How well is the ball found in simulated piles? Prints the error against plain interpolation.

    python tools/pile_test.py 0 12          plays 0 to 11
    python tools/pile_test.py 0 12 --parts  also without each kind of evidence

Every play is simulated (pile.py) and seen by five pretend cameras. The tracker gets what a camera crew's computer would have:
where each camera saw the ball, when enough of it showed, and bodies that are off by a few cm where cameras saw them and far
more where they did not. No pictures are drawn here; that is what stage.py's plays are for.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import pile  # noqa: E402
from replay4d import geom, hidden  # noqa: E402

SIZE, EVERY = (1920, 1080), 2                       # track 30 times a second
WHERE = [((7, -9, 10), 150), ((.3, -5, 2.2), 170), ((-26, 24.4, 8), 150), ((-1.5, 54, 2.5), 150), ((13, 21, 5.5), 160)]   # place, px per m at the pile


def crew(middle):
    out = []
    for C, px in WHERE:
        C = np.array(C, float)
        out.append(geom.P_of(*geom.look_at(C, middle, px * np.linalg.norm(middle - C), SIZE)))
    return out


def reach(m, d, C, points, own):
    """Which of the points the camera at C can see. own: geoms that do not count."""
    v = points - C
    far = np.linalg.norm(v, axis=1)
    hit, dist = np.zeros(1, np.int32), None
    out = np.zeros(len(v), bool)
    group = None
    for i, (a, r) in enumerate(zip(v, far)):
        dist = mujoco.mj_ray(m, d, C, a / r, group, 1, -1, hit)
        out[i] = dist < 0 or dist > r - .012 or hit[0] in own
    return out


def observe(o, m, rng):
    """What the cameras and the body solver would report. Returns t, cameras, X, sigma, sightings, truth, share seen."""
    f = np.arange(0, len(o["ball"]), EVERY)
    middle = np.median(o["ball"][len(o["ball"]) // 3:], 0) * [1, 1, 0] + [0, 0, .6]
    Ps = crew(middle)
    d = mujoco.MjData(m)
    skin = m.geom("ball").id
    n, T = o["X"].shape[1], len(f)
    seen, joints = np.zeros((T, len(Ps))), np.zeros((T, n, 26))
    spots = []
    for a in np.linspace(-.9, .9, 7):                # points all over the ball
        spots += [(pile.BALL[0] * a, pile.BALL[1] * np.sqrt(1 - a * a) * np.cos(b), pile.BALL[1] * np.sqrt(1 - a * a) * np.sin(b)) for b in np.arange(8) * np.pi / 4]
    spots = np.array(spots)
    uv = [np.full((T, 2), np.nan) for _ in Ps]
    for k, q in enumerate(f):
        d.qpos[:] = o["qpos"][q]
        mujoco.mj_kinematics(m, d)
        R = d.xmat[m.body("ball").id].reshape(3, 3)
        S = o["ball"][q] + spots @ R.T
        normal = (spots / np.array([pile.BALL[0], pile.BALL[1], pile.BALL[1]]) ** 2) @ R.T
        for c, P in enumerate(Ps):
            C = -np.linalg.solve(P[:, :3], P[:, 3])
            face = ((C - S) * normal).sum(1) > 0
            see = np.zeros(len(S), bool)
            see[face] = reach(m, d, C, S[face], {skin})
            seen[k, c] = see.sum() / face.sum()
            if seen[k, c] > .3 and rng.random() < .95:   # the detector finds the middle of the part that shows
                uv[c][k] = geom.project(P, S[see].mean(0)[None])[0][0] + rng.normal(0, 2.0, 2)
            elif rng.random() < .004:                # and now and then something else
                uv[c][k] = geom.project(P, o["X"][q][rng.integers(n), 9:11].mean(0)[None])[0][0] + rng.normal(0, 30, 2)
            if k % 3 == 0:                           # a joint counts as seen when nothing but its own skin is in front of it
                V = o["X"][q].reshape(-1, 3)
                v = V - C; r = np.linalg.norm(v, axis=1)
                hit = np.zeros(1, np.int32)
                for i in range(len(V)):
                    dist = mujoco.mj_ray(m, d, C, v[i] / r[i], None, 1, -1, hit)
                    joints[k, i // 26, i % 26] += dist < 0 or dist > r[i] - .2
    joints = joints[(np.arange(T) // 3) * 3]
    sigma = np.select([joints >= 2, joints >= 1], [.03, .07], .14)
    for i in range(n):                               # doubt fades in and out
        for j in range(26):
            sigma[:, i, j] = np.convolve(np.pad(sigma[:, i, j], 4, "edge"), np.ones(9) / 9, "valid")
    dt = EVERY / o["fps"]
    a = np.exp(-dt / .4)
    noise = np.zeros((T, n, 26, 3)); noise[0] = rng.normal(size=(n, 26, 3))
    for k in range(1, T):
        noise[k] = a * noise[k - 1] + np.sqrt(1 - a * a) * rng.normal(size=(n, 26, 3))
    X = o["X"][f] + noise * sigma[..., None] / np.sqrt(3)
    return f / o["fps"], [np.repeat(P[None], T, 0) for P in Ps], X, sigma / np.sqrt(3), [(u, np.clip(q + rng.normal(0, .1, T), .1, 1), 2.5) for u, q in zip(uv, seen.T)], o["ball"][f], seen


def straight(fix):
    """Plain interpolation between the frames where two cameras pinned the ball down."""
    ok = np.flatnonzero(np.isfinite(fix[:, 0]))
    return np.stack([np.interp(np.arange(len(fix)), ok, fix[ok, q]) for q in range(3)], 1)


def ride(fix, X, runner):
    """A fairer rival: the ball keeps its place against the runner's trunk, drifting from the last fix to the next."""
    O, A, _ = hidden.holds(X, np.zeros(X.shape[:3]))
    O, A = O[:, 3 * runner + 2], A[:, 3 * runner + 2]
    local = np.einsum("tij,tj->ti", A, fix - O)
    return O + np.einsum("tij,ti->tj", A, straight(local))


def hidden_for(ok):
    """Frames since the last fix or until the next one, whichever is nearer."""
    at = np.flatnonzero(ok)
    return np.abs(np.arange(len(ok))[:, None] - at).min(1)


def play(job):
    seed, options = job
    o, m = pile.simulate(seed, quiet=True)
    t, Ps, X, sigma, sight, truth, seen = observe(o, m, np.random.default_rng(1000 + seed))
    return score(seed, o, t, X, truth, hidden.track(t, Ps, X, sigma, sight, **options))


def score(seed, o, t, X, truth, r):
    ok = np.isfinite(r.fixes[:, 0])
    first = np.flatnonzero(ok)[0]
    use = slice(first, None)
    e = lambda Y: np.linalg.norm(Y - truth, axis=1)[use]
    need = np.array([hidden.share_needed(r.paths[:, k], truth[k]) for k in range(first, len(t))])
    size = np.array([np.linalg.norm(r.paths[:, k] - np.median(r.paths[:, k], 0), axis=1) for k in range(first, len(t))])
    return dict(seed=seed, kind=str(o["kind"]), hide=~ok[use], wait=hidden_for(ok)[use] * (t[1] - t[0]), ours=e(hidden.best(r.paths)), line=e(straight(r.fixes)),
                ride=e(ride(r.fixes, X, int(o["runner"]))), need=need, wide=np.quantile(size, .9, axis=1), right=(r.holder[:, use] == o["holder"][::EVERY][use]).mean(0))


def report(name, R):
    H = np.concatenate([r["hide"] for r in R])
    get = lambda k: np.concatenate([r[k] for r in R])[H]
    q = lambda e: f"{100 * np.median(e):5.1f} {100 * e.mean():5.1f} {100 * np.quantile(e, .9):5.1f}"
    print(f"\n{name}: {H.sum()} hidden frames of {len(H)} in {len(R)} plays.   error in cm: median, mean, 90th percentile")
    for k in ("ours", "line", "ride"):
        print(f"  {k:5s} {q(get(k))}")
    print(f"  truth inside the 50% region {100 * (get('need') < .5).mean():.0f}%, the 90% region {100 * (get('need') < .9).mean():.0f}%;  90% reach {100 * np.median(get('wide')):.0f} cm;  right holder {100 * get('right').mean():.0f}%")
    wait = get("wait")
    for a, b in ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, 9)):
        m = (wait > a) & (wait <= b)
        if m.sum():
            print(f"  {a:4.2f}-{b:4.2f} s from a sighting ({m.sum():4d}): ours {q(get('ours')[m])} | line {q(get('line')[m])} | ride {q(get('ride')[m])} | in 50% {100 * (get('need')[m] < .5).mean():.0f}, 90% {100 * (get('need')[m] < .9).mean():.0f}")


def show(name, R):
    for r in R:
        h = r["hide"]
        if h.any():
            print(f"  {r['seed']:3d} {r['kind']:7s} hidden {h.sum():3d}/{len(h)}: ours {100 * np.median(r['ours'][h]):5.1f}  line {100 * np.median(r['line'][h]):5.1f}  ride {100 * np.median(r['ride'][h]):5.1f}  in 90% {100 * (r['need'][h] < .9).mean():3.0f}%  holder {100 * r['right'][h].mean():3.0f}%")
    report(name, R)


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    kinds = {"everything": {}}
    if "--parts" in sys.argv:
        kinds |= {"without blocked views": dict(blocked=False), "without bodies": dict(bodies=False), "without the backward pass": dict(back=False)}
    with ProcessPoolExecutor(6) as pool:
        for name, options in kinds.items():
            R = list(pool.map(play, [(s, options) for s in range(a, b)]))
            show(name, R)

"""How well is the ball found in a jump catch that is bobbled in the air? Prints the error against plain interpolation.

    python tools/catch_test.py 0 24

Every catch is made up: a pass falls to a receiver who jumps with one or two defenders in the way, the ball pops out of the
hands up to twice, flies free, and is held at last or falls to the grass. Two or three cameras see it, with the same errors as
in pile_test.py. This is simulation with made-up errors. It says whether the method holds together, not how exact it is on film.
shortcut: what a camera can see comes from the tracker's own stick bodies, so real helmets and pads will hide more.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import pile_test  # noqa: E402
from replay4d import geom, hidden  # noqa: E402
from replay4d.people import J, JOINTS  # noqa: E402

FUMBLE = 1.0                                       # per s: how often a ball just caught pops out again
G, DT, T = np.array([0, 0, -9.81]), 1 / 60, 100
SPOTS = [((7, -9, 10), 150), ((.3, -7, 2.2), 170), ((-22, 20, 8), 150), ((13, 18, 5.5), 160)]
SHAPE = {"nose": (.12, 0, 1.68), "eye_l": (.1, .03, 1.71), "eye_r": (.1, -.03, 1.71), "ear_l": (0, .08, 1.69), "ear_r": (0, -.08, 1.69),
         "shoulder_l": (0, .2, 1.47), "shoulder_r": (0, -.2, 1.47), "hip_l": (0, .1, .95), "hip_r": (0, -.1, .95), "knee_l": (.15, .12, .52),
         "knee_r": (.05, -.12, .5), "ankle_l": (-.1, .12, .12), "ankle_r": (-.2, -.12, .1), "head_top": (0, 0, 1.86), "neck": (0, 0, 1.52),
         "pelvis": (0, 0, .97), "toe_l": (.08, .13, .05), "toe_r": (-.02, -.13, .04), "small_toe_l": (.06, .17, .05), "small_toe_r": (-.04, -.17, .04),
         "heel_l": (-.15, .12, .06), "heel_r": (-.25, -.12, .05)}


def person(root, yaw, hands):
    """Joints (n,26,3) of somebody at root (n,3), with the wrists as near `hands` (n,2,3) as the arms allow."""
    c, s = np.cos(yaw), np.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    X = np.zeros((len(root), 26, 3))
    for name, at in SHAPE.items():
        X[:, J[name]] = root + turn @ at
    for i, side in enumerate("lr"):
        a = X[:, J[f"shoulder_{side}"]]
        v = hands[:, i] - a
        far = np.linalg.norm(v, axis=1, keepdims=True)
        d, far = v / far, np.clip(far, .15, .55)
        out = np.cross(d, turn @ [0, -1.0, 0])
        out = hidden.unit(out + 1e-6) * -np.sign(out[:, 2:] + 1e-9)
        X[:, J[f"elbow_{side}"]] = a + d * far / 2 + out * np.sqrt(np.maximum(.28 ** 2 - far ** 2 / 4, 0))
        X[:, J[f"wrist_{side}"]] = a + d * far
    return X


def scene(seed):
    """Truth at 60 per second: t, bodies (T,p,26,3), ball (T,3), holder (T,), -1 while nobody has it."""
    rng = np.random.default_rng(seed)
    t, n = np.arange(T) * DT, 2 + seed % 2
    caught, yaw = 40, rng.uniform(-.5, .5)
    run = np.array([rng.uniform(-1, 3), rng.uniform(-3, 1), 0])
    up = np.clip(t - t[24], 0, .62)
    root = run * (t - t[caught])[:, None] + np.c_[0 * t, 0 * t, 3.0 * up - 4.9 * up ** 2]
    root[:, 2] = np.maximum(root[:, 2], 0)
    chest = root + np.array([np.cos(yaw), np.sin(yaw), 0]) * .33
    high = np.interp(t, t[[0, 25, caught, 70, 99]], [1.2, 1.7, 1.95, 1.4, 1.25])
    grip = chest + np.c_[0 * t, 0 * t, high]
    ball, holder = np.zeros((T, 3)), np.zeros(T, int)
    v0 = np.array([rng.uniform(-17, -11), rng.uniform(-6, 6), rng.uniform(-6, -2)])
    s = (t[:caught] - t[caught])[:, None]
    ball[:caught], holder[:caught] = grip[caught] + v0 * s + G * s * s / 2, -1
    k = caught
    for _ in range(seed % 3):                          # touches the hands for a moment, then pops out
        stay = k + rng.integers(3, 7)
        ball[k:stay], holder[k:stay] = ball[k - 1] + grip[k:stay] - grip[k - 1], 0
        fly = rng.integers(8, 16)
        s = np.arange(fly) * DT
        end = stay + fly
        miss = rng.normal(0, .08, 3)
        a = ball[stay - 1]
        v = (grip[end] + miss - a - G * (fly * DT) ** 2 / 2) / (fly * DT)
        s = (np.arange(1, fly + 1) * DT)[:, None]
        ball[stay:end], holder[stay:end] = a + v * s + G * s * s / 2, -1
        k = end
    hold = k + 5 if seed % 4 == 3 else T                # every fourth catch is dropped for good
    a = ball[k - 1] - grip[k - 1]
    ball[k:hold], holder[k:hold] = grip[k:hold] + a * np.exp(-np.arange(hold - k) / 5)[:, None], 0
    if hold < T:
        v = (grip[hold] - grip[hold - 1]) / DT + rng.normal(0, .8, 3)
        s = (np.arange(1, T - hold + 1) * DT)[:, None]
        ball[hold:], holder[hold:] = ball[hold - 1] + v * s + G * s * s / 2, -1
        ball[hold:, 2] = np.maximum(ball[hold:, 2], .09)
        low = np.flatnonzero(ball[hold:, 2] <= .09)
        if len(low):
            ball[hold + low[0]:, :2] = ball[hold + low[0], :2]
    side = np.array([-np.sin(yaw), np.cos(yaw), 0])
    palm = grip + 0.35 * np.clip(ball - grip, -.3, .3)
    X = [person(root, yaw, np.stack([palm + side * .1 - [0, 0, .05], palm - side * .1 - [0, 0, .05]], 1))]
    for i in range(1, n):                              # defenders reach for the ball as well
        way = yaw + (np.pi * .8 if i == 1 else -np.pi / 2) + rng.uniform(-.4, .4)
        r = root * [1, 1, .8] + np.array([np.cos(way), np.sin(way), 0]) * rng.uniform(.55, .75)
        look = way + np.pi
        reach = r + np.array([np.cos(look), np.sin(look), 0]) * .45 + np.c_[0 * t, 0 * t, high - .1]
        w = np.array([-np.sin(look), np.cos(look), 0]) * .2
        X.append(person(r, look, np.stack([reach + w, reach - w], 1)))
    return t, np.stack(X, 1), ball, holder


def observe(seed):
    t, X, ball, holder = scene(seed)
    f, rng = np.arange(0, T, 2), np.random.default_rng(500 + seed)
    t, X, ball, holder = t[f], X[f], ball[f], holder[f]
    middle = ball[len(f) // 2] * [1, 1, 0] + [0, 0, 1.4]
    use = rng.permutation(4)[:2 + seed % 2]
    Ps = [geom.P_of(*geom.look_at(np.array(C, float), middle, px * np.linalg.norm(middle - C), (1920, 1080))) for C, px in (SPOTS[c] for c in use)]
    n, p = len(f), X.shape[1]
    share, joints, uv = np.zeros((n, len(Ps))), np.zeros((n, p, 26)), [np.full((n, 2), np.nan) for _ in Ps]
    none = np.zeros(X.shape[1:3])
    for k in range(n):
        for c, P in enumerate(Ps):
            b = hidden.Blocked(P, X[k], none, ball[k])
            u, v, z = b.look(ball[k][None])
            q = b.DISK * b.dist / z / b.cell + np.array([u[0], v[0]])
            shows = b.depth[q[:, 1].astype(int), q[:, 0].astype(int)] > z - .02
            share[k, c] = shows.mean()
            if share[k, c] > .3 and rng.random() < .95:
                spot = ball[k] + b.DISK[shows].mean(0) @ np.stack([b.right, b.down])
                uv[c][k] = geom.project(P, spot[None])[0][0] + rng.normal(0, 2, 2)
            a, e, z = b.look(X[k].reshape(-1, 3))
            ok = (a >= 0) & (e >= 0) & (a < b.n) & (e < b.n)
            d = np.where(ok, b.depth[np.clip(e, 0, b.n - 1).astype(int), np.clip(a, 0, b.n - 1).astype(int)], np.inf)
            joints[k] += (d > z - .2).reshape(p, 26)
    sigma = np.select([joints >= 2, joints >= 1], [.03, .07], .14)
    kernel = np.ones(9) / 9
    sigma = np.apply_along_axis(lambda s: np.convolve(np.pad(s, 4, "edge"), kernel, "valid"), 0, sigma)
    a, noise = np.exp(-2 * DT / .4), rng.normal(size=X.shape)
    for k in range(1, n):
        noise[k] = a * noise[k - 1] + np.sqrt(1 - a * a) * noise[k]
    sight = [(u, np.clip(s + rng.normal(0, .1, n), .1, 1), 2.5) for u, s in zip(uv, share.T)]
    return t, [np.repeat(P[None], n, 0) for P in Ps], X + noise * sigma[..., None] / np.sqrt(3), sigma / np.sqrt(3), sight, ball, holder


def play(seed):
    t, Ps, X, sigma, sight, ball, holder = observe(seed)
    r = hidden.track(t, Ps, X, sigma, sight, drop=FUMBLE)
    ok = np.isfinite(r.fixes[:, 0])
    if ok.sum() < 2:
        return None
    use = slice(np.flatnonzero(ok)[0], None)
    e = lambda Y: np.linalg.norm(Y - ball, axis=1)[use]
    ks = range(use.start, len(t))
    return dict(seed=seed, hide=~ok[use], free=(holder < 0)[use], wait=pile_test.hidden_for(ok)[use] * (t[1] - t[0]), ours=e(hidden.best(r.paths)), line=e(pile_test.straight(r.fixes)),
                ride=e(pile_test.ride(r.fixes, X, 0)), need=np.array([hidden.share_needed(r.paths[:, k], ball[k]) for k in ks]),
                wide=np.array([np.quantile(np.linalg.norm(r.paths[:, k] - np.median(r.paths[:, k], 0), axis=1), .9) for k in ks]), right=(r.holder[:, use] == holder[use]).mean(0))


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    with ProcessPoolExecutor(6) as pool:
        R = [r for r in pool.map(play, range(a, b)) if r]
    for r in R:
        h = r["hide"]
        if h.any():
            print(f"  {r['seed']:3d} hidden {h.sum():2d}/{len(h)}: ours {100 * np.median(r['ours'][h]):5.1f}  line {100 * np.median(r['line'][h]):5.1f}  in 90% {100 * (r['need'][h] < .9).mean():3.0f}%")
    pile_test.report("all", R)
    keep = ("hide", "wait", "ours", "line", "ride", "need", "wide", "right")
    for name, free in (("nobody has it", True), ("held", False)):
        pile_test.report(name, [dict(r, **{k: r[k][r["free"] == free] for k in keep}) for r in R])
    H = np.concatenate([~r["hide"] for r in R])
    print(f"\nin view: ours {100 * np.median(np.concatenate([r['ours'] for r in R])[H]):.1f} cm, crossing point alone {100 * np.median(np.concatenate([r['line'] for r in R])[H]):.1f}")

"""Asserts the geometry is exact on clean data before we trust it on noisy data. Needs no footage.

    python selfcheck.py
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from replay4d import body, build, calib, call, corner, drawn, export, geom, hidden, oneway, outline, people, split, sync, synthetic, track
from replay4d.people import J, JOINTS

cams = [geom.look_at(C, tgt, f) for _, C, tgt, f in synthetic.RIG]
Ps = [geom.P_of(*c) for c in cams]

# 1. Triangulation recovers a known 3D point exactly from noiseless pixels (2, 3 and 4 views).
X = np.array([64.2, 0.7, 3.1])
uvs = [geom.project(P, X[None])[0][0] for P in Ps]
for n in (2, 3, 4):
    Xe, rms = geom.triangulate(Ps[:n], uvs[:n])
    assert np.linalg.norm(Xe - X) < 1e-6 and rms < 1e-6, (n, Xe, rms)

# 2. Gauss-Newton refinement lowers reprojection error vs plain DLT on noisy pixels.
rng = np.random.default_rng(1)
noisy = [uv + rng.normal(0, 2, 2) for uv in uvs]
_, rms_dlt = geom.triangulate(Ps, noisy, iters=0)
_, rms_gn = geom.triangulate(Ps, noisy)
assert rms_gn < rms_dlt - 1e-6, (rms_gn, rms_dlt)

# 3. Calibration from noiseless field points recovers focal length and camera position exactly.
land = geom.field_landmarks()
for (K, R, t) in cams:
    P = geom.P_of(K, R, t)
    vis = geom.visible(P, land)
    Ke, Re, te, rms = geom.calibrate(land[vis], geom.project(P, land[vis])[0])
    assert abs(Ke[0, 0] - K[0, 0]) < 1e-2 and np.linalg.norm(Re.T @ te - R.T @ t) < 1e-3, (Ke[0, 0], K[0, 0])

#    Marks that fit no camera are refused, the painted sizes are the rule book's, and the simulation calibrates its own cameras.
scattered = land[vis], np.random.default_rng(0).uniform(0, 1000, (vis.sum(), 2))
try:
    geom.calibrate(*scattered)
except RuntimeError as e:
    assert "reprojection" in str(e), e
else:
    raise AssertionError("a bad calibration was accepted")
assert np.isclose(np.ptp(land[:, 1]), 48.768) and np.isclose(corner.GL_W, 0.2032) and np.isclose(corner.PYLON_H, 0.4572)
t, Xs, V, _ = synthetic.throw(65.0, 0.05)
for (K, *_), (Ke, _, _, rms, _) in zip(cams, synthetic.trial(np.random.default_rng(0), cams, t, Xs, V)["calib"]):
    assert 0.2 < rms < 3 and Ke[0, 0] != K[0, 0], rms

# 4. A pass slowed by the air: the fit must find the drag, the sub-frame contact time and the spot from clean
#    samples. Fitted as if there were no air it must miss, or the check proves nothing.
for loss in synthetic.LOSSES:
    t, Xs, V, k = synthetic.throw(65.0, 0.05, loss)
    assert abs(1 - np.linalg.norm(V[-1, :2]) / np.linalg.norm(V[0, :2]) - loss) < 0.01, loss
    tc, spot = synthetic.touchdown(*synthetic.fit_arc(t, Xs))
    assert abs(tc - synthetic.FLIGHT_T) < 1e-6 and np.allclose(spot, [65.0, 0.05], atol=1e-5), (tc, spot)
    _, spot = synthetic.touchdown(*synthetic.fit_arc(t, Xs, (0.0, 1e-9)))
    assert abs(spot[1] - 0.05) > 0.05, spot
guess = lambda y: [dict(spot=np.array([65, v])) for v in np.random.default_rng(0).normal(y, 0.014, 100)]
assert [synthetic.verdict(guess(y))[0] for y in (0.05, 0.01, -0.01, -0.05)] == ["IN", "TOO CLOSE TO CALL", "TOO CLOSE TO CALL", "OUT"]

# 5. Corner calibration from clicks (calib.py): a 640x360 broadcast-style camera over the pylon corner,
#    clicks = pylon corners, yard marks at an unknown offset, and 2 clicks on each painted line.
#    Must recover zoom, camera position, the offset, and which (mirror) corner it is.
SIZE = (640, 360)
for mirror in (False, True):
    F = calib.world_flip(mirror)
    K, R, t = geom.look_at(np.array([3.0, -4.0, 11.0]) @ F, np.array([1.2, 0.6, 0.0]) @ F, 900, SIZE)
    P = geom.P_of(K, R, t)
    offset = [0.12, 0.43]
    pts = {}
    for name, kind, d in corner.landmarks():
        if kind.endswith("line"):
            X = np.array([d[0] + s * (d[1] - d[0]) for s in (0.3, 2.5)])
        else:
            X = d[None]
        X = X + [*offset, 0] if kind[0] == "g" else X
        uv = geom.project(P, X @ F)[0]
        if geom.visible(P, X @ F, SIZE).all():
            pts[name] = uv.tolist()
    (cal, per), = calib.solve([dict(video="synthetic", frame=0, size=list(SIZE), points=pts)])
    Ce = -np.array(cal["R"]).T @ np.array(cal["t"])
    assert cal["mirror"] == mirror and cal["rms"] < 0.2, (mirror, cal["rms"])
    assert abs(cal["K"][0][0] - 900) < 2 and np.linalg.norm(Ce - (-R.T @ t)) < 0.02 and np.allclose(cal["offset"], offset, atol=0.005), \
        (cal["K"][0][0], Ce, cal["offset"])

#    And a long telephoto view (136 m away, 3.7 deg wide) with a pixel of click noise: nearly flat, so
#    many starting guesses slide into a wrong camera. Distance stays loose here (it trades off with zoom).
SEEN = [n for n, *_ in corner.landmarks() if n.startswith(("sideline", "goal line", "5-yd line"))
        or "-yd mark" in n or n.endswith("field side, inbounds corner")]
K, R, t = geom.look_at((18, 133, 23), (1.3, 1.5, 0), 10000, SIZE)
P, rng, pts = geom.P_of(K, R, t), np.random.default_rng(2), {}
for name, kind, d in corner.landmarks():
    if name in SEEN:
        if kind.endswith("line"):
            X = d[0] + np.outer(np.linspace(-1, 9, 200), d[1] - d[0])
            uv = geom.project(P, X[geom.visible(P, X, SIZE)])[0]
            uv = uv[[0, len(uv) // 2, -1]]
        else:
            uv = geom.project(P, (d + [0, 0.25, 0] if kind == "gpt" else d)[None])[0]
        pts[name] = (uv + rng.normal(0, 1, uv.shape)).tolist()
(cal, _), = calib.solve([dict(video="synthetic telephoto", frame=0, size=list(SIZE), points=pts)])
assert not cal["mirror"] and cal["rms"] < 1.5, cal["rms"]
assert np.linalg.norm(calib.center_of(cal) - [18, 133, 23]) < 20, calib.center_of(cal)

#    One mark in the wrong place must be refused, not averaged in.
spoiled = pts | {"pylon top: field side, inbounds corner": (pts["pylon top: field side, inbounds corner"] + np.array([[60, -40]])).tolist()}
try:
    calib.solve([dict(video="spoiled", frame=0, size=list(SIZE), points=spoiled)])
except SystemExit as e:
    assert "recheck the clicks" in str(e), e
else:
    raise AssertionError("a misplaced mark was accepted")
#    Paint about to leave the picture is not looked up.
spots = np.array([[u, 180.0] for u in (2, 320, 638)])
assert calib.readable(np.c_[np.eye(3)[:, :2], [0, 0, 0], [0, 0, 1]], np.c_[spots, [0, 0, 0]], SIZE).tolist() == [False, True, False]

#    A camera that pans 23 degrees is carried along by the texture alone.
pan = [np.r_[np.log(900), geom.rot_vector(geom.look_at((3, -4, 11), (1.2 + 0.15 * i, 0.6, 0), 900, SIZE)[1]), 3, -4, 11] for i in range(31)]
ground = [track.camera(x, SIZE) @ np.delete(np.eye(4), 2, 1) for x in pan]
carried = track.first_guess([None] + [b @ np.linalg.inv(a) for a, b in zip(ground, ground[1:])], {0: pan[0]}, np.zeros((100, 3)) + [1.2, 0.6, 0], SIZE)
assert len(carried) == 31 and np.abs(carried[30] - pan[30])[:4].max() < 0.02, carried[30] - pan[30]

# 6. Sync (sync.py): a live camera and a 6x slow-motion replay of a curved ball path. The grid search
#    must recover the replay's rate and offset from the ball rays alone.


def fake_shot(name, C, tgt, f, frames, ball_at):
    s = object.__new__(sync.Shot)
    K, R, t = geom.look_at(np.array(C, float), np.array(tgt, float), f, SIZE)
    s.name, s.size, s.blob = name, SIZE, False
    s.frames = s.cam_frames = np.asarray(frames, float)
    s.P = np.repeat(geom.P_of(K, R, t)[None], len(frames), 0)
    s.uv = geom.project(s.P[0], ball_at)[0]
    return s


path = lambda T: np.c_[1.5 - 0.1 * (T - 160), 0.5 - 0.02 * (T - 160) ** 2, 0.8 - 0.004 * (T - 160) ** 2]
live = fake_shot("live", (20, 60, 25), (0.5, 0, 0.5), 3000, np.arange(160, 176), path(np.arange(160, 176)))
c_true, m_true = -900.0, 6.0
rf = np.arange(c_true + m_true * 162, c_true + m_true * 174)
rep = fake_shot("rep", (-6, -5, 2), (0.5, 0, 0.5), 900, rf, path((rf - c_true) / m_true))
cost, c, m = sync.search(live, rep, np.geomspace(1, 12, 80))
assert abs(m - m_true) / m_true < 0.01 and abs((c + m * 168) - (c_true + m_true * 168)) < 0.3, (c, m)
assert cost < 1e-4, cost      # m^2; not zero: the ball is interpolated between live frames

# 7. Bodies (body.py): a figure runs 3 m and turns, seen by three cameras, two of them slow motion, with 1 px
#    of noise, a third of the sightings missing and some wild ones. Joints must come back to a few centimeters.
figure = {k: np.array(v)[[2, 0, 1]] + [0, 0, 0.86] for k, v in       # y-up, facing z -> z-up, facing x
          json.loads(Path("web/assets/body.json").read_text())["joints"].items()}
figure |= {"nose": figure["head_top"] + [.09, 0, -.12]}
for side, out in (("l", .04), ("r", -.04)):
    figure |= {f"eye_{side}": figure["head_top"] + [.08, out / 2, -.09], f"ear_{side}": figure["head_top"] + [0, 2 * out, -.12],
               f"small_toe_{side}": figure[f"toe_{side}"] + [-.04, out, 0], f"heel_{side}": figure[f"ankle_{side}"] + [-.05, 0, -.05]}
pose = np.array([figure[k] for k in JOINTS])


def runner(T):
    turn = 0.02 * (np.asarray(T, float) - 160)
    c, s, o = np.cos(turn), np.sin(turn), np.zeros(len(turn))
    Rz = np.stack([c, -s, o, s, c, o, o, o, o + 1], 1).reshape(-1, 3, 3)
    return np.einsum("nij,kj->nki", Rz, pose) + np.c_[3 - turn * 7, 1 - turn * 2, o][:, None]


timing = {"a": sync.Clock.steady(0, 1), "b": sync.Clock([60, 120, 190], [160, 170, 180]), "c": sync.Clock.steady(-400, 3)}
rig = {"a": ((20, 60, 25), 5000), "b": ((-6, -5, 2), 500), "c": ((25, -20, 6), 1800)}
shots, seen = [], {}
for name, (C, f) in rig.items():
    frames = np.arange(*timing[name].frame([160, 181]))
    s = fake_shot(name, C, (1.5, 1, 1), f, frames, np.zeros((len(frames), 3)))
    uv = geom.project(s.P[0], runner(timing[name].live(frames)).reshape(-1, 3))[0].reshape(-1, len(JOINTS), 2)
    uv += rng.normal(0, 1, uv.shape) + (rng.random((*uv.shape[:2], 1)) < 0.03) * rng.normal(0, 40, uv.shape)
    shots.append(s)
    seen[name] = (frames, uv, (rng.random(uv.shape[:2]) > 0.33).astype(float))
times = np.arange(160, 180.5, body.STEP)
X = body.solve(body.Views(shots, seen), timing, times, len(JOINTS), True)
off = np.linalg.norm(X - runner(times), axis=2)
assert np.median(off) < 0.03 and np.quantile(off, 0.95) < 0.08, (np.median(off), np.quantile(off, 0.95))
for a, b in (("hip_l", "knee_l"), ("knee_r", "ankle_r"), ("shoulder_l", "elbow_l")):      # bones keep their length
    assert np.ptp(np.linalg.norm(X[:, J[a]] - X[:, J[b]], axis=1)) < 0.03, (a, b)
assert X[:, :, 2].min() > 0, X[:, :, 2].min()                                              # nobody sinks into the ground
#    A shaking hand is not smoothed away, and a point seen below the ground is kept on top of it.
shake = lambda T: np.c_[1.5 + 0.15 * np.sin(np.asarray(T) * np.pi / 4), 0 * T + 1, 0 * T - 0.05]
spot = {q.name: (seen[q.name][0], geom.project(q.P[0], shake(timing[q.name].live(seen[q.name][0])))[0][:, None], np.ones((len(q.frames), 1))) for q in shots}
hand = body.solve(body.Views(shots, spot), timing, times, 1, False)[:, 0]
assert np.abs(hand - shake(times))[4:-4, 0].max() < 0.05 and hand[:, 2].min() > -0.01, (np.abs(hand - shake(times))[4:-4, 0].max(), hand[:, 2].min())
count = body.count_seen(body.Views(shots, seen), timing, times, X)
assert count.max() == 3 and count[-1].max() < 3 and np.mean(count == 0) < 0.2, (count.max(), count[-1].max(), np.mean(count == 0))

#    Legs and arms swapped by one camera for a while must be swapped back. Joints at the picture's edge count for nothing.
mixed = {k: (f, uv.copy(), w.copy()) for k, (f, uv, w) in seen.items()}
swap = [J[n[:-2] + {"l": "_r", "r": "_l"}[n[-1]]] if n[-2:] in ("_l", "_r") else J[n] for n in JOINTS]
for part in mixed["a"][1:]:
    part[5:12] = part[5:12][:, swap]
body.unswap(body.Views(shots, mixed), timing, times, X)
assert np.mean(np.abs(mixed["a"][1] - seen["a"][1]) > 1e-9) < 0.1
kp = np.full((1, 26, 2), 100.0)
kp[0, J["toe_l"]] = 100, 358
trust = body.weights(kp, np.ones((1, 26)), SIZE)[0]
assert trust[J["toe_l"]] == 0 and trust.sum() == 25, trust

#    Told only a steady speed for the replay that speeds up, the clock fit must find the change of speed.
others = body.solve(body.Views([shots[0], shots[2]], seen), timing, times, len(JOINTS), True)
clock, _ = body.align(shots[1], [(body.Views(shots, seen), others, 1.0)], sync.Clock([60, 190], [161, 179]), times)
probe = np.array([70, 95, 120, 150, 180])
assert np.abs(clock.live(probe) - timing["b"].live(probe)).max() < 0.4, (clock.live(probe), timing["b"].live(probe))

#    A joint that stays put on the ground is found from its sight lines alone, even with wild sightings.
still = np.array([2.5, 0.12, 0.03])
for q in shots:
    f, uv, w = seen[q.name]
    uv[:, J["toe_r"]] = geom.project(q.P[0], still[None])[0] + rng.normal(0, 1, (len(f), 2))
    uv[::9, J["toe_r"]] += 60
    uv[:, J["small_toe_r"]] = geom.project(q.P[0], still[None] - [0, 0.04, 0])[0] + rng.normal(0, 1, (len(f), 2))
    w[:, [J["toe_r"], J["small_toe_r"]]] = 1
spot = call.planted(body.Views(shots, seen), timing, times, J["toe_r"], 162, 170, 0.03)
assert np.linalg.norm(spot - still[:2]) < 0.015, spot

#    A step is a foot that stands still, measured at the shoe's outer edge, not one that skims the grass.
step = np.tile(pose + [0, 1, 1.0], (len(times), 1, 1))
slide = np.maximum(times - 170, 0)[:, None] * [0.1, 0, 0]
step[:, J["toe_r"]], step[:, J["small_toe_r"]] = still + slide, still - [0, 0.04, 0] + slide
step[(times == 172.5) | (times == 173)] = step[times == 172][0]                                 # a flicker of noise is no step
found, _ = call.steps(times, step, 178, body.Views(shots, seen), timing)
(when, which, edge, *_), = found
assert which == "toe_r" and 169 <= when <= 171 and abs(edge - 0.06) < 0.02, found

#    Every step counts: left foot out at 164, then right foot in at 170. The same left foot down for a moment, seen by
#    nobody, or out of sight, is doubt, and a doubt blocks "touchdown" but never hides an out.
toes = [J["toe_l"], J["small_toe_l"]]
out_at = np.array([[3.5, -0.10, 0.03], [3.5, -0.14, 0.03]])


def stepping(down, up, blind=None, skim=0.0, dark=4):
    """What the rebuild says when the left foot is down out of bounds from `down` to `up`, unseen for `dark` frames from `blind` on."""
    X, views = step.copy(), {}
    away = np.maximum(np.maximum(down - times, times - up), 0)[:, None, None]
    X[:, toes] = out_at + away * [0.2, 0, 0.1]
    X[:, toes, 2] += (skim * (times - down) * (away[:, 0, 0] == 0))[:, None]            # still sinking: passing over the line, not on it
    X[:, [J["hip_l"], J["hip_r"]], 1] = 0.3
    for q in shots:
        f, uv, w = (v.copy() for v in seen[q.name])
        at = np.stack([np.interp(timing[q.name].live(f), times, X[:, j, k]) for j in range(26) for k in range(3)], 1).reshape(-1, 26, 3)
        uv, w[:] = geom.project(q.P[0], at.reshape(-1, 3))[0].reshape(-1, 26, 2), 1
        if blind:
            w[np.ix_((timing[q.name].live(f) > blind) & (timing[q.name].live(f) < blind + dark), toes)] = 0
        views[q.name] = f, uv, w
    ball = np.c_[0.1 * (176 - times), np.full(len(times), -0.05), np.full(len(times), 0.4)]
    return call.events(times, ball, np.ones(len(times), bool), X, body.Views(shots, views), timing)


e = stepping(162, 165)
assert [s[1] for s in e["steps"]] == ["toe_l", "toe_r"] and abs(e["step"][2] + 0.16) < 0.02 and not e["doubts"], e
assert e["short"][0] <= 1.4 - call.BALL[0] <= e["short"][1] < e["short"][0] + 0.3, "the ball was 1.4 m out when the shoe came down"
assert call.decide([e] * 20)["verdict"] == "no touchdown"
for e, why in (stepping(162, 163), "for a moment"), (stepping(162, 165, 161.5), "well enough"), (stepping(100, 101, 162), "out of sight"):
    assert e["step"][1] == "toe_r" and e["step"][2] > 0 and any(why in d for d in e["doubts"]), e
    assert call.decide([e] * 20)["verdict"] == "undetermined"
assert not stepping(162, 163, skim=-0.05)["doubts"]                                          # a foot skimming over the line
for dark, doubt in (0.8, False), (2, True):                                                  # two frames hide a tap; the time between two pictures is no doubt
    assert bool(stepping(100, 101, 162, dark=dark)["doubts"]) == doubt, dark
#    Disturbed rebuilds: the named camera really is left out, and sight lines and clocks move by about what is claimed.
play = dict(box=call.BOX, fit=None, shots=shots, timing=timing, t=times, Xb=X[:, :1], Xs=[X], views=[body.Views(shots, seen)],
            ball=body.Views(shots, {k: (f, uv[:, :1], w[:, :1]) for k, (f, uv, w) in seen.items()}))
solve, fed = body.solve, []
body.solve = lambda views, clocks, t, n, skeleton, **_: (fed.append((views.seen, clocks)), np.zeros((len(t), n, 3)))[1]
try:
    call.disturbed(play, without="b")
    assert all(set(v) == {"a", "c"} for v, _ in fed), [set(v) for v, _ in fed]
    fed.clear()
    shots[0].blob = True                         # a far camera that sees glove and ball as one
    for k in range(40):
        call.disturbed(play, seed=k)
    shots[0].blob = False
finally:
    body.solve = solve
late = [c["b"].live(100) - timing["b"].live(100) for _, c in fed]
meters = np.linalg.norm(np.array(shots[0].P[0] @ [0, 0, 0.5, 1])[2]) / 5000                   # one pixel of camera a, near the pylon
moved = [np.mean(v["a"][1] - seen["a"][1]) * meters for v, _ in fed[1::2]]
glove = [np.linalg.norm(np.mean(b["a"][1] - p["a"][1][:, :1], 0)) * meters for (b, _), (p, _) in zip(fed[::2], fed[1::2])]   # the ball moves on, the body does not
assert 0.02 < np.mean(glove) < call.GLOVE, np.mean(glove)
assert 0.1 < np.std(late) < 0.2 and 0.012 < np.std(moved) < 0.035, (np.std(late), np.std(moved))

# 8. The call (call.py): a ball that reaches the pylon at 170, hands that land out of bounds before or after.
B = np.c_[0.085 + 0.1 * (170 - times), np.full(len(times), 0.3), np.full(len(times), 0.6)]
known = np.ones(len(times), bool)
when, how, _ = call.ball_scores(times, B, known)
assert how == "plane" and abs(when - 170) < 0.05, (how, when)
B[:, 1:] = -0.05, 0.5
assert call.ball_scores(times, B, known)[1] == "pylon"

#    The ball's true outline (outline.py): its drawn edge is the edge of its surface, seen from close by, and a tilted ball
#    reaches the goal line with whatever part of it comes first.
P = geom.P_of(*geom.look_at((9, 6, 2.0), (0, 0, 0.5), 6000, (1280, 720)))
tilt = np.array([[0.6, -0.4]])
a = outline.axis(tilt)[0]
side, up = np.linalg.svd(a[None])[2][1:]
turn = np.linspace(0, 2 * np.pi, 200)
skin = np.concatenate([[0.1, 0.0, 0.5] + z * a + w * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * up)
                       for z, w in zip(np.interp(np.linspace(0, 32, 400), range(33), outline.SLICE), np.interp(np.linspace(0, 32, 400), range(33), outline.RADIUS))])
N = outline.normals(32)
far, points = outline.edge(P[None], np.array([[0.1, 0, 0.5]]), a[None], N)
assert np.abs(far[0] - (geom.project(P, skin)[0] @ N.T).max(0)).max() < 1.2, "px, of a ball 140 px long"
assert np.abs((points[0] * N).sum(1) - far[0]).max() < 0.1
assert abs(outline.reach(a[None], [1, 0, 0])[0] - (skin[:, 0] - 0.1).max()) < 0.001
tilted = np.c_[0.1 * (170 - times), np.full(len(times), 0.3), np.full(len(times), 0.6), np.tile(tilt, (len(times), 1))]
assert abs(call.ball_scores(times, tilted, known)[0] - (170 - (skin[:, 0] - 0.1).max() / 0.1)) < 0.05
gap = call.pylon_gap(np.array([[0.3, -0.05, 0.3, 0, 0]]))[0]                   # pointing at the pylon, 30 cm from it
assert abs(gap - (0.3 - outline.HALF)) < 0.01, gap
flat = np.zeros((60, 60, 3), np.float32)
flat[..., 0] = 1
flat[20:40, 20:40] = 0, 1, 0                                                   # leather, with half of its right edge under a glove
flat[20:30, 36:40] = 0, 0, 1
off = outline.look(flat, np.zeros(2), np.array([[41.0, 35], [41, 25], [30, 18]]), np.array([[1.0, 0], [1, 0], [0, -1]]), 20, 5)
assert abs(off[0] + 1.5) < 0.1 and np.isnan(off[1]) and abs(off[2] + 1.5) < 0.1, off

X = np.tile(pose + [0, 1, 1.0], (len(times), 1, 1))
X[:, J["wrist_l"], 1] = -0.3
X[:, J["wrist_l"], 2] = 0.05 + 0.1 * (174 - times)
early, late, name = call.leaves_bounds(times, X, 161)
assert name == "wrist_l" and abs(late - 174) < 0.05 and abs(early - 172.6) < 0.05, (early, late, name)
runs = lambda ball, out, y: [dict(ball=(ball, "pylon", None), out=(out, out + 1, "wrist_l"), step=(165, "toe_l", y, 160), doubts=[], short=1.0, wide=0.0)] * 10
assert call.decide(runs(170, 172, 0.1))["verdict"] == "touchdown"
assert call.decide(runs(170, 172, -0.1))["verdict"] == "no touchdown"
assert call.decide(runs(174, 172, 0.1))["verdict"] == "no touchdown"
assert call.decide(runs(170, 172, 0.1) + runs(170, 172, -0.1))["verdict"] == "undetermined"
assert call.decide(runs(170, 169.5, 0.1))["verdict"] == "undetermined"         # inside the hand's own range
assert call.decide(runs(170, 172, 0.1) + [None] * 2)["verdict"] == "undetermined"       # failed rebuilds count against a call
assert call.decide(runs(170, 172, 0.1) * 2 + [None] * 2)["verdict"] == "undetermined"   # 20 of 22 is not enough
assert call.NOISE_RUNS >= 16

#    Following people: which way a body points, and one bad frame must not cost a player their track.
lying = np.zeros((26, 2))
lying[J["neck"]] = 10, 0
assert abs(people.body_angle(lying) - np.pi / 2) < 1e-9


class OnePerson:
    """A stand-in for the two networks: one upright person walking right, unreadable in frame 5."""
    at = lambda self, f: (pose @ [[0, 0], [-60, 0], [0, -60]]) + [200 + 4 * f, 250]

    def boxes(self, f):
        return np.array([[*self.at(f).min(0), *self.at(f).max(0), 0.9]])

    def pose(self, f, center, half, angle):
        good = f != 5 and np.linalg.norm(self.at(f).mean(0) - center) < 40 and abs(angle) < 0.5
        return self.at(f), np.full(26, 0.9 if good else 0.1)


rows = people.follow(OnePerson(), range(12))
assert {r[1] for r in rows} == {0} and {r[0] for r in rows} >= set(range(12)) - {5}, [(r[0], r[1]) for r in rows]

# 9. The footage steps on footage: a drawn play goes through split, calib, track, ball and sync, seen in a mirror so
#    that the corner must be recognized too. The answers must be near what is known to be there.
r = drawn.run(1)
assert abs(r["frames"]) < 0.3 and np.abs(r["off"]).max() < 3, r      # live frames; cm
assert r["camera_px"] < 3 and r["rate"] < 3 and r["offset"] < 6, r   # px; %; cm

#    With perfect marks, snapping to the paint must not move a camera off them by more than its own precision.
#    It once did, by 4 px, because paint leaving the picture counted as a miss.
drawn.MARK_PX = 0
assert drawn.snap_error(4) < 2.5, drawn.snap_error(4)

#    Two angles of one field share most of their colors. That is a cut if the picture jumps, and only then.
colors = [np.float32(np.array(h) / np.linalg.norm(h)) for h in ([[0.7], [0.3]], [[0.28], [0.72]])]
assert split.HARD * 0.75 < split.dist(*colors) < split.HARD, split.dist(*colors)
small = [np.full((36, 64), v, np.float32) for v in (90, 130)]
angles = lambda second: [(colors[0], small[0])] * 20 + [(colors[1], second)] * 20
assert split.find_shots(angles(small[1])) == [(0, 19), (20, 39)] and split.find_shots(angles(small[0])) == [(0, 39)]

#    Unreadable input is refused in words.
for bad in (lambda: split.main("no-such-clip.mp4"), lambda: calib.main(["no-such.json"]), lambda: sync.load("no-such.json"),
            lambda: calib.read_marks({"no such mark": [[1, 2]]})):
    try:
        bad()
    except SystemExit as e:
        assert "no" in str(e)
    else:
        raise AssertionError("bad input was accepted")
assert not Path("no-such-clip").exists()

# 10. A ball in free fall must show gravity and nothing else.
t = np.arange(0, 12, 0.5)
fall = np.c_[3 * t / 30, 0 * t, 2 - 9.81 / 2 * (t / 30) ** 2]
assert np.allclose(body.ball_acceleration(t, fall, 30), (9.81, 0), atol=1e-6)

# 11. What the website gets (export.py): the runner, the ball and the camera, put back together, must land where the film
#     shows them, at both corners of the end zone. The opposite corner once came out reversed left to right.
t = np.arange(0, 20, body.STEP)
ball_path, runner = np.c_[4 - 0.2 * t, 0.5 + 0 * t, 0.6 + 0 * t], np.tile(pose, (len(t), 1, 1))
runner[..., 0] += 4 - 0.2 * t[:, None]
for side in (1, -1):
    F, q = np.diag([1, side, 1]), sync.Shot.__new__(sync.Shot)
    cam = geom.P_of(*geom.look_at(np.array([-6.0, 5, 3]), np.array([1.5, 0.4, 0.8]), 1200, (960, 540)))     # a real camera, never a mirrored one
    world, joints = ball_path * [1, side, 1], runner * [1, side, 1]
    q.name, q.video, q.size, q.offset, q.mirror, q.blob, q.cam_frames = "a", "no-such-clip.mp4", (960, 540), np.zeros(2), side < 0, False, np.arange(21)
    q.P = np.tile(np.c_[cam[:, :3] @ F, cam[:, 3]], (21, 1, 1))
    f, saw = np.arange(1, 19), np.ones((18, 26))
    saw[5:15, J["knee_l"]] = 0
    looks = body.Views([q], dict(a=(f, geom.project(q.P[0], runner[2 * f].reshape(-1, 3))[0].reshape(-1, 26, 2), saw)))
    out = export.describe(dict(t=t, Xb=ball_path[:, None], Xs=[runner], shots=[q], views=[looks], timing=dict(a=sync.Clock.steady(0, 1))),
                          dict(verdict="undetermined", reason=""), np.full(len(t), 2), [np.full((len(t), 26), 2)], 30, rects=dict(a=(100, 40, 700, 460)))
    c = out["clips"][0]
    assert c["size"] == [700, 460] and c["live"][3] == 3
    assert [c["sees"][0][k] for k in (3, 10)] == [2 ** 26 - 1, 2 ** 26 - 1 - 2 ** J["knee_l"]], "only a joint this camera saw is drawn on its clip"
    for ours, true in ((np.array(out["ball"]), world), (np.reshape(out["people"][0]["joints"], (-1, 3)) / 1000, joints.reshape(-1, 3))):
        assert np.abs(geom.project(np.array(c["P"][3]), ours)[0] + [100, 40] - geom.project(cam, true)[0]).max() < 0.5 and out["side"] == side, side

#     Which moment decides, and the distance that goes with it.
runs = lambda verdict, foot, step=(165, "toe_l", 0.1, 160, 158): dict(verdict=verdict, runs=64, need=61, touchdown=40, no_touchdown=10, in_doubt=0, foot_inside=50,
    main=dict(ball=(170, "pylon", 0), step=step, out=None), spread=dict(foot=foot, margin=None, short=[1.4, 1.6], wide=[0, 0.02]))
assert export.deciding(runs("touchdown", [0.1, 0.3]))["t"] == 170 and "wide" in export.deciding(runs("touchdown", [0.1, 0.3]))
assert export.deciding(runs("no touchdown", [-0.3, -0.1]))["t"] == 159 and "short" in export.deciding(runs("undetermined", [-0.1, 0.1]))
assert export.deciding(runs("undetermined", [-0.1, 0.1]))["shoe"] == "toe_l" and "shoe" not in export.deciding(runs("touchdown", [0.1, 0.3]))
assert export.deciding(runs("no touchdown", [0.1, 0.3]))["t"] == 170 == export.deciding(runs("undetermined", None, None))["t"]
walk = np.linspace(0, 1, 50)[:, None] * [1.0, 0, 0]
assert export.stands(walk, 1) and not export.stands(5 * walk, 1), "a bystander is told from a runner by how far they get"

#     A build runs a step that names no results every time, and skips one whose results are newer than its inputs.
ran, build.subprocess = [], SimpleNamespace(run=lambda command: ran.append(command[2]) or SimpleNamespace(returncode=0))
build.run("sync", [], [], [])
build.run("calib", [], ["selfcheck.py"], ["selfcheck.py"])
assert ran == ["replay4d.sync"], ran

#     A ball nobody holds follows gravity while no camera sees it: thrown past a player, lost from view for a quarter of a second.
t = np.arange(40) / 30
still = np.array([[0, 0, z] for z in np.linspace(0.05, 1.86, 26)])
thrown = np.stack([-6 + 9 * t, 3 + 0 * t, 1.5 + 6 * t - 4.905 * t ** 2], 1)
views = [np.repeat(geom.P_of(*geom.look_at(C, [0, 3, 2], 1500))[None], 40, 0) for C in ([2, -25, 6], [-28, 8, 5])]
spots = [np.stack([geom.project(P[0], X[None])[0][0] for X in thrown]) for P in views]
for uv in spots:
    uv[14:22] = np.nan
flying = hidden.track(t, views, np.tile(still, (40, 1, 1, 1)), np.full((40, 1, 26), 0.02), [(uv, np.ones(40), 2.0) for uv in spots], n=1500, paths=100, blocked=False)
assert np.linalg.norm(hidden.best(flying.paths)[14:22] - thrown[14:22], axis=1).max() < 0.15, "a loose ball does not fly freely"

#     One camera cannot tell how far away the ball is. oneway.py takes that from the hands, and must say so: with hands that are
#     10 cm off along the line of sight, direction and tilt stay right and the truth lies inside the stated range.
P = np.repeat(geom.P_of(*geom.look_at([45, -29, 17], [0, 0, 0.5], 9000, (1280, 720)))[None], 12, 0)
t = np.arange(0, 6, body.STEP)
c, a = np.stack([1 - 0.3 * t, 0.8 - 0.2 * t, 0.6 + 0 * t], 1), outline.axis(np.array([0.5, -0.3]))
off = np.array([45, -29, 16.5]) / np.linalg.norm([45, -29, 16.5]) * 0.1
rings = {str(f): oneway.ring(P[f], c[f], a)[[0, 15, 30, 50]].tolist() for f in range(12)}
one = oneway.fit(P, t, dict(stripe=rings), t, c + off, tries=((0.3, -0.1),))
miss = one["ball"] - c
sight = off / 0.1
assert np.linalg.norm(miss - (miss @ sight)[:, None] * sight, axis=1).max() < 0.03, "the ball leaves its line of sight"
assert (np.abs(miss @ sight) < 1.645 * np.sqrt(np.einsum("i,nij,j->n", sight, one["spread"][:, :3, :3], sight))).all(), "the stated range is too short"

#     A second camera that sees the ball only as a blob settles the distance, and the ring at the far end works like the near one.
Q = geom.P_of(*geom.look_at([-28, 2, 6], [0, 0, 0.5], 3000, (1280, 720)))
spots = [(Q, when, geom.project(Q, np.array([np.interp(when, t, v) for v in c.T])[None])[0][0]) for when in (0.5, 2.5, 4.5)]
both = {str(f): oneway.ring(P[f], c[f], a, -1)[[0, 15, 30, 50]].tolist() for f in range(12)}
two = oneway.fit(P, t, dict(stripe=rings, far=both), t, c + off, also=spots, tries=((0.3, -0.1),))
assert np.linalg.norm(two["ball"] - c, axis=1).max() < 0.04 < np.linalg.norm(miss, axis=1).max(), "a second camera does not settle the distance"

#     The odds that the ball broke the goal line by some moment: even when its front is measured right on the line, near certain a
#     moment later, and nil for a ball that crosses outside the pylon.
t, tilt = np.arange(0, 6, body.STEP), np.array([0.5, -0.3])
front = outline.reach(outline.axis(tilt)[None], [1, 0, 0])[0]
flight = dict(t=t, ball=np.stack([0.3 * (3 - t) + front, 0 * t + 1, 0 * t + 0.6], 1), tilt=np.repeat(tilt[None], len(t), 0), spread=np.repeat(np.diag([0.01, 1e-6, 1e-6, 1e-6, 1e-6])[None], len(t), 0))
early, even, late = outline.crossed(flight, (2, 3, 4.5))
assert early < 0.01 and abs(even - 0.5) < 0.02 and late > 0.99, (early, even, late)
assert outline.crossed(dict(flight, ball=flight["ball"] * [1, -1, 1]), (4.5,), 0.09)[0] < 0.01, "a ball that crosses outside the pylon counts"

#     The shoe that decides a catch is measured at its outer edge, and only while it is planted.
feet = np.zeros((12, 26, 3))
feet[..., 1], feet[6:, :, 1] = 0.30, -1
feet[:6, J["heel_r"], 1] = 0.24
inside = oneway.footing(dict(foot="r", planted=[0, 2.5]), dict(t=np.arange(12) * 0.5, p0=feet))
assert abs(np.median(inside) - (0.24 - oneway.SHOE)) < 0.01 and 0.06 < inside.std() < 0.12

#     The staged plays are called as they were staged, the truth lies inside the range stated, and the ball stays in one hand.
#     The README and the page say what the results say.
def about(r):
    """The middle of a range and how far it reaches either way."""
    m, off = abs(sum(r)) / 2, (r[1] - r[0]) / 2
    return f"{int(100 * m + 0.5)} ± {int(np.ceil(100 * off))} cm" if m < 0.995 else f"{m:.2f} ± {off:.2f} m"


root, size, over = Path(__file__).parent, lambda m: f"{int(100 * abs(m) + 0.5)} cm" if abs(m) < 0.995 else f"{abs(m):.2f} m", lambda m: "inside" if m > 0 else "over"
readme, site = (root / "README.md").read_text(), (root / "web" / "index.html").read_text()
real = json.loads((root / "data" / "four-camera-dive.json").read_text())
rows = [["Real dive, four cameras", real["verdict"], real, {}, {}]]
for n in ("close", "inbounds", "stepped-out"):
    p = json.loads((root / "data" / f"staged-{n}.json").read_text())
    d, truth = p["deciding"], p["truth"]
    assert p["verdict"] == truth["verdict"], n
    for k in ("foot", "short" if "short" in d else "wide"):
        assert d[k][0] <= truth[k] <= d[k][1], (n, k, d[k], truth[k])
    seen, joints = np.array(p["ballSeen"]) > 0, np.reshape(p["people"][0]["joints"], (p["n"], 26, 3)) / 1000
    gap = np.stack([np.linalg.norm(joints[:, J[f"wrist_{s}"]] - np.array(p["ball"]), axis=1) for s in "lr"])[:, seen]
    assert gap.min(0).max() < 0.25 and len(set(gap.argmin(0))) == 1, (n, gap.min(0).max())
    rows.append([p["title"], p["verdict"], d, truth, p["errors"]])
for title, verdict, d, truth, errors in rows:
    ball, where = ("short", "to the goal line") if "short" in d else ("wide", "to the pylon")
    known = [f"{size(truth['foot'])} {over(truth['foot'])}", size(truth[ball]), *(f"{errors[k][0]:.1f} cm" for k in ("ball", "joints"))] if truth else ["Not known"] * 4
    row = "| " + " | ".join([title, verdict.capitalize(), f"{about(d['foot'])} {over(sum(d['foot']))}", known[0], f"{about(d[ball])} {where}", *known[1:]]) + " |"
    assert row in readme, f"README.md should say {row}"
for line in (f"in {real['foot_inside']} of {real['runs']} rebuilds, from {-100 * real['foot'][0]:.0f} cm out to {100 * real['foot'][1]:.0f} cm in", f"in {real['in_doubt']} of {real['runs']} rebuilds"):
    assert line in readme, f"README.md should say {line}"

dive = json.loads((root / "web" / "plays" / "pylon-dive.json").read_text())
now = dive["ballAway"][round((dive["zero"] - dive["t"][0]) / 0.5)]
said = f"{100 * now[1]:.0f} cm short to {-100 * now[0]:.0f} cm past the goal line"
assert now[0] < 0 < now[1] and said in site and said in readme, f"the README and the page should say {said}"
#     On the page the ball starts and stays at the runner's hands, its axis is a direction, and it never jumps.
shown, joints = np.array(dive["ballSeen"]) > 0, np.reshape(dive["people"][0]["joints"], (dive["n"], 26, 3)) / 1000
ball = np.array(dive["ball"])[shown]
assert np.linalg.norm(joints[shown][:, [J["wrist_l"], J["wrist_r"]]] - ball[:, None], axis=2).min(1).max() < 0.35
assert np.linalg.norm(np.diff(ball, axis=0), axis=1).max() < 0.25 and np.allclose(np.linalg.norm(np.array(dive["ballAxis"])[shown], axis=1), 1, atol=1e-3)

print("selfcheck OK: triangulation, refinement, calibration, a pass slowed by air, corner calibration from marks, "
      "replay sync, bodies, disturbed rebuilds, the call, following a player, a drawn play through "
      "shot cutting, cameras and ball, loose balls, one-sided views, the page's cameras at both corners, and the numbers in the README and on the page")

"""Asserts the geometry is exact on clean data before we trust it on noisy data. Needs no footage.

    python selfcheck.py
"""
import json
from pathlib import Path
import numpy as np
from replay4d import body, calib, call, corner, drawn, geom, people, split, sync, synthetic, track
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
(when, which, edge), = found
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
assert call.decide([e] * 20)["verdict"] == "no touchdown"
for e, why in (stepping(162, 163), "for a moment"), (stepping(162, 165, 161.5), "well enough"), (stepping(100, 101, 162), "out of sight"):
    assert e["step"][1] == "toe_r" and e["step"][2] > 0 and any(why in d for d in e["doubts"]), e
    assert call.decide([e] * 20)["verdict"] == "undetermined"
assert not stepping(162, 163, skim=-0.05)["doubts"]                                          # a foot skimming over the line
for dark, doubt in (0.8, False), (2, True):                                                  # two frames hide a tap; the time between two pictures is no doubt
    assert bool(stepping(100, 101, 162, dark=dark)["doubts"]) == doubt, dark
import shutil, subprocess                                                                   # the words beside the big call (web/margin.js)
from replay4d import export
from replay4d.export import explain
cases = [("touchdown", [0.05, 0.2], None, 0, "Foot at least 5 cm inside"),
         ("undetermined", [-0.09, 0.26], None, 0, "Foot between 9 cm out and 26 cm in"),
         ("no touchdown", [-0.3, -0.21], None, 0, "Foot at least 21 cm out"),
         ("no touchdown", [0.1, 0.2], [-3, -1.5], 0, "Left hand down 50 ms before the ball"),
         ("undetermined", [0.1, 0.2], [-1.5, 3], 0, "Left hand between 50 ms before and 100 ms after the ball"),
         ("undetermined", [0.1, 0.2], [3, 6], 9, "A step was hidden")]
calls = [explain(dict(verdict=v, runs=64, need=61, touchdown=40, no_touchdown=10, in_doubt=d, main=dict(ball=(0, "pylon", 0), step=(0, "toe_r", 0.1),
                 out=(0, 0, "wrist_l")), spread=dict(foot=foot, margin=ms)), 30) for v, foot, ms, d, _ in cases]
if shutil.which("node"):
    said = subprocess.run(["node", "--input-type=module", "-e", "import { margin } from './web/margin.js'; "
                           f"console.log(JSON.stringify({json.dumps(calls)}.map(margin)))"], capture_output=True, text=True, check=True).stdout
    assert json.loads(said) == [c[-1] for c in cases], said

#    Disturbed rebuilds: the named camera really is left out, and sight lines and clocks move by about what is claimed.
play = dict(shots=shots, timing=timing, t=times, Xb=X[:, :1], Xs=[X], views=[body.Views(shots, seen)],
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
X = np.tile(pose + [0, 1, 1.0], (len(times), 1, 1))
X[:, J["wrist_l"], 1] = -0.3
X[:, J["wrist_l"], 2] = 0.05 + 0.1 * (174 - times)
early, late, name = call.leaves_bounds(times, X, 161)
assert name == "wrist_l" and abs(late - 174) < 0.05 and abs(early - 172.6) < 0.05, (early, late, name)
runs = lambda ball, out, y: [dict(ball=(ball, "pylon", None), out=(out, out + 1, "wrist_l"), step=(165, "toe_l", y), doubts=[])] * 10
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

# 11. The website's version (browser.py, autofield.py, single.py) on its own sample clip, which was filmed from known
#     joints: from a few handles to the camera, the ball, and the runner from one angle. The networks' part is the truth here.
import contextlib
import io
import tempfile
from unittest import mock
import zipfile
import cv2
from replay4d import autofield, single, video
from tools import pack_web, record_sample
root = Path(__file__).parent
with zipfile.ZipFile(pack_web.ZIP) as z:
    assert {n: z.read(n) for n in z.namelist()} == pack_web.sources(), "web/replay4d.zip is old: run python tools/pack_web.py"
shot = next(s for s in json.loads((root / "web/sample/sample.json").read_text()) if s["file"] == "live.mp4")
film = [cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in video.read_all(root / "web/sample/live.mp4")]
truth = record_sample.sample_play()
when = truth["t"][0] + np.arange(truth["n"]) * (truth["t"][1] - truth["t"][0])
true_at = lambda A, t: np.stack([np.interp(t, when, a) for a in np.reshape(A, (truth["n"], -1)).T], 1)
late = np.arange(152, 181, 0.05)                     # the sample must really be the touchdown the page calls
crossed = call.ball_scores(late, true_at(truth["ball"], late), np.ones(len(late), bool))[0]
bodies = true_at(truth["people"][0]["joints"], late).reshape(len(late), 26, 3) / 1000
assert call.leaves_bounds(late, bodies, late[0])[0] > crossed + 2
toes = bodies[late < crossed][:, [J["toe_l"], J["toe_r"], J["small_toe_l"], J["small_toe_r"]]]
assert (toes[..., 2] < 0.05).any() and toes[toes[..., 2] < 0.05][:, 1].min() > 0.9
from replay4d import browser                         # last: it points video.py at pictures in memory
with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
    browser.HOME = Path(folder) / "play"
    browser.reset()
    browser.add_shot("a", [cv2.imencode(".jpg", f)[1].tobytes() for f in film], 1)
    assert browser.cuts([cv2.imencode(".jpg", f)[1].tobytes() for f in film + film[::-1]]), "no shot found"
    start = browser.propose_field("a", shot["fieldFrame"])
    assert start and np.linalg.norm(np.subtract(start["bottom"], shot["marks"]["bottom"])) < 8, start       # px: it finds the pylon by itself
    fit = browser.fit_field("a", shot["fieldFrame"], shot["marks"])
    assert fit["misfit"] < 2 and not fit["weak"] and abs(fit["distance"] - np.linalg.norm([4.5, -12, 4.5])) < 1, fit
    follow = browser.follow_field("a")
    assert (follow["first"], follow["last"]) == (0, len(film) - 1), follow
    path = browser.ball_path("a", shot["ball"])
    frames = np.arange(path["first"], path["first"] + len(path["path"]))
    P = np.array([browser.cameras["a"][f] for f in frames])
    seen_at = lambda X: np.stack([geom.project(p, x)[0] for p, x in zip(P, X)])
    Xb = true_at(truth["ball"], 152 + frames)
    assert np.median(np.linalg.norm(seen_at(Xb[:, None])[:, 0] - path["path"], axis=1)) < 4, "ball"         # px
    X = true_at(truth["people"][0]["joints"], 152 + frames).reshape(len(frames), 26, 3) / 1000
    kp = seen_at(X)
    depth = np.einsum("nk,njk->nj", P[:, 2, :3], X) / np.linalg.norm(P[:, 2, :3], axis=1)[:, None]
    depth = (depth - depth[:, [J["hip_l"], J["hip_r"]]].mean(1, keepdims=True))[:, single.OURS]
    t, Y, seen = single.rebuild(sync.Shot(browser.HOME / "a"), kp, np.full(kp.shape[:2], 0.9), frames, depth, np.zeros(len(frames)), 1)
    gap = np.stack([np.interp(frames, t, y) for y in Y.reshape(len(t), -1).T], 1).reshape(X.shape) - X
    moved = np.median(gap, 1)
    view = X.mean(1) - np.array([-np.linalg.solve(p[:, :3], p[:, 3]) for p in P])
    view /= np.linalg.norm(view, axis=1)[:, None]
    along = (moved * view).sum(1)
    off = [np.median(np.linalg.norm(e, axis=-1)) for e in (gap - moved[:, None], moved - along[:, None] * view, along[:, None])]
    assert off[0] < 0.03 and off[1] < 0.02 and off[2] < 0.12, off       # m: pose, place across the view, distance. One zoomed-in camera is weak on distance

#     What it must refuse: a runner that the cameras do not agree on.
ball_seen, all_seen = np.ones(20), np.full((20, 26), 2)

# A clip the visitor opened and left must not get into the next rebuild, and people standing at the sideline are not drawn.
with tempfile.TemporaryDirectory() as folder, mock.patch.object(browser, "HOME", Path(folder)), mock.patch.object(browser, "one_angle", lambda name, *_: name):
    browser.films.update(left=[], sample=[])
    browser.rates.update(left=1.0, sample=4.0)
    assert browser.rebuild(["sample"], None, None, None) == "sample" and list(browser.films) == ["sample"], "a clip left behind gets into the rebuild"
    browser.films.clear(), browser.rates.clear()
walk = np.linspace(0, 1, 50)[:, None] * [1.0, 0, 0]
assert export.stands(walk, 1) and not export.stands(5 * walk, 1), "a bystander is told from a runner by how far they get"
assert browser.confirmed(all_seen, ball_seen, 2) == 1 and browser.confirmed(all_seen - 1, ball_seen, 2) == 0 == browser.confirmed(all_seen, 0 * ball_seen, 2)
assert browser.confirmed(np.where(np.arange(20)[:, None] < 10, 2, 1) * np.ones((1, 26)), ball_seen, 2) < browser.CONFIRMED
clocks = dict(a=1)
assert body.settle_clocks([1, 2], None, None, clocks, None) is clocks        # two angles cannot also settle the clocks
assert single.turn_around([0, 0, 0, 1, 0, 0, 0]).sum() == 0

print("selfcheck OK: triangulation, refinement, calibration, a pass slowed by air, corner calibration from marks, "
      "replay sync, bodies, disturbed rebuilds, the call, following a player, and a drawn play through "
      "shot cutting, cameras and ball, and the website's version on its sample clip")

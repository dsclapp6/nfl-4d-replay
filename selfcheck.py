"""Asserts the geometry is exact on clean data before we trust it on noisy data. Needs no footage.

    python selfcheck.py
"""
import json
from pathlib import Path
import numpy as np
from replay4d import body, calib, call, corner, geom, sync, synthetic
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
assert rms_gn <= rms_dlt, (rms_gn, rms_dlt)

# 3. Calibration from noiseless field points recovers focal length and camera position exactly.
land = geom.field_landmarks()
for (K, R, t) in cams:
    P = geom.P_of(K, R, t)
    vis = geom.visible(P, land)
    Ke, Re, te, rms = geom.calibrate(land[vis], geom.project(P, land[vis])[0])
    assert abs(Ke[0, 0] - K[0, 0]) < 1e-2 and np.linalg.norm(Re.T @ te - R.T @ t) < 1e-3, (Ke[0, 0], K[0, 0])

# 4. Arc fit + touchdown recovers the true sub-frame contact time and spot from clean samples.
t, Xs, _ = synthetic.throw(65.0, 0.05)
tc, spot = synthetic.touchdown(*synthetic.fit_arc(t, Xs))
assert abs(tc - synthetic.FLIGHT_T) < 1e-9 and np.allclose(spot, [65.0, 0.05], atol=1e-9), (tc, spot)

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

# 6. Sync (sync.py): a live camera and a 6x slow-motion replay of a curved ball path. The grid search
#    must recover the replay's rate and offset from the ball rays alone.


def fake_shot(name, C, tgt, f, frames, ball_at):
    s = object.__new__(sync.Shot)
    K, R, t = geom.look_at(np.array(C, float), np.array(tgt, float), f, SIZE)
    s.name, s.size = name, SIZE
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
spot = call.planted(body.Views(shots, seen), timing, times, J["toe_r"], 162, 170, 0.03)
assert np.linalg.norm(spot - still[:2]) < 0.015, spot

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
runs = lambda ball, out, y: [dict(ball=(ball, "pylon", None), out=(out, out + 1, "wrist_l"), step=(165, "toe_l", y))] * 10
assert call.decide(runs(170, 172, 0.1))["verdict"] == "touchdown"
assert call.decide(runs(170, 172, -0.1))["verdict"] == "no touchdown"
assert call.decide(runs(174, 172, 0.1))["verdict"] == "no touchdown"
assert call.decide(runs(170, 172, 0.1) + runs(170, 172, -0.1))["verdict"] == "undetermined"
assert call.decide(runs(170, 169.5, 0.1))["verdict"] == "undetermined"         # inside the hand's own range
assert call.decide(runs(170, 172, 0.1) + [None] * 2)["verdict"] == "undetermined"       # failed rebuilds count against a call

print("selfcheck OK: triangulation, refinement, calibration, arc fit and touchdown, corner calibration "
      "from clicks, replay sync, bodies, the call")

"""Asserts the geometry is exact on clean data before we trust it on noisy data. Needs no footage.

    python selfcheck.py
"""
import numpy as np
from replay4d import calib, corner, geom, sync, synthetic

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
#    clicks = pylon corners, yard-mark ends at an unknown gap, and 2 clicks on each painted line.
#    Must recover zoom, camera position, the gap, and which (mirror) corner it is.
SIZE = (640, 360)
for mirror in (False, True):
    F = calib.world_flip(mirror)
    K, R, t = geom.look_at(np.array([3.0, -4.0, 11.0]) @ F, np.array([1.2, 0.6, 0.0]) @ F, 900, SIZE)
    P = geom.P_of(K, R, t)
    gap = 0.43
    pts = {}
    for name, kind, d in corner.landmarks():
        if kind == "line":
            X = np.array([d[0] + s * (d[1] - d[0]) for s in (0.3, 2.5)])
        else:
            X = (d + [0, gap, 0] if kind == "gpt" else d)[None]
        uv = geom.project(P, X @ F)[0]
        if geom.visible(P, X @ F, SIZE).all():
            pts[name] = uv.tolist()
    cal, per = calib.solve(dict(video="synthetic", frame=0, size=list(SIZE), points=pts))
    Ce = -np.array(cal["R"]).T @ np.array(cal["t"])
    assert cal["mirror"] == mirror and cal["rms"] < 1e-3, (mirror, cal["rms"])
    assert abs(cal["K"][0][0] - 900) < 0.5 and np.linalg.norm(Ce - (-R.T @ t)) < 1e-3 and abs(cal["gap"] - gap) < 1e-4, \
        (cal["K"][0][0], Ce, cal["gap"])

#    And a long telephoto view (181 m away, 2.7 deg wide) with a pixel of click noise: nearly flat, so
#    many starting guesses slide into a wrong camera. Distance stays loose here (it trades off with zoom).
SEEN = [n for n, *_ in corner.landmarks() if n.startswith(("sideline", "goal line", "5-yd line"))
        or "-yd mark" in n or n.endswith("field side, inbounds corner")]
K, R, t = geom.look_at((24, 177, 31), (1.3, 1.5, 0), 13400, SIZE)
P, rng, pts = geom.P_of(K, R, t), np.random.default_rng(2), {}
for name, kind, d in corner.landmarks():
    if name in SEEN:
        if kind == "line":
            X = d[0] + np.outer(np.linspace(-1, 9, 200), d[1] - d[0])
            uv = geom.project(P, X[geom.visible(P, X, SIZE)])[0]
            uv = uv[[0, len(uv) // 2, -1]]
        else:
            uv = geom.project(P, (d + [0, 0.25, 0] if kind == "gpt" else d)[None])[0]
        pts[name] = (uv + rng.normal(0, 1, uv.shape)).tolist()
cal, _ = calib.solve(dict(video="synthetic telephoto", frame=0, size=list(SIZE), points=pts))
assert not cal["mirror"] and cal["rms"] < 1.5, cal["rms"]
assert np.linalg.norm(calib.centre_of(cal) - [24, 177, 31]) < 20, calib.centre_of(cal)

# 6. Sync (sync.py): a live camera and a 6x slow-motion replay of a curved ball path. The grid search
#    must recover the replay's rate and offset from the ball rays alone, and the joint path must
#    put the plane crossing at the true moment.


def fake_shot(name, C, tgt, f, frames, ball_at):
    s = object.__new__(sync.Shot)
    K, R, t = geom.look_at(np.array(C, float), np.array(tgt, float), f, SIZE)
    s.name, s.cal = name, dict(mirror=False)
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
assert cost < 0.01, cost      # not zero: the ball is interpolated between live frames
fit, _, span = sync.fit_path(*sync.ball_path([live, rep], {"live": (0.0, 1.0), "rep": (c, m)}))
label, t_cross, _ = sync.crossings(fit, span)[0]
assert label == "ball centre" and abs(t_cross - 175) < 0.05, t_cross     # x = 0 at frame 175 by construction

print("selfcheck OK: triangulation, refinement, calibration, arc fit and touchdown, corner calibration "
      "from clicks, replay sync and plane crossing")

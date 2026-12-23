"""Place a close-up camera again, using the runner the other cameras agree on.

    python -m replay4d.place footage/my-play/play.json shot_002

A long lens near the ground sees one pylon and a strip of paint. Both lie at about the same distance, so they say
which way the camera points but hardly how far away it stands: 20 m with one zoom and 150 m with a longer one give
nearly the same picture of the pylon. The runner settles it, because parts of a body at different depths only line up
from the right distance.

The camera keeps one position. Zoom, direction and clock are fitted per frame to three things: the pylon and the marked
paint where the first calibration already put them in the picture, and the joints solved from the other cameras.
When outline.py has run, the middle of the ball is a fourth thing: a point close to the lens that moves past the pylon,
which says from what angle the camera looks. play.json may give the pylon's corners read by hand, under the shot:
"pylon_px": {"frame": f, "corners": {"0" to "7", in the order of BOX: [x, y]}}.
Needs bodies.npz from body.py. Rewrites <shot>.track.npz (the first version is kept as <shot>.track.first.npz) and
the shot's clock in sync.json.
"""
import shutil
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from replay4d import body, calib, corner, geom, sync, video

JOINT_PX = 4.0         # px at 100 px per meter and up: how far a found joint sits from the solved one
BOX_PX = 1.0           # px: how exact the pylon's corners are in the picture
BALL_PX = 1.0          # px: how exactly the middle of the ball can be read
PAINT_PX = 1.5         # px: marking error along the paint
ZOOM = 0.002           # change of zoom per frame, as a share
DISTANCES = 15, 30, 60, 120            # m: starting guesses
BOX = np.array([(x, y, z) for x in (-corner.PYLON, 0) for y in (-corner.PYLON, 0) for z in (0, corner.PYLON_H)], float)


def pylon(play):
    """The pylon's real corners. play.json may give "pylon": [dx, dy, height, width] where it stands a few cm off the rulebook."""
    dx, dy, h, w = play.get("pylon", (0, 0, corner.PYLON_H, corner.PYLON))
    return BOX * [w / corner.PYLON, w / corner.PYLON, h / corner.PYLON_H] + [dx, dy, 0]


def place(shot, first, X, t, clock, seen, box, marks, ball=None, corners=None):
    """shot: sync.Shot; first: its first camera matrices, by the same frames; X: joints from the other cameras;
    seen: (frames, uv, weight) of the joints; marks: {frame: {paint line: pixels}};
    ball: (frames, uv, middles in the world); corners: (frame, (8, 2) px), NaN where hidden. Returns P per camera frame, clock, C."""
    f0, uv0, w0 = seen
    frames = shot.cam_frames
    n = len(frames)
    here = {int(f): i for i, f in enumerate(f0)}
    target = np.array([geom.project(P, BOX)[0] for P in first])
    if corners:                      # read by hand in one frame; from there they move as the first calibration says
        at, seen_at = corners
        target += np.where(np.isfinite(seen_at), seen_at - target[list(frames).index(at)], np.nan)
    lines = {name: d for name, kind, d in corner.landmarks() if kind == "line"}
    middle = box.mean(0)
    C0 = np.median([-np.linalg.solve(P[:, :3], P[:, 3]) for P in first], 0)
    knots = np.linspace(frames[0], frames[-1], 4)
    has = np.array([int(f) in here for f in frames])
    j = np.array([here.get(int(f), 0) for f in frames])
    uv, w = uv0[j], w0[j] * has[:, None]
    scale = np.array([np.ptp(q[np.isfinite(q[:, 1]), 1]) / np.ptp(box[:, 2]) for q in target]) / 100        # px per cm

    fb, ub, Yb = ball if ball else (np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 3)))
    ib = np.array([int(np.flatnonzero(frames == f)[0]) for f in fb], int)

    def cameras(x, base):
        C, z = x[:3], x[7:].reshape(n, 4)
        return np.array([geom.P_of(geom.K_of(np.exp(g), shot.size), R := geom.rotation(r) @ B, -R @ C) for (g, *r), B in zip(z, base)])

    def residuals(x, base):
        P = cameras(x, base)
        live = clock.live(frames) + np.interp(frames, knots, x[3:7])
        k = np.clip((live - t[0]) / body.STEP, 0, len(t) - 1.001)
        i, q = k.astype(int), (k - k.astype(int))[:, None, None]
        Y = (1 - q) * X[i] + q * X[i + 1]
        out = np.zeros((n, body.N * 2 + 16))
        paint = []
        for a in range(n):
            d = geom.project(P[a], Y[a])[0] - uv[a]
            s = JOINT_PX * max(scale[a], 1)
            out[a, :body.N * 2] = (d * np.sqrt(w[a] / (1 + (d ** 2).sum(1) / (2 * s) ** 2))[:, None] / s).ravel()
            out[a, body.N * 2:] = np.nan_to_num((geom.project(P[a], box)[0] - target[a]) / BOX_PX).ravel()
            for name, pix in marks.get(int(frames[a]), {}).items():
                L = np.cross(*(np.c_[lines[name], np.ones(2)] @ P[a].T))
                paint.append((np.c_[pix, np.ones(len(pix))] @ L) / np.hypot(*L[:2]) / PAINT_PX)
        h = np.einsum("mij,mj->mi", P[ib], np.c_[Yb, np.ones(len(Yb))])
        return np.r_[out.ravel(), np.diff(x[7::4]) / ZOOM, x[3:7] / 1.0, np.diff(x[3:7]) / 0.5, *paint, ((h[:, :2] / h[:, 2:] - ub) / BALL_PX).ravel()]

    m, best = body.N * 2 + 16, None
    for D in DISTANCES:
        C = middle + (C0 - middle) * D / np.linalg.norm(C0 - middle)
        C[2] = max(C[2], 0.8)
        base, g = [], []
        for P, q in zip(first, target):
            Q = P[:, :3] / np.linalg.norm(P[2, :3])
            look = np.linalg.solve(Q, [*(np.array(shot.size) / 2), 1])                    # turn so the pylon stays put
            base.append(geom.look_at(C, C0 + look * np.linalg.norm(C0 - middle), 1, shot.size)[1])
            g.append(np.log(sync.focal(P[None], shot.size)[0] / np.linalg.norm(P[2, :3]) * np.linalg.norm(C - middle) / np.linalg.norm(C0 - middle)))
        x = np.r_[C, np.zeros(4), np.c_[g, np.zeros((n, 3))].ravel()]
        rows = len(residuals(x, base))
        S = lil_matrix((rows, len(x)), dtype=int)
        S[:, :7] = 1
        for a in range(n):
            S[m * a:m * a + m, 7 + 4 * a:11 + 4 * a] = 1
            if a < n - 1:
                S[m * n + a, [7 + 4 * a, 11 + 4 * a]] = 1
            if int(frames[a]) in marks:
                S[m * n + n - 1 + 7:, 7 + 4 * a:11 + 4 * a] = 1
        for b, a in enumerate(ib):
            S[rows - 2 * (len(ib) - b):rows - 2 * (len(ib) - b) + 2, 7 + 4 * a:11 + 4 * a] = 1
        fit = least_squares(residuals, x, jac_sparsity=S.tocsr(), args=(base,), max_nfev=40,
                            x_scale=np.r_[1, 1, .3, [.2] * 4, np.tile([.02, .005, .005, .005], n)])
        print(f"  starting {D} m away: ends {np.linalg.norm(fit.x[:3] - middle):.1f} m away, cost {fit.cost:.0f}", flush=True)
        if best is None or fit.cost < best[0]:
            best = fit.cost, fit.x, base
    _, x, base = best
    return cameras(x, base), sync.Clock(knots, clock.live(knots) + x[3:7]), x[:3]


def main(path, name):
    folder, play = Path(path).parent, video.read_play(path)
    shots = sync.load(path)
    shot = next(s for s in shots if s.name == name)
    kept, track = folder / f"{name}.track.first.npz", folder / f"{name}.track.npz"
    if not kept.exists():
        shutil.copy(track, kept)
    first = video.read_arrays(kept)
    F = calib.world_flip(shot.mirror)
    flip = lambda P: np.concatenate([P[:, :, :3] @ F, P[:, :, 3:]], 2)
    timing, d = sync.load_clocks(folder / "sync.json"), video.read_arrays(folder / "bodies.npz")
    seen = {s.name: tuple(d[f"obs0_{s.name}_{k}"] for k in ("f", "uv", "w")) for s in shots if f"obs0_{s.name}_f" in d}
    X = body.solve(body.Views([s for s in shots if s is not shot], seen), timing, d["t"], body.N, True)
    marks = {}
    for c in folder.glob(f"{name}.f*.calib.json"):
        c = video.read_json(c)
        marks[c["frame"]] = {k: np.array(v, float) for k, v in c["points"].items() if len(v) > 1}
    ball = None
    if (folder / "outline.npz").exists():
        o = video.read_arrays(folder / "outline.npz")
        m = o["shot"] == shots.index(shot)
        live = timing[name].live(o["frame"][m])
        ball = o["frame"][m], o["edge"][m].mean(1), np.stack([np.interp(live, o["t"], v) for v in o["ball"].T], 1)
    corners = None
    if hand := play["shots"][name].get("pylon_px"):
        corners = hand["frame"], np.array([hand["corners"].get(str(i), [np.nan] * 2) for i in range(8)], float)
    P, clock, C = place(shot, flip(first["P"]), X, d["t"], timing[name], seen[name], pylon(play), marks, ball, corners)
    if ball:
        off = np.linalg.norm([geom.project(P[shot.cam_frames.tolist().index(f)], Y[None])[0][0] - u for f, u, Y in zip(*ball)], axis=1)
        print(f"{name}: the ball's middle is off by {np.median(off):.1f} px in half of the pictures, at most {off.max():.1f}")
    np.savez(track, **{**first, "P": flip(P)})
    timing[name] = clock
    sync.save_clocks(folder / "sync.json", timing)
    print(f"{name}: camera stands at {C[0]:.1f}, {C[1]:.1f}, {C[2]:.1f} m")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)

"""Stage plays whose true distances are known, film them, and rebuild them from the films alone.

    python tools/stage.py                 everything: about half an hour
    python tools/stage.py close           one play
    python tools/stage.py --film          only the filming
    python tools/stage.py --solve         only the rebuilding, of clips already filmed

Nobody knows the true distances in the real dive, so the README also has staged plays, where they are known. Results go to data/staged-*.json. The motion is the one
measured in the real dive (data/real-dive.json), tidied up: bones keep their length, a planted foot stays where it is,
the ball stays in the hand and the runner comes to rest. Each play puts it somewhere else on the field, and three pretend
cameras film it: one live, two in slow motion. The rebuild gets what it would get from real footage, which is the clips
and a person's marks on the field and the ball, each off by MARK_PX or so. The truth is only used afterwards, to
measure the error.
"""
import functools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from replay4d import body, calib, call, corner, geom  # noqa: E402
from replay4d.people import J, JOINTS  # noqa: E402

SOURCE = ROOT / "data" / "real-dive.json"
START, END, FINE = 151.0, 190.0, 0.25               # live frames staged, and the time between two poses
RESTS = 178.0                                       # from here on the runner slides to a stop
SLIDE = 8.0                                         # live frames that takes
FEET = {"l": (151.0, 157.5), "r": (160.5, 166.5)}   # when each foot is down in the real dive
GRIP = 0.155                                        # m from the wrist to the middle of the ball
G = 9.81
# How high each joint sits when that part of the body lies on the ground.
LOW = dict(wrist=.06, elbow=.07, knee=.08, ankle=.08, toe=.03, small_toe=.03, heel=.04, hip=.13, shoulder=.14, pelvis=.13, neck=.15,
           head_top=.12, nose=.12, eye=.12, ear=.12)
GROUND = np.array([LOW[n[:-2] if n[-2:] in ("_l", "_r") else n] for n in JOINTS])


def settle(X, links, length, pins):
    """Move joints as little as possible until every bone has its length, nothing is underground and planted feet
    are where they were planted. pins: [(joint, strength over time, target (n, 3))]."""
    X = X.copy()
    for _ in range(150):
        for a, b, k in links:
            d = X[:, a] - X[:, b]
            far = np.linalg.norm(d, axis=1, keepdims=True)
            fix = 0.5 * d * (1 - length[k] / np.maximum(far, 1e-6))
            X[:, a] -= fix
            X[:, b] += fix
        X[:, :, 2] = np.maximum(X[:, :, 2], GROUND)
        for j, w, spot in pins:
            X[:, j] += w[:, None] * (spot - X[:, j])
    return X


def tidy(person, t, T, feet=()):
    """One measured person as someone who could have moved like that, at times T."""
    n = len(t)
    X, seen = np.reshape(person["joints"], (n, 26, 3)) / 1000, np.reshape(person["seen"], (n, 26))
    links, length = body.bones()
    for k in range(len(length)):
        d = [np.linalg.norm(X[:, a] - X[:, b], axis=1)[(np.minimum(seen[:, a], seen[:, b]) > 1)] for a, b, q in links if q == k]
        length[k] = np.median(np.concatenate(d))
    X = savgol_filter(X, 9, 3, axis=0)
    slow = np.where(T <= RESTS, T, RESTS + SLIDE / 2 * (1 - (1 - np.clip((T - RESTS) / SLIDE, 0, 1)) ** 2)) if feet else T
    Y = CubicSpline(t, X)(slow)
    if feet:                                         # what is still in the air when the slide begins falls
        Y[:, :, 2] -= 0.5 * G * (np.maximum(T - RESTS, 0) / 30)[:, None] ** 2
    pins = []
    for side, (a, b) in feet:
        w = np.clip(np.minimum(T - a + 2, b + 2 - T) / 2, 0, 1)
        for name in ("toe", "small_toe"):
            j = J[f"{name}_{side}"]
            spot = np.r_[np.median(X[(t >= a) & (t <= b), j, :2], 0), LOW[name]]
            pins.append((j, w, np.tile(spot, (len(T), 1))))
    Y = settle(Y, links, length, pins)
    return settle(savgol_filter(Y, 9, 3, axis=0), links, length, pins)


@functools.cache
def motion():
    """The runner, the ball and the defender of the real dive, tidied: T, (n, 26, 3), (n, 3), (n, 26, 3)."""
    play = json.loads(SOURCE.read_text())
    t = play["t"][0] + np.arange(play["n"]) * (play["t"][1] - play["t"][0])
    T = np.arange(START, END + FINE / 2, FINE)
    X, D = tidy(play["people"][0], t, T, FEET.items()), tidy(play["people"][1], t, T)
    wrist, elbow = X[:, J["wrist_r"]], X[:, J["elbow_r"]]
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    real = np.stack([np.interp(T, t, b) for b in np.array(play["ball"]).T], 1)
    arm = unit(wrist - elbow)
    held = np.clip(np.minimum((T - 157) / 4, (178 - T) / 3), 0, 1)[:, None]      # when the real ball was measured well
    way = unit(savgol_filter((1 - held) * arm + held * unit(real - wrist), 17, 2, axis=0))
    B = wrist + GRIP * way
    B[:, 2] = np.maximum(B[:, 2], call.BALL[0])
    return T, X, B, D


# ---- the plays -----------------------------------------------------------------------------------

SIZE, FPS = (960, 540), 30
MARK_PX = 1.0                                       # px: how far off a careful person's marks are, typically
SHUTTER = 0.4                                       # share of a film frame that the shutter is open
KEY = 165.0                                         # live frame on which the field is marked: the pylon still stands
# turn, shift: where the measured dive is put, in degrees around the pylon and in meters into the field.
# cameras: position, focal length in px, film frames per live frame, color balance. The first is the live one.
PLAYS = {
    "close": dict(title="Reach close to the pylon", side=1, turn=0, shift=0.20, offset=(0.04, 0.19), seed=3,
                  colors=dict(jersey="#e2dfd6", helmet="#23493f", number="#23493f", pants="#23493f", sock="#e2dfd6"),
                  cameras=dict(sideline=((4.5, -14.5, 4.6), 2000, 1.0, (1.02, 1, 0.98)),
                               endzone=((-8.8, 3.0, 2.8), 1550, 4.0, (0.97, 1, 1.04)),
                               goalline=((-2.6, -8.0, 2.0), 1300, 4.3, (1.04, 1, 0.96)))),
    "inbounds": dict(title="Reach well inside the pylon", side=1, turn=8, shift=0.30, offset=(0.03, 0.20), seed=1,
                     colors=dict(jersey="#1d4a94", helmet="#1d4a94", number="#f2f3f4", pants="#c9ccd0", sock="#e6e7e8"),
                     cameras=dict(sideline=((5.5, -15.0, 5.0), 2100, 1.0, (1, 1, 1)),
                                  endzone=((-8.5, 3.5, 2.6), 1500, 4.0, (0.96, 1, 1.05)),
                                  goalline=((-3.0, -8.5, 2.2), 1350, 4.4, (1.05, 1, 0.95)))),
    "stepped-out": dict(title="Foot down near the sideline", side=-1, turn=-7, shift=0.0, offset=(-0.05, 0.22), seed=2,
                        colors=dict(jersey="#e9e9e6", helmet="#7a1f2b", number="#7a1f2b", pants="#7a1f2b", sock="#e9e9e6"),
                        cameras=dict(sideline=((3.0, -14.0, 4.2), 1950, 1.0, (1.03, 1, 0.97)),
                                     endzone=((-9.0, 2.5, 3.0), 1600, 3.6, (1, 1, 1)),
                                     goalline=((-2.0, -7.5, 1.9), 1250, 4.2, (0.96, 1, 1.05)))),
}


def put(play):
    """The dive where this play has it, in corner coordinates: T, X (n, 26, 3), ball (n, 3)."""
    T, X, B, _ = motion()
    if play["side"] < 0:                           # seen in a mirror, a left hand is a right hand
        X = X[:, [J[k[:-1] + {"l": "r", "r": "l"}[k[-1]]] if k[-2:] in ("_l", "_r") else J[k] for k in JOINTS]]
    a = np.radians(play["turn"])
    turn = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return T, X @ turn + [0, play["shift"], 0], B @ turn + [0, play["shift"], 0]


def written(play):
    """The truth in the form the website's replay reads."""
    T, X, B = put(play)
    F, n = calib.world_flip(play["side"] < 0), len(T)
    return dict(t=[float(T[0]), float(T[1])], n=n, side=play["side"], offset=list(play["offset"]), colors=play["colors"], ball=(B @ F).round(4).tolist(),
                ballSeen=[4] * n, pylonDown=call.knocked(T, B, np.ones(n, bool), X), clips=[],
                people=[{"role": "carrier", "from": -20, "to": n + 20, "joints": (1000 * X @ F).round(1).ravel().tolist(), "seen": [4] * (26 * n)}])


def stand(play, name, live):
    """Where a camera stands at live moments and what it looks at: it follows the runner a little late, like a person."""
    T, X, B = put(play)
    C, f, *_ = play["cameras"][name]
    middle = savgol_filter(0.6 * X[:, J["pelvis"]] + 0.4 * B, 61, 2, axis=0) * [1, 1, 0.55] + [0, 0, 0.2]
    aim = np.stack([np.interp(np.asarray(live) - 0.6, T, savgol_filter(m, 41, 1)) for m in middle.T], 1)
    return np.asarray(C, float), aim, f


def camera(play, name, live):
    """The true camera matrices in corner coordinates."""
    F, (C, aim, f) = calib.world_flip(play["side"] < 0), stand(play, name, live)
    P = [geom.P_of(*geom.look_at(C @ F, a @ F, f, SIZE)) for a in aim]
    return np.array([np.c_[p[:, :3] @ F, p[:, 3]] for p in P])


def moments(rate):
    """The live moment of every film frame."""
    return np.arange(START + 1, END - 1, 1 / rate)


def shoot(play, folder):
    """Film the play with every camera, and mark each film the way a person would."""
    import cv2
    import imageio_ffmpeg
    from film import film
    from replay4d import drawn
    rng, truth, F = np.random.default_rng(play["seed"]), written(play), calib.world_flip(play["side"] < 0)
    T, X, B = put(play)
    sample = lambda live: ((np.asarray(live) - T[0]) / FINE).tolist()
    drawn.SIZE, drawn.MARK_PX = SIZE, MARK_PX
    folder.mkdir(parents=True, exist_ok=True)
    shots = {}
    for name, (_, f, rate, balance) in play["cameras"].items():
        live, blur = moments(rate), max(1, round(8 * SHUTTER / rate * 2))
        views = lambda t: [((C @ F).tolist(), (a @ F).tolist(), float(2 * np.degrees(np.arctan(SIZE[1] / 2 / f)))) for C, aim, f in [stand(play, name, t)] for a in aim]
        jobs = []
        for a in live:
            open_ = a + (np.arange(blur) + 0.5) / blur * SHUTTER / rate - SHUTTER / rate / 2
            jobs.append(dict(at=sample(open_), views=views(open_)))
        key = int(np.argmin(np.abs(live - KEY)))
        tries = np.unique(np.linspace(0, len(live) - 1, min(len(live), 14)).round().astype(int))
        jobs += [dict(at=sample(live[[k]]), views=views(live[[k]]), bare=bare) for k in tries for bare in (False, True)]     # with and without the ball: is it in sight?
        pictures = film(truth, jobs, SIZE)
        out = imageio_ffmpeg.write_frames(str(folder / f"{name}.mp4"), SIZE, fps=FPS, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=2,
                                          output_params=["-crf", "19", "-g", "10", "-threads", "4", "-movflags", "+faststart"])
        out.send(None)
        for _ in live:
            img = cv2.GaussianBlur(next(pictures).astype(np.float32), (0, 0), 0.5) * balance + rng.normal(0, 2.0, (*SIZE[::-1], 1)) + rng.normal(0, 1.2, (*SIZE[::-1], 3))
            out.send(np.clip(img, 0, 255).astype(np.uint8).tobytes())
        out.close()
        P, marks = camera(play, name, live), []
        for k in tries:
            with_, bare = next(pictures).astype(int), next(pictures).astype(int)
            shown = np.abs(with_ - bare).sum(2) > 60
            where = np.stack([np.interp(live[k], T, b) for b in B.T])
            uv, depth = geom.project(P[k], where[None])
            r = f * call.BALL[0] / depth[0]
            v, u = np.nonzero(shown)
            near = np.hypot(u - uv[0, 0], v - uv[0, 1]) < 1.7 * r
            if near.sum() > 0.6 * np.pi * r * r and (np.abs(uv[0] - np.array(SIZE) / 2) < np.array(SIZE) / 2 - 3 * r).all():
                marks.append([int(k), *(uv[0] + rng.normal(0, MARK_PX, 2)).round(1).tolist()])
        size = int(round(0.95 * f * call.BALL[0] / np.median([geom.project(P[k], np.stack([np.interp(live[k], T, b) for b in B.T])[None])[1][0] for k, *_ in marks])))
        shots[name] = dict(ball=marks, ball_half=[size, size])
        points = drawn.marks(P[key], np.array(play["offset"]), rng, lambda uv: uv)
        (folder / f"{name}.f{key}.clicks.json").write_text(json.dumps(dict(video=str(folder / f"{name}.mp4"), frame=key, size=SIZE, points=points)))
        print(f"{name}: {len(live)} frames, field marked on {key} with {len(points)} marks, ball marked in {len(marks)} frames, {size} px", flush=True)
    (folder / "play.json").write_text(json.dumps(dict(title=folder.name, shots=shots)))


def truth(play):
    """What really happened, by the same rules as call.py: the verdict and the distances the page shows, in meters."""
    T, X, B = put(play)
    hit, _, at = call.ball_scores(T, B, np.ones(len(T), bool))
    steps = []
    for side in "lr":
        toe = X[:, J[f"toe_{side}"]]
        slow = np.linalg.norm(np.gradient(toe[:, :2], T, axis=0), axis=1) < 0.06
        for a, b in call.stretches((toe[:, 2] < 0.12) & slow & (T < hit) & (T >= START + 1)):
            if T[b] - T[a] >= call.SHORTEST_STEP:
                steps.append((float(X[a:b + 1][:, [J[f"toe_{side}"], J[f"small_toe_{side}"]], 1].mean(0).min() - call.SHOE), float(T[a])))
    foot, down = min(steps)
    out = call.leaves_bounds(T, X, max(s[1] for s in steps) + call.SHORTEST_STEP)
    return dict(verdict="touchdown" if foot > 0 and (out is None or hit < out[0]) else "no touchdown", foot=foot, hit=hit - START - 1,
                wide=max(0.0, float(call.pylon_gap(np.array([at]))[0])), short=float(np.interp(down, T, B[:, 0]) - call.BALL[0]))


def errors(play, out):
    """How far the rebuild is from the truth, in cm, where two or more cameras saw the thing: [typical, 95 in 100 below]."""
    T, X, B = put(play)
    F = calib.world_flip(play["side"] < 0)
    t = START + 1 + out["t"][0] + np.arange(out["n"]) * (out["t"][1] - out["t"][0])       # the live film starts one frame in
    at = lambda v: np.stack([np.interp(t, T, c) for c in v.reshape(len(T), -1).T], 1).reshape(len(t), *v.shape[1:])
    use = (t >= START + 1) & (t <= END - 1)
    who = out["people"][0]
    miss = dict(ball=np.linalg.norm(np.array(out["ball"]) - at(B @ F), axis=1)[use & (np.array(out["ballSeen"]) > 1)],
                joints=np.linalg.norm(np.reshape(who["joints"], (len(t), 26, 3)) / 1000 - at(X @ F), axis=2)[use[:, None] & (np.reshape(who["seen"], (len(t), 26)) > 1)])
    return {k: np.round(100 * np.percentile(v, [50, 95]), 1).tolist() for k, v in miss.items()}


def publish(name):
    """Save the rebuild with the truth beside it."""
    play, file = PLAYS[name], ROOT / "data" / f"staged-{name}.json"
    out = json.loads((ROOT / "web" / "plays" / file.name).read_text())
    out["clips"] = [c["name"] for c in out["clips"]]
    out |= dict(title=play["title"], colors=play["colors"], truth=truth(play), errors=errors(play, out))
    file.write_text(json.dumps(out, separators=(",", ":")))
    print(name, out["verdict"], out["deciding"], out["truth"], out["errors"], sep="\n  ", flush=True)


if __name__ == "__main__":
    from replay4d import build
    for name in [a for a in sys.argv[1:] if not a.startswith("-")] or list(PLAYS):
        if "--solve" not in sys.argv:
            shoot(PLAYS[name], ROOT / "footage" / f"staged-{name}")
        if "--film" not in sys.argv:
            build.build(ROOT / "footage" / f"staged-{name}" / "play.json")
            publish(name)

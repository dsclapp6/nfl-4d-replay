"""Pretend dives with a known answer, through the same clock, body and call steps as a real play.

    python -m replay4d.dives               # every dive; several minutes each on one core
    python -m replay4d.dives --jobs 4
    python -m replay4d.dives --only 3

A figure plants its last step a known distance from the sideline and dives at the pylon, in some dives with a hand
landing out of bounds first. In the last five it runs in, and the step before is at a known distance too. Four cameras
stand about where the real play's cameras stood, with replays that change speed. Finding joints in a picture is
replaced by the true joints plus the kind of error a network makes: every joint in every camera is off by a steady
amount and jitters on top, 12% are missing, and the far cameras see ball and glove as one blob. So this tests the
clocks, the bodies and the call, but not people.py or the camera fitting.
"""
import argparse
import contextlib
import io
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from replay4d import body, call, geom, sync, video
from replay4d.people import J, JOINTS

# last step's outer edge, cm inside the sideline; whether the free hand lands out of bounds before the ball arrives;
# the same edge of the step before it, for a runner. The others dive from a standing start.
DIVES = [(20, False, None), (20, False, None), (30, False, None), (12, False, None), (-20, False, None), (-20, False, None),
         (-30, False, None), (-12, False, None), (20, True, None), (20, True, None), (30, True, None), (-20, True, None),
         (25, False, -12), (25, False, -20), (20, False, -15), (25, False, 25), (20, False, 25)]
SIZE, FPS, HIT = (640, 360), 30.0, 172.7              # the ball reaches the pylon at live frame 172.7
START, RUN_START, END = 160, 152, 182.5                # live frames filmed: from a standing start, from a run
BIAS, JITTER, MISSING = 0.015, 0.015, 0.12            # joint errors as shares of the body's size in the picture
CAMERA_OFF = 0.03                                     # m: how far off each calibrated camera is at the pylon
# position, focal length, then (shot frames, live frames) of the replay's clock, half the ball's size in px or None
CAMERAS = {"live": ((22.5, 111.9, 27.7), 8500, [0, 100], [0, 100], None),
           "high": ((-57.4, 91.1, 30.3), 8500, [0, 60, 160], [160, 172, 184.5], None),
           "far": ((146.9, 30.5, 2.6), 10500, [0, 100], [158, 183], [8, 8]),
           "low": ((0, -5.0, 2.7), 430, [0, 75, 190], [160, 171.5, 184], [20, 20])}


def figure(early):
    """Joints (26, 3) and ball of a runner facing x, left = y, pelvis at 0, the ball held out in the right hand."""
    at = {k: np.array(v)[[2, 0, 1]] for k, v in json.loads((Path(__file__).parent.parent / "web/assets/body.json").read_text())["joints"].items()}
    at["nose"] = at["head_top"] + [.09, 0, -.12]
    for s, out in (("l", .04), ("r", -.04)):
        at |= {f"eye_{s}": at["head_top"] + [.08, out / 2, -.09], f"ear_{s}": at["head_top"] + [0, 2 * out, -.12],
               f"small_toe_{s}": at[f"toe_{s}"] + [-.04, out, 0], f"heel_{s}": at[f"ankle_{s}"] + [-.05, 0, -.05]}
    upper, lower = (np.linalg.norm(at[a] - at[b]) for a, b in (("shoulder_l", "elbow_l"), ("elbow_l", "wrist_l")))
    unit = lambda *v: np.array(v) / np.linalg.norm(v)
    reach = unit(1, .35, .25) if early else unit(.5, .3, 1)      # once the body is flat, "ahead" points down
    at["elbow_r"] = at["shoulder_r"] + upper * unit(.25, 0, 1)
    at["wrist_r"] = at["elbow_r"] + lower * unit(.15, 0, 1)
    at["elbow_l"] = at["shoulder_l"] + upper * reach
    at["wrist_l"] = at["elbow_l"] + lower * reach
    knee = at["knee_l"].copy()                                   # left shin lifted behind
    for n in ("ankle_l", "toe_l", "small_toe_l", "heel_l"):
        at[n] = knee + np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]) @ (at[n] - knee)
    return np.array([at[k] for k in JOINTS]), at["wrist_r"] + .15 * unit(.15, 0, 1)


class Dive:
    """Where every joint and the ball are at any live frame."""

    def __init__(self, inside, early):
        self.pose, self.held = figure(early)
        self.place = np.zeros(2)
        self.drift = 0.0                                         # m sideways per live frame after the push-off
        shoe = min(-self.pose[J["toe_r"], 1], -self.pose[J["small_toe_r"], 1]) - call.SHOE
        self.place[1] = inside / 100 - shoe
        x, y, _ = self.ball(HIT)[0]
        self.place[0] = call.BALL.mean() - x                     # the ball's surface meets the pylon at HIT
        self.drift = (-0.045 - y) / self.gone(HIT)

    def gone(self, T):
        q = np.maximum(np.asarray(T, float) - 166, 0)            # the foot leaves the ground at 166
        return np.where(q < 4, q * q / 8, q - 2)

    def move(self, T, points):
        T = np.atleast_1d(np.asarray(T, float))
        q = np.maximum(T - 166, 0)
        a = np.clip(q / 7, 0, 1)
        tilt = np.radians(88) * a * a * (3 - 2 * a)
        c, s, o, i = np.cos(tilt), np.sin(tilt), np.zeros(len(T)), np.ones(len(T))
        R = np.stack([-c, o, -s, o, -i, o, -s, o, c], 1).reshape(-1, 3, 3)      # turned to the goal line, then tipped
        z = np.maximum(.03 - self.pose[J["toe_r"], 2] - .35 * q / FPS - 4.905 * (q / FPS) ** 2, .2)
        go = self.gone(T)
        toes = np.einsum("nj,kj->nk", R[:, 2], self.pose[[J["toe_r"], J["small_toe_r"]]])      # the foot never goes underground
        z = z + np.maximum(.03 - z - toes.min(1), 0)
        return np.einsum("nij,kj->nki", R, np.atleast_2d(points)) + np.c_[self.place[0] - .2 * go, self.place[1] + self.drift * go, z][:, None]

    def joints(self, T):
        return self.move(T, self.pose)

    def ball(self, T):
        return self.move(T, self.held)[:, 0]


class Runner(Dive):
    """Runs in with a left step, a flight and a right step, then dives like the others."""
    LEFT, RIGHT = (156.0, 159.5), (163.0, 166.0)                 # live frames each foot is down

    def __init__(self, inside, before):
        self.turn = 0.0                                          # m sideways per live frame while running
        super().__init__(inside, False)
        flat = -self.pose[[J[f"{k}_r"] for k in self.FOOT]] * [1, 1, -1]        # turned to the goal line
        flat -= flat[0]
        self.flat = {"r": flat, "l": flat * [1, -1, 1]}
        self.spot = {}
        for s, (a, b) in (("r", self.RIGHT), ("l", self.LEFT)):
            self.spot[s] = np.r_[self.move((a + b) / 2, self.pose[J["toe_r"]])[0, 0, 0], self.place[1] - self.pose[J["toe_r"], 1], .03]
        self.spot["l"][1] = before / 100 + call.SHOE - min(self.flat["l"][:2, 1])
        under = self.place[1] - self.pose[J["toe_l"], 1]
        self.turn = (self.spot["l"][1] - under) / (166 - sum(self.LEFT) / 2)    # keeps the hips over both feet

    FOOT = "toe", "small_toe", "heel", "ankle"

    def gone(self, T):
        return np.asarray(T, float) - 166

    def move(self, T, points):
        X, left = super().move(T, points), np.maximum(166 - np.atleast_1d(T), 0)
        X[:, :, 1] += ((self.turn + self.drift) * left)[:, None]
        X[:, :, 2] -= .1 * np.clip(1 - (np.atleast_1d(T) - 166) / 3, 0, 1)[:, None]             # knees bent
        return X

    def joints(self, T):
        T = np.atleast_1d(np.asarray(T, float))
        X = super().joints(T)
        front = np.subtract(*self.move(T, [[1, 0, 0], [0, 0, 0]]).transpose(1, 0, 2))           # where knees point
        for s, (a, b) in (("l", self.LEFT), ("r", self.RIGHT)):
            off = np.maximum(np.maximum(a - T, T - b), 0)        # live frames before or after this foot is down
            w = np.clip(1 - off / 2.5, 0, 1)[:, None]
            ids = [J[f"{k}_{s}"] for k in self.FOOT]
            toe = X[:, ids[0]].copy()
            goal = toe + w * (self.spot[s] - toe)
            goal[:, 2] = np.maximum(goal[:, 2], (.03 + .1 * np.minimum(off, 2.2)) * np.clip((168.5 - T) / 2.5, 0, 1))     # swings clear
            own = X[:, ids] - toe[:, None]
            foot = goal[:, None] + own + w[:, :, None] * (self.flat[s] - own)
            hip = X[:, J[f"hip_{s}"]]
            thigh, shin = (np.linalg.norm(self.pose[J[f"{p}_{s}"]] - self.pose[J[f"knee_{s}"]]) for p in ("hip", "ankle"))
            way = foot[:, 3] - hip
            far = np.linalg.norm(way, axis=1, keepdims=True)
            way /= far
            foot[:, 2:] -= (np.maximum(far - .985 * (thigh + shin), 0) * way)[:, None]         # a stretched leg lifts the heel
            far = np.minimum(far, .985 * (thigh + shin))
            along = (thigh ** 2 - shin ** 2 + far ** 2) / (2 * far)
            bend = front.copy()
            bend -= (bend * way).sum(1, keepdims=True) * way
            X[:, ids] = foot
            X[:, J[f"knee_{s}"]] = hip + along * way + bend / np.linalg.norm(bend, axis=1, keepdims=True) * np.sqrt(np.maximum(thigh ** 2 - along ** 2, 0))
        return X


def truth(dive, inside):
    t = np.arange(START, 184, .05)
    ball = call.ball_scores(t, dive.ball(t), np.ones(len(t), bool))[0]
    early, late, _ = call.leaves_bounds(t, dive.joints(t), 167.5)
    return "no touchdown" if inside < 0 or ball > late else "touchdown" if ball < early else "either"


def film(folder, dive, rng, start=START):
    """Write what split, calib, track, ball and people would have left for four shots. Returns {shot: (kp, score)}."""
    seen, shots = {}, {}
    for name, (C, f, frames, live, half) in CAMERAS.items():
        clock = sync.Clock(frames, live)
        F = np.arange(int(np.ceil(clock.frame(start))), int(clock.frame(END)))
        T = clock.live(F)
        C, aim = np.array(C, float), np.array([.6, .1, .55])
        P = geom.P_of(*geom.look_at(C, aim, f, SIZE))
        uv = geom.project(P, dive.joints(T).reshape(-1, 3))[0].reshape(len(F), len(JOINTS), 2)
        size = np.ptp(uv[0], 0).max()
        kp = uv + rng.normal(0, BIAS * size, (1, len(JOINTS), 2)) + rng.normal(0, JITTER * size, uv.shape)
        score = np.where(rng.random(kp.shape[:2]) < MISSING, .1, .8)
        ball = dive.ball(T)
        if half is None:                                         # the blob's middle is behind the ball's
            ahead = dive.ball(T + .5) - dive.ball(T - .5)
            ball = ball - rng.uniform(0, call.GLOVE) * ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6)
        ball = geom.project(P, ball)[0] + rng.normal(0, .006 * size, (len(F), 2))
        off = rng.normal(0, CAMERA_OFF, 2) * f / np.linalg.norm(C - aim)
        P[:2] += off[:, None] * P[2]
        shot, near = F - F[0], (T > 163) & (T < 177)
        np.savez(folder / f"{name}.track.npz", P=np.repeat(P[None], len(F), 0), mirror=False, frames=shot, size=np.array(SIZE), offset=np.zeros(2))
        np.savez(folder / f"{name}.ball.npz", frames=shot[near], uv=ball[near])
        np.savez(folder / f"{name}.people.npz", frame=shot, person=np.zeros(len(F), int), kp=kp, score=score)
        seen[name], shots[name] = (kp, score), dict(ball=[], ball_half=half)
    (folder / "play.json").write_text(json.dumps(dict(title="pretend dive", shots=shots)))
    return seen


class Finder:
    """Stands in for the joint network: a "picture" is just (shot, frame)."""

    def __init__(self, seen):
        self.seen = seen

    def pose(self, picture, *_):
        kp, score = self.seen[picture[0]]
        return kp[picture[1]], score[picture[1]]


def rebuild(i):
    """Everything body.build() finds for dive i, the dive itself and the true answer."""
    inside, early, before = DIVES[i]
    dive, real = Dive(inside, early) if before is None else Runner(inside, before), video.read_all
    start = START if before is None else RUN_START
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        seen = film(Path(folder), dive, np.random.default_rng(i), start)
        video.read_all = lambda p: [(Path(p).stem, k) for k in range(len(seen[Path(p).stem][0]))]
        try:
            sync.main(Path(folder) / "play.json")
            return body.build(Path(folder) / "play.json", Finder(seen)), dive, truth(dive, min(inside, inside if before is None else before))
        finally:
            video.read_all = real


def score(i):
    r, dive, want = rebuild(i)
    start = START if DIVES[i][2] is None else RUN_START          # the live shot's first frame
    t = r["t"] + start
    use = (t > start + 1) & (t < 178)
    off = 100 * np.linalg.norm(r["Xs"][0][use] - dive.joints(t[use]), axis=2)
    with contextlib.redirect_stdout(io.StringIO()):
        out = call.judge(r)
    return i, want, out, np.median(off), np.quantile(off, .95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", type=int, choices=range(len(DIVES)))
    a = ap.parse_args()
    which = range(len(DIVES)) if a.only is None else [a.only]
    count = dict(right=0, wrong=0, undetermined=0)
    print("dive  last step   step before   hand down first   truth          the program says   rebuilds for / against   joints off by")
    with ProcessPoolExecutor(a.jobs) as pool:
        for i, want, out, typical, worst in pool.map(score, which):
            inside, early, before = DIVES[i]
            side = lambda cm: "-" if cm is None else f"{abs(cm)} cm {'in' if cm > 0 else 'out'}"
            verdict = out["verdict"]
            result = "undetermined" if verdict == "undetermined" else "right" if verdict == want else "wrong"
            count[result] += 1
            print(f"{i:3d}   {side(inside):<9}   {side(before):<11}   {'yes' if early else 'no':<15}   {want:<13}  {verdict:<17}"
                  f"  {out.get('touchdown', 0):3d} / {out.get('no_touchdown', 0):<3d} of {out['runs']:<7}     {typical:.1f} cm typical, {worst:.1f} worst 5%", flush=True)
    print(", ".join(f"{n} {k}" for k, n in count.items()))


if __name__ == "__main__":
    main()

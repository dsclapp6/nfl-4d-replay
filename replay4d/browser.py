"""The same pipeline, driven by the website instead of the command line.

web/engine.js loads this package into Pyodide, which is Python running inside the browser, and calls the functions
below. Frames arrive as JPEGs and stay compressed in memory. The networks run in a second worker, reached through
`net`. Results a step leaves for the next one are files in Pyodide's own memory; nothing touches a disk or a server.

What differs from the desktop version: smaller networks, frames 640 px wide, and a field fitted to a few handles
(autofield.py) instead of a dozen exact marks. The ball is marked by hand on a few frames and followed in between.
"""
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from replay4d import autofield, ball, body, calib, call, corner, export, geom, people, single, split, sync, track, video
from replay4d.people import J

FPS = 30               # frames per second the page cuts a video into
HOME = Path("play")
FIELD_OFF = 0.06       # m: a camera from handles is off by about this much near the pylon, twice what careful marks give
ENOUGH_PAINT = 0.6     # autofield's score: cameras placed without a yard mark scored 0.8 and up, a wrong one 0.4
CONFIRMED = 0.75       # share of the ball's moments with most of the player confirmed; good rebuilds had 1.00, bad ones 0.64 or less
LIMBS = list(range(J["shoulder_l"], J["ankle_r"] + 1))
TEXTURE = 8            # px: half width from which the ball has enough texture to be followed by it

films, cameras, handles, balls, rates = {}, {}, {}, {}, {}
video.read_all = lambda path: films[Path(path).stem]
video.fps = lambda path: float(FPS)
call.CAMERA_OFF = FIELD_OFF


class Film:
    """A list of frames that keeps them as JPEGs and unpacks one when asked."""

    def __init__(self, jpegs):
        self.jpegs = list(jpegs)

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, i):
        if not 0 <= i < len(self.jpegs):
            raise IndexError(i)
        return cv2.imdecode(np.frombuffer(self.jpegs[i], np.uint8), cv2.IMREAD_COLOR)


def cuts(jpegs):
    """[[first, last], ...] of every camera shot."""
    return split.find_shots([split.look(f) for f in Film(jpegs)])


def reset():
    for d in (films, cameras, handles, balls, rates):
        d.clear()
    shutil.rmtree(HOME, ignore_errors=True)
    HOME.mkdir()


def add_shot(name, jpegs, rate=1.0):
    """rate: how many times slower than life it plays. With several shots only the fastest one's matters: the others are
    timed against it."""
    films[name], rates[name] = Film(jpegs), float(rate)


def drop_shot(name):
    for d in (films, cameras, handles, balls, rates):
        d.pop(name, None)


def propose_field(name, i):
    found = autofield.propose(films[name][i])
    return None if found is None else {k: np.asarray(v, float).tolist() for k, v in found[1].items()}


def drawing(P, mirror, size):
    """The field's lines as they fall on the picture: polylines in px."""
    out = []
    for p, q in corner.segments():
        X = np.linspace(p, q, 40) @ calib.world_flip(mirror)
        uv, ok = geom.project(P, X)[0], geom.visible(P, X, size)
        if ok.sum() > 1:
            out.append(np.round(uv[ok], 1).tolist())
    return out


def as_marks(P, mirror, size):
    """A finished camera written as click.py's marks, so that following it from frame to frame works as on the desktop."""
    out, F = {}, calib.world_flip(mirror)
    for name, kind, d in corner.landmarks():
        X = np.atleast_2d(d).astype(float)
        if kind.endswith("line"):
            X = X[0] + np.linspace(-6, 8, 60)[:, None] * (X[1] - X[0])
        X = (X + ([*corner.OFFSET0, 0] if kind.startswith("g") else 0)) @ F
        uv = geom.project(P, X)[0][geom.visible(P, X, size)]
        if len(uv) >= (2 if kind.endswith("line") else 1):
            out[name] = uv[[0, -1]].tolist() if kind.endswith("line") else uv.tolist()
    return out


def fit_field(name, i, marks):
    """Fit the field to the handles on frame i. Returns what to draw, how far (px) the handles are from it, and
    whether it is weak: without a yard mark or enough paint, a near camera and a far one look alike."""
    img = films[name][i]
    size = img.shape[1::-1]
    found = autofield.place(img, marks)
    if not found:
        return None
    score, misfit, mirror, x = found[0]
    P = calib.camera(x, size)
    handles[name] = dict(video=f"{name}.mp4", frame=i, size=list(size), points=as_marks(P, mirror, size), mirror=mirror,
                         K=geom.K_of(x[0], size).tolist(), R=geom.rotation(x[1:4]).tolist(), t=x[4:7].tolist(), offset=list(corner.OFFSET0))
    return dict(lines=drawing(P, mirror, size), misfit=misfit, mirror=bool(mirror), weak="yard" not in marks and score < ENOUGH_PAINT, distance=float(np.linalg.norm(x[4:7])))


def follow_field(name):
    """Carry the camera through the shot. Returns the first and last frame it holds for, and the field in each."""
    cal = handles[name]
    idx, P, px = track.track([cal])
    np.savez(HOME / f"{name}.track.npz", frames=idx, P=P, paint_px=px, mirror=cal["mirror"], size=cal["size"], offset=cal["offset"])
    cameras[name] = dict(zip(idx.tolist(), P))
    known = px[np.isfinite(px)]
    return dict(first=int(idx[0]), last=int(idx[-1]), paint=float(np.median(known)) if len(known) else None,
                lines=[drawing(p, cal["mirror"], cal["size"]) for p in P])


def ball_path(name, marks):
    """The ball in every frame between the first and last mark. marks: {frame: [u, v]}.

    Between marks it moves smoothly past the pylon, not past the picture, which pans. Where it is large enough its own
    texture refines that."""
    cams, mirror = cameras[name], handles[name]["mirror"]
    marks = {int(f): np.array(uv, float) for f, uv in marks.items() if int(f) in cams}
    if not marks:
        raise SystemExit("mark the ball on a frame where the field is drawn")
    keys = sorted(marks)
    frames = np.array([f for f in range(keys[0], keys[-1] + 1) if f in cams])
    foot = np.array([[-corner.PYLON / 2, -corner.PYLON / 2, 0]]) @ calib.world_flip(mirror)
    P = np.array([cams[f] for f in frames])
    q = P @ np.append(foot, 1)
    at, scale = q[:, :2] / q[:, 2:], sync.focal(P, handles[name]["size"]) / q[:, 2]
    k = np.searchsorted(frames, keys)
    rel = (np.array([marks[f] for f in keys]) - at[k]) / scale[k, None]
    path = at + scale[:, None] * (PchipInterpolator(keys, rel)(frames) if len(keys) > 1 else rel)
    half = np.round(np.array([0.13, 0.10]) * np.median(scale)).astype(int).clip(3, 40)
    F = films[name]
    h, w = F[0].shape[:2]
    inside = all((m >= half + 1).all() and (m < [w, h] - half - 1).all() for m in marks.values())
    if half[1] >= TEXTURE and len(keys) > 1 and inside:
        seen, _ = ball.track(F, marks, half.tolist())
        for n, f in enumerate(frames):
            if f in seen and np.linalg.norm(seen[f] - path[n]) < 1.5 * half[0]:
                path[n] = seen[f]
    balls[name] = dict(frames=frames, uv=path)
    np.savez(HOME / f"{name}.ball.npz", frames=frames, uv=path)
    return dict(first=int(frames[0]), path=np.round(path, 1).tolist(), half=half.tolist())


class Near(people.Finder):
    """A finder that only starts following people who are within reach of the ball."""
    spot = last = None

    def boxes(self, img):
        d = super().boxes(img)
        if self.spot is None or not len(d):
            return d
        gap = np.linalg.norm(np.maximum(np.maximum(d[:, :2] - self.spot, self.spot - d[:, 2:4]), 0), axis=1)
        near = np.argsort(gap)[:2]
        return d[near[gap[near] < 0.3 * np.ptp(d[near][:, [1, 3]], axis=1)]]

    def pose(self, *a):
        self.last = super().pose(*a)
        return self.last


def find_carrier(name, finder, report):
    """Joints of whoever is at the ball, followed forward and backward from the first mark."""
    F, (frames, uv) = films[name], balls[name].values()
    start, total, done = int(frames[0]), len(F), 0

    def play(order):
        nonlocal done
        for f in order:
            finder.spot = uv[np.clip(f - start, 0, len(uv) - 1)]
            img = F[f]
            yield img
            done += 1
            if finder.last is not None:
                report(f, min(1, done / total), finder.last[0].ravel().tolist(), finder.last[1].tolist())

    ahead = people.follow(finder, play(range(start, total)), start)
    back = [(2 * start - i, p, kp, s) for i, p, kp, s in people.follow(finder, play(range(start, -1, -1)), start)]
    same = {}                                        # the same person has another number in the backward pass
    for f, p, kp, _ in back:
        if f == start:
            twin = min((r for r in ahead if r[0] == start), key=lambda r: np.linalg.norm(r[2] - kp), default=None)
            same[p] = twin[1] if twin else 100 + p
    rows = ahead + [(f, same.get(p, 100 + p), kp, s) for f, p, kp, s in back if f != start]
    if not rows:
        raise SystemExit("nobody is found near the ball; the player may be too small, blurred or hidden in this shot")
    f, pid, kp, score = map(np.array, zip(*rows))
    np.savez(HOME / f"{name}.people.npz", frame=f, person=pid, kp=kp, score=score)
    s = sync.Shot(HOME / name)
    got = body.carrier_rows(s, dict(frame=f, person=pid, kp=kp, score=score))
    if len(got) < 8:
        raise SystemExit("no player has a hand near the marked ball; check the ball marks")
    return [[int(i), np.round(kp[r], 1).ravel().tolist(), np.round(score[r], 2).tolist()] for i, r in sorted(got.items())]


def rebuild(names, finder, depth_net, report):
    for n in set(films) - set(names):                # clips the visitor opened and left
        drop_shot(n)
    names = sorted(names, key=rates.get)             # the one closest to live speed sets the clock
    play = dict(title="Your clip", shots={n: dict(ball=[[0, 0, 0]], ball_half=[1, 1]) for n in names})      # ball_half: it was the ball itself that was marked
    (HOME / "play.json").write_text(json.dumps(play))
    return one_angle(names[0], depth_net, report) if len(names) == 1 else several(finder, rates[names[0]])


def confirmed(seen, ball_seen, views):
    """Share of the ball's moments in which at least `views` cameras agree with most of the carrier's limbs."""
    moments = seen[ball_seen > 0][:, LIMBS] >= views
    return float((moments.mean(1) > 0.5).mean()) if len(moments) else 0.0


def several(finder, rate):
    path = HOME / "play.json"
    print("Lining up the replays in time")
    timing = sync.find_timing(sync.load(path))
    sync.save_clocks(HOME / "sync.json", {k: sync.Clock.steady(c, m * rate) for k, (c, m) in timing.items()})
    print("Rebuilding the players from all angles")
    finder.spot = None
    r = body.build(path, finder)
    count = lambda v, X: body.count_seen(v, r["timing"], r["t"], X)
    ball_seen, seens = count(r["ball"], r["Xb"])[:, 0], [count(v, X) for v, X in zip(r["views"], r["Xs"])]
    if confirmed(seens[0], ball_seen, 2) < CONFIRMED:
        raise SystemExit("the angles do not agree with each other. Check that every shot shows the same dive and that the drawn "
                         "field sits on the paint in each, or rebuild from your clearest angle alone")
    print("Checking the call")
    return export.describe(r, call.judge(r), ball_seen, seens, FPS)


def one_angle(name, depth_net, report):
    """An approximate replay. It never makes a call: one camera cannot tell how far away the ball is."""
    s, d = sync.Shot(HOME / name), video.read_arrays(HOME / f"{name}.people.npz")
    rows = body.carrier_rows(s, d)
    frames = np.array(sorted(f for f in rows if s.camera(f)[1]))
    frames = frames[(frames >= s.frames[0] - 45 * rates[name]) & (frames <= s.frames[-1] + 25 * rates[name])]
    if len(frames) < 8:
        raise SystemExit("the player and the field are only known together in a few frames; try marking another frame")
    i = [rows[f] for f in frames]
    kp, score, depths = d["kp"][i], d["score"][i], []
    print("Guessing how far away each joint is")
    for n, f in enumerate(frames):
        depths.append(single.guess_depth(depth_net, films[name][f], kp[n], score[n]))
        report(int(f), (n + 1) / len(frames), kp[n].ravel().tolist(), score[n].tolist())
    z, flips = zip(*depths)
    print("Rebuilding the player")
    t, X, seen = single.rebuild(s, kp, score, frames, np.array(z), flips, rates[name])
    clock = sync.Clock.steady(0, rates[name])
    B, ok = single.ball_at_hand(s, t, X, clock, s.frames, s.uv)
    if confirmed(seen, ok.astype(int), 1) < CONFIRMED:
        raise SystemExit("the player cannot be followed through the dive, usually because someone else is in the way. "
                         "An angle where the whole body stays in view would work")
    r = dict(shots=[s], timing={name: clock}, t=t, Xb=B[:, None], Xs=[X])
    out = export.describe(r, dict(verdict="undetermined", reason=""), ok.astype(int), [seen], FPS)
    at = call.reaches(t, B, ok).get("plane")
    out.update(angles=1, pylonHit=None, call=dict(
        title="Approximate replay", confidence="One camera angle, so no call.",
        reasons=["Where things are across the picture is measured. How far away they are is guessed from the player's size, pose and feet.",
                 "Positions can easily be 20 cm or more off, which is wider than the margin of most close calls."],
        limits="Add a second angle of the same dive to measure depth and get a call."))
    out["zero"] = at if at is not None else float(t[np.argmin(np.linalg.norm(B, axis=1))])
    if at is not None:
        out["events"] = [dict(t=at, label="Near the goal line")]
    return out

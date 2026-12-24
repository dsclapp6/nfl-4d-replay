"""Write what the website shows: web/plays/<name>.json, and the clips themselves in web/clips/.

    python -m replay4d.export footage/my-play/play.json

The numbers are positions over time, who saw what, the cameras and the call. Git ignores all of it except the play on the
published page, because footage usually belongs to somebody else.
x runs downfield from the goal line, y across the field from the sideline and z up. `side` is 1 when the field lies on the
y > 0 side of that sideline and -1 when it lies on the other, as at the opposite corner of the end zone. The solving and
the call treat both corners alike, so the flip happens here, once, for everything that has a place.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
from replay4d import calib, call, outline, video
from replay4d.body import STEP, in_view
from replay4d.people import J

PLAYS = Path(__file__).resolve().parent.parent / "web" / "plays"
PARTS = {"toe": "foot", "heel": "foot", "wrist": "hand", "elbow": "elbow", "knee": "knee", "hip": "hip", "shoulder": "shoulder", "head": "head"}
RUNUP = 8.0            # live frames a clip starts before the ball was fitted
HIDDEN = 4.0           # live frames between two marked pictures of the ball after which it counts as out of sight in between
TITLES = {"touchdown": "Touchdown", "no touchdown": "No touchdown", "undetermined": "Undetermined", "in bounds": "In bounds", "out of bounds": "Out of bounds"}


def part(joint):
    return {"l": "left ", "r": "right "}.get(joint[-1] if joint[-2:] in ("_l", "_r") else "", "") + PARTS[joint.split("_")[0]]


def cm(a, b):
    return f"{100 * a:.0f} to {100 * b:.0f} cm"


def explain(c, fps):
    """The call in words, from call.json."""
    if "main" not in c:
        return dict(title=TITLES[c["verdict"]], confidence=c["reason"], reasons=[], limits="")
    e, s, n = c["main"], c["spread"], c["runs"]
    ball, how, _ = e["ball"]
    lean = "touchdown" if c["touchdown"] >= c["no_touchdown"] else "no touchdown"
    confidence = f"{c[lean.replace(' ', '_')]} of {n} rebuilds, each with disturbed inputs, say {lean}. A call needs {c['need']}."
    reasons = [{"pylon": "The ball touches the pylon, which counts as reaching the end zone.",
                "plane": "The ball crosses the goal-line plane inbounds."}[how]]
    if e["step"]:
        lo, hi = s["foot"] or [e["step"][2]] * 2
        which = f"Nearest step to the sideline, {part(e['step'][1])}"
        reasons.append(f"{which}: its outer edge is {cm(lo, hi)} inside." if lo > 0 else
                       f"{which}: {cm(-hi, -lo)} out of bounds." if hi < 0 else
                       f"{which}: between {-100 * lo:.0f} cm out and {100 * hi:.0f} cm in.")
    else:
        reasons.append("No step before the dive can be made out, so nothing shows whether the feet were inbounds.")
    if c["in_doubt"]:
        reasons.append(f"In {c['in_doubt']} of {n} rebuilds a foot near the sideline could not be judged for a moment. Those cannot count for a touchdown.")
    if e["out"] and s["margin"]:
        lo, hi = (1000 * x / fps for x in s["margin"])
        first = f"The {part(e['out'][2])} is the first thing to land out of bounds"
        reasons.append(f"{first}, {lo:.0f} to {hi:.0f} ms after the ball got there." if lo > 0 else
                       f"{first}, between {-lo:.0f} ms before and {hi:.0f} ms after the ball got there.")
    elif not e["out"]:
        reasons.append("Nothing of the carrier lands out of bounds while the cameras can see it.")
    return dict(title=TITLES[c["verdict"]], confidence=confidence, reasons=reasons,
                limits="This covers only the part of the run the cameras saw: the ball, every step in view and the first "
                       "out-of-bounds touch. It does not judge whether the ball was held firmly, or any foul.")


def stands(hips, seconds):
    """Officials, camera crews and staff stand along the sideline, and the only figure there is to draw is a player."""
    return np.linalg.norm(hips[-1, :2] - hips[0, :2]) < 2 * seconds


def clip(s, clock, span, F, rect=None):
    """One camera: the frames of its clip between two live moments, the live moment of each, and the matrix that
    turns meters on the field into pixels. rect: the piece of the picture that is shown, [left, top, width, height]."""
    x, y, w, h = rect or (0, 0, *s.size)
    live = clock.live(s.cam_frames)
    use = np.flatnonzero((live >= span[0]) & (live <= span[1]))
    P = s.camera(s.cam_frames[use])[0] @ np.block([[F, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    P = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ P / np.linalg.norm(P[:, 2:, :3], axis=2, keepdims=True)
    return dict(name=s.name, fps=video.fps(s.video), size=[int(w), int(h)], first=int(s.cam_frames[use[0]]), live=np.round(live[use], 4).tolist(),
                P=[[[float(f"{v:.7g}") for v in row] for row in m] for m in P])


def deciding(c):
    """The moment the call hangs on, and the distances then in meters, each as [least, most] over the rebuilds: `wide` from
    the ball to the pylon as it reaches the end zone, or `short` from the ball to the goal line as the foot comes down.
    `shoe` names the foot when the call stays open because of where it landed."""
    e, s = c["main"], c["spread"]
    on_ball = c["verdict"] == "touchdown" or not e["step"] or (c["verdict"] == "no touchdown" and s["foot"][0] > 0)
    out = dict(t=e["ball"][0], wide=s["wide"]) if on_ball else dict(t=sum(e["step"][3:]) / 2, short=s["short"])
    if c["verdict"] == "undetermined" and e["step"]:
        out["shoe"] = e["step"][1]
    return out | dict(foot=s["foot"], inside=c["foot_inside"], doubt=c["in_doubt"], yes=c["touchdown"], no=c["no_touchdown"], runs=c["runs"], need=c["need"])


def describe(r, c, ball_seen, seens, fps, keep=(), rects={}, span=None):
    """The play as the replay wants it. keep: people to show even if they only stand there. rects: the piece of each clip to show, and
    span: from when to when; without them, everything. ball_seen, seens: how many cameras saw the ball and each person's joints."""
    t, B, F = r["t"], r["Xb"][:, 0], calib.world_flip(r["shots"][0].mirror)
    e = c.get("main") or {}
    zero = e["ball"][0] if e else float(t[len(t) // 2])
    events = []
    if e:
        if e["step"]:
            events.append(dict(t=sum(e["step"][3:]) / 2, label="Closest step"))
        events.append(dict(t=zero, label={"pylon": "Ball hits pylon", "plane": "Ball crosses"}[e["ball"][1]]))
        if e["out"]:
            events.append(dict(t=e["out"][0], label="Out"))
    people = []
    for i, (X, seen) in enumerate(zip(r["Xs"], seens)):
        there = np.flatnonzero(seen[:, [J["hip_l"], J["hip_r"], J["shoulder_l"], J["shoulder_r"]]].max(1) > 0)
        if i and i not in keep and stands(X[there][:, J["pelvis"]], np.ptp(t[there]) / fps):
            continue
        people.append(dict(name="Ball carrier" if i == 0 else f"Player {len(people) + 1}", role="carrier" if i == 0 else "other", solved=i,
                           **{"from": int(there[0]), "to": int(there[-1])},
                           joints=np.round(1000 * X @ F).astype(int).ravel().tolist(), seen=seen.ravel().tolist()))
    clips = [clip(s, r["timing"][s.name], span or (t[0], t[-1]), F, rects.get(s.name)) for s in r["shots"]]
    for s, one in zip(r["shots"], clips):                                       # per person and picture, one bit for each joint this camera saw
        one["sees"] = [(in_view(s, r["views"][p["solved"]], r["timing"], t, r["Xs"][p["solved"]], one["live"]) @ (1 << np.arange(len(J)))).tolist() for p in people]
    return dict(t=[float(t[0]), float(t[0] + STEP)], n=len(t), zero=zero, fps=fps, side=int(F[1, 1]), offset=np.round(r["shots"][0].offset, 4).tolist(),
                ball=np.round(B @ F, 3).tolist(), ballSeen=ball_seen.tolist(), pylonDown=call.knocked(t, B, ball_seen > 0, r["Xs"][0]),
                events=events, verdict=c["verdict"], call=explain(c, fps), deciding=deciding(c) if e else None, people=people, clips=clips)


def outlined(r, folder, play, o):
    """The play with the ball as outline.py or oneway.py fitted it: its place, the way it points, how far it may be off along
    the ground, and the distances that go with that. Where the outline was not fitted, the older path. Also returns the
    ball's middle, its long axis and at which moments they were fitted, as the solver has them."""
    F, t, d = calib.world_flip(r["shots"][0].mirror), r["t"], video.read_arrays(folder / "bodies.npz")
    last = float(o["until"]) if "until" in o else max(r["timing"][s.name].live(o["frame"][o["shot"] == i]).max(initial=0) for i, s in enumerate(r["shots"]))
    fitted = (t >= o["t"][1]) & (t <= last)                                    # up to the last picture that shows any of the ball's edge
    known = d["ball_seen"][np.flatnonzero(fitted)[0]] > 1                      # one camera alone says nothing about how far away the ball was
    into = np.clip((t - o["t"][1]) / 4, 0, 1)[:, None] if known else np.ones((len(t), 1))      # two live frames to go from one to the other
    at = lambda v: np.stack([np.interp(t, o["t"], x) for x in v.T], 1)
    ball, axis = into * at(o["ball"]) + (1 - into) * r["Xb"][:, 0], outline.axis(at(o["tilt"]))
    looks = play.get("looks", {})
    out = describe(r, video.read_json(folder / "call.json"), d["ball_seen"], [d[f"seen{i}"] for i in range(len(r["Xs"]))],
                   video.fps(r["shots"][0].video), [int(i) for i in looks], play.get("show", {}), (t[fitted][0] - RUNUP, t[fitted][-1]))
    # Both ranges hold the ball 9 times out of 10: the one drawn on the grass, [xx, xy, yy] in m^2, and the one in numbers.
    along = np.stack([np.interp(t, o["t"], o["spread"][:, i, j]) + (i == j) * outline.LINE_OFF ** 2 for i, j in ((0, 0), (0, 1), (1, 1))], 1)
    goal, side = outline.ranges(o, t[fitted], 4000)
    away = np.full((len(t), 5), None)
    away[fitted] = np.round(np.c_[np.percentile(goal, [5, 95], axis=1).T, (goal < 0).mean(1), np.percentile(side, [5, 95], axis=1).T], 3)
    out.update(ball=np.round(ball @ F, 4).tolist(), ballAxis=np.round(axis @ F, 4).tolist(), ballSeen=np.where(fitted, 2, np.minimum(d["ball_seen"], 1) * (play.get("sure", 2) > 1)).tolist(),
               ballRange=np.round(along * 1.645 ** 2 * [1, F[0, 0] * F[1, 1], 1], 5).tolist(), ballAway=[None if a[0] is None else a.tolist() for a in away],
               pylonDown=play.get("pylon_down"), deciding=None, sure=play.get("sure", 2), **{k: play[k] for k in ("pylon", "field", "colors") if k in play})
    if "moment" in play:
        out.update(zero=play["moment"]["t"], events=[play["moment"]])
    if "lands" in play:                                                         # touching the pylon puts a college runner out, but not an NFL one: he may still land first
        low, hit, down = outline.crossed(o, (play["untouched"], out["zero"], play["lands"]), sum(play["pylon"][1::2]))
        out["rules"] = dict(college=dict(t=out["zero"], odds=round(hit, 3), low=round(low, 3)), nfl=dict(t=play["lands"], odds=round(down, 3)))
    seen = np.unique(np.concatenate([r["timing"][s.name].live(o["frame"][o["shot"] == i]) for i, s in enumerate(r["shots"])]))
    out["ballHidden"] = [[round(float(a), 2), round(float(b), 2)] for a, b in zip(seen, seen[1:]) if b - a > HIDDEN]
    for p in out["people"]:
        p.update(looks.get(str(p["solved"]), {}))
    return out, ball, axis, fitted


def main(path):
    r, folder, play = call.load_solution(path), Path(path).parent, video.read_play(path)
    d = video.read_arrays(folder / "bodies.npz")
    name = re.sub(r"[^a-z0-9]+", "-", play["title"].lower()).strip("-")
    if (folder / "outline.npz").exists():
        out = outlined(r, folder, play, video.read_arrays(folder / "outline.npz"))[0]
    else:
        out = describe(r, video.read_json(folder / "call.json"), d["ball_seen"], [d[f"seen{i}"] for i in range(len(r["Xs"]))],
                       video.fps(r["shots"][0].video), rects=play.get("show", {}))
    PLAYS.mkdir(exist_ok=True)
    (PLAYS.parent / "clips").mkdir(exist_ok=True)
    for s, c in zip(r["shots"], out["clips"]):
        x, y = play.get("show", {}).get(s.name, (0, 0))[:2]
        video.for_browsers(s.video, PLAYS.parent / "clips" / f"{name}-{s.name}.mp4", c["first"], len(c["live"]), (x, y, *c["size"]))
    target = PLAYS / f"{name}.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {target.name}: {len(out['people'])} players, {out['n']} moments, {target.stat().st_size / 1e6:.1f} MB")
    return name


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

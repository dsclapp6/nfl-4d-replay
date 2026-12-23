"""Write what the website shows: web/plays/<name>.json, and the clips themselves in web/clips/.

    python -m replay4d.export footage/my-play/play.json

The numbers are positions over time, who saw what, the cameras and the call. Git ignores all of it except the staged plays,
because footage usually belongs to somebody else.
x runs downfield from the goal line, y across the field from the sideline and z up. `side` is 1 when the field lies on the
y > 0 side of that sideline and -1 when it lies on the other, as at the opposite corner of the end zone. The solving and
the call treat both corners alike, so the flip happens here, once, for everything that has a place.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
from replay4d import calib, call, sync, video
from replay4d.body import STEP
from replay4d.people import J

PLAYS = Path(__file__).resolve().parent.parent / "web" / "plays"
PARTS = {"toe": "foot", "heel": "foot", "wrist": "hand", "elbow": "elbow", "knee": "knee", "hip": "hip", "shoulder": "shoulder", "head": "head"}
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


def clip(s, clock, t, F):
    """One camera: its clock, and at every solved moment it filmed, where it stood, a point it looked at and how wide."""
    P = s.P / np.linalg.norm(s.P[:, 2:, :3], axis=2, keepdims=True)
    eye = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[..., 0]
    aim = eye + np.linalg.norm(eye, axis=1, keepdims=True) * P[:, 2, :3]
    wide = 2 * np.degrees(np.arctan(s.size[1] / 2 / sync.focal(P, s.size)))
    f = clock.frame(t)
    use = np.flatnonzero((f >= s.cam_frames[0]) & (f <= s.cam_frames[-1]))
    at = lambda v: np.stack([np.interp(f[use], s.cam_frames, x) for x in v.T], 1)
    return dict(name=s.name, fps=video.fps(s.video), clock=[clock.frames.tolist(), clock.at.tolist()], first=int(use[0]),
                eye=np.round(at(eye) @ F, 3).tolist(), aim=np.round(at(aim) @ F, 3).tolist(), fov=np.round(at(wide[:, None])[:, 0], 3).tolist())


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


def describe(r, c, ball_seen, seens, fps, keep=()):
    """The play as the replay wants it. keep: people to show even if they only stand there. ball_seen, seens: how many cameras saw the ball and each person's joints."""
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
    return dict(t=[float(t[0]), float(t[0] + STEP)], n=len(t), zero=zero, fps=fps, side=int(F[1, 1]), offset=np.round(r["shots"][0].offset, 4).tolist(),
                ball=np.round(B @ F, 3).tolist(), ballSeen=ball_seen.tolist(), pylonDown=call.knocked(t, B, ball_seen > 0, r["Xs"][0]),
                events=events, verdict=c["verdict"], call=explain(c, fps), deciding=deciding(c) if e else None, people=people, clips=[clip(s, r["timing"][s.name], t, F) for s in r["shots"]])


def main(path):
    r, folder = call.load_solution(path), Path(path).parent
    d = video.read_arrays(folder / "bodies.npz")
    name = re.sub(r"[^a-z0-9]+", "-", video.read_play(path)["title"].lower()).strip("-")
    out = describe(r, video.read_json(folder / "call.json"), d["ball_seen"], [d[f"seen{i}"] for i in range(len(r["Xs"]))],
                   video.fps(r["shots"][0].video))
    PLAYS.mkdir(exist_ok=True)
    (PLAYS.parent / "clips").mkdir(exist_ok=True)
    for s in r["shots"]:
        video.for_browsers(s.video, PLAYS.parent / "clips" / f"{name}-{s.name}.mp4")
    target = PLAYS / f"{name}.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {target.name}: {len(out['people'])} players, {out['n']} moments, {target.stat().st_size / 1e6:.1f} MB")
    return name


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

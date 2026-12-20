"""Write what the 3D replay page shows: web/plays/<name>.json.

    python -m replay4d.export footage/my-play/play.json

Only derived numbers go in (positions over time, who saw what, the call), never a picture from the footage.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
from replay4d import call, video
from replay4d.body import STEP
from replay4d.people import J

PLAYS = Path(__file__).resolve().parent.parent / "web" / "plays"
PARTS = {"toe": "foot", "heel": "foot", "wrist": "hand", "elbow": "elbow", "knee": "knee", "hip": "hip", "shoulder": "shoulder", "head": "head"}
TITLES = {"touchdown": "Touchdown", "no touchdown": "No touchdown", "undetermined": "Undetermined"}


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
    return dict(title=TITLES[c["verdict"]], confidence=confidence, reasons=reasons, margin=margin(c, e, s, fps),
                limits="This covers only the part of the run the cameras saw: the ball, every step in view and the first "
                       "out-of-bounds touch. It does not judge whether the ball was held firmly, or any foul.")


def margin(c, e, s, fps):
    """The few words shown beside the big call: how close it was."""
    foot = e["step"] and (s["foot"] or [e["step"][2]] * 2)
    ms = e["out"] and s["margin"] and [1000 * x / fps for x in s["margin"]]
    who = e["out"] and part(e["out"][2]).capitalize()
    if c["verdict"] == "touchdown":
        return f"Foot at least {100 * foot[0]:.0f} cm inside"
    if foot and foot[1] < 0:
        return f"Foot at least {-100 * foot[1]:.0f} cm out"
    if c["verdict"] == "no touchdown":
        return f"{who} down {-ms[1]:.0f} ms before the ball" if ms and ms[1] < 0 else ""
    if foot and foot[0] <= 0:
        return f"Foot between {-100 * foot[0]:.0f} cm out and {100 * foot[1]:.0f} cm in"
    if ms and ms[0] <= 0 <= ms[1]:
        return f"{who} between {-ms[0]:.0f} ms before and {ms[1]:.0f} ms after the ball"
    return "A step was hidden" if c["in_doubt"] else ""


def describe(r, c, ball_seen, seens, fps):
    """The play as the replay page wants it. ball_seen, seens: how many cameras saw the ball and each person's joints."""
    t, B = r["t"], r["Xb"][:, 0]
    e = c.get("main") or {}
    zero = e["ball"][0] if e else float(t[len(t) // 2])
    events = []
    if e:
        if e["step"]:
            events.append(dict(t=e["step"][0], label="Closest step"))
        events.append(dict(t=zero, label={"pylon": "Ball hits pylon", "plane": "Ball crosses"}[e["ball"][1]]))
        if e["out"]:
            events.append(dict(t=e["out"][0], label="Out"))
    people = []
    for i, (X, seen) in enumerate(zip(r["Xs"], seens)):
        there = np.flatnonzero(seen[:, [J["hip_l"], J["hip_r"], J["shoulder_l"], J["shoulder_r"]]].max(1) > 0)
        people.append(dict(name="Ball carrier" if i == 0 else f"Player {i + 1}", role="carrier" if i == 0 else "other",
                           **{"from": int(there[0]), "to": int(there[-1])},
                           joints=np.round(1000 * X).astype(int).ravel().tolist(), seen=seen.ravel().tolist()))
    cameras = []
    for s in r["shots"]:
        P, _ = s.camera([np.clip(r["timing"][s.name].frame(zero), s.cam_frames[0], s.cam_frames[-1])])
        cameras.append(dict(position=np.round(-np.linalg.solve(P[0, :, :3], P[0, :, 3]), 2).tolist(),
                            aim=np.round([np.interp(zero, t, B[:, k]) for k in range(3)], 2).tolist()))
    return dict(t=[float(t[0]), float(t[0] + STEP)], n=len(t), zero=zero, fps=fps, offset=np.round(r["shots"][0].offset, 4).tolist(),
                ball=np.round(B, 3).tolist(), ballSeen=ball_seen.tolist(), pylonHit=call.reaches(t, B, ball_seen > 0).get("pylon"),
                events=events, call=explain(c, fps), cameras=cameras, people=people)


def main(path):
    r, folder = call.load_solution(path), Path(path).parent
    d = video.read_arrays(folder / "bodies.npz")
    name = re.sub(r"[^a-z0-9]+", "-", video.read_play(path)["title"].lower()).strip("-")
    out = describe(r, video.read_json(folder / "call.json"), d["ball_seen"], [d[f"seen{i}"] for i in range(len(r["Xs"]))],
                   video.fps(r["shots"][0].video))
    PLAYS.mkdir(exist_ok=True)
    target = PLAYS / f"{name}.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {target.name}: {len(out['people'])} players, {out['n']} moments, {target.stat().st_size / 1e6:.1f} MB")
    return name


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

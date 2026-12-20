"""Write what the 3D viewer shows: web/plays/<name>.json.

    python -m replay4d.export footage/my-play/play.json

Only derived numbers go in (positions over time, who saw what, the call), never a picture from the footage.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np
from replay4d import call, sync, video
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
    share = f"{100 * c['share']:.0f}% of {n} rebuilds"
    confidence = f"{share}, each with the inputs disturbed, agree." if c["verdict"] != "undetermined" else \
        f"Only {share} agree on one answer, which is not enough to call it."
    reasons = [{"pylon": "The ball touches the pylon, which counts as reaching the end zone.",
                "plane": "The ball crosses the goal-line plane inbounds."}[how]]
    if e["step"]:
        lo, hi = s["foot"]
        reasons.append(f"Last step, {part(e['step'][1])}: its outer edge is {cm(lo, hi)} inside the sideline."
                       if lo > 0 else f"Last step, {part(e['step'][1])}: between {-100 * lo:.0f} cm out and {100 * hi:.0f} cm in.")
    if e["out"]:
        lo, hi = (1000 * x / fps for x in s["margin"])
        first = f"The {part(e['out'][2])} is the first thing to land out of bounds"
        reasons.append(f"{first}, {lo:.0f} to {hi:.0f} ms after the ball got there." if lo > 0 else
                       f"{first}, between {-lo:.0f} ms before and {hi:.0f} ms after the ball got there.")
    else:
        reasons.append("Nothing of the carrier lands out of bounds while the cameras can see it.")
    return dict(title=TITLES[c["verdict"]], confidence=confidence, reasons=reasons,
                limits="This checks the ball, the feet and the first out-of-bounds touch. It does not judge whether the ball was "
                       "held firmly, or any foul.")


def main(path):
    r, folder = call.load_solution(path), Path(path).parent
    c, d = json.load(open(folder / "call.json")), np.load(folder / "bodies.npz")
    t, B, ball_seen = r["t"], r["Xb"][:, 0], d["ball_seen"]
    fps = video.fps(r["shots"][0].video)
    e = c.get("main") or {}
    zero = e["ball"][0] if e else float(t[len(t) // 2])
    events = []
    if e:
        if e["step"]:
            events.append(dict(t=e["step"][0], label="Last step"))
        events.append(dict(t=zero, label={"pylon": "Ball hits pylon", "plane": "Ball crosses"}[e["ball"][1]]))
        if e["out"]:
            events.append(dict(t=e["out"][0], label="Out"))
    people = []
    for i, X in enumerate(r["Xs"]):
        seen = d[f"seen{i}"]
        there = np.flatnonzero(seen[:, [J["hip_l"], J["hip_r"], J["shoulder_l"], J["shoulder_r"]]].max(1) > 0)
        people.append(dict(name="Ball carrier" if i == 0 else f"Player {i + 1}", role="carrier" if i == 0 else "other",
                           **{"from": int(there[0]), "to": int(there[-1])},
                           joints=np.round(1000 * X).astype(int).ravel().tolist(), seen=seen.ravel().tolist()))
    cameras = []
    for s in r["shots"]:
        P, _ = s.camera([np.clip(r["timing"][s.name].frame(zero), s.cam_frames[0], s.cam_frames[-1])])
        cameras.append(dict(position=np.round(-np.linalg.solve(P[0, :, :3], P[0, :, 3]), 2).tolist(),
                            aim=np.round([np.interp(zero, t, B[:, k]) for k in range(3)], 2).tolist()))
    name = re.sub(r"[^a-z0-9]+", "-", json.load(open(path))["title"].lower()).strip("-")
    out = dict(t=[float(t[0]), float(t[0] + STEP)], n=len(t), zero=zero, fps=fps, offset=np.round(r["shots"][0].offset, 4).tolist(),
               ball=np.round(B, 3).tolist(), ballSeen=ball_seen.tolist(), pylonHit=call.reaches(t, B, ball_seen > 0).get("pylon"),
               events=events, call=explain(c, fps), cameras=cameras, people=people)
    PLAYS.mkdir(exist_ok=True)
    target = PLAYS / f"{name}.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {target.name}: {len(people)} players, {len(t)} moments, {target.stat().st_size / 1e6:.1f} MB")
    return name


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

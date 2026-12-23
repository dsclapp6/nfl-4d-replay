"""What happened first, and how sure can we be?

    python -m replay4d.call footage/my-play/play.json

The score counts if the ball crosses the goal-line plane inbounds, or touches the pylon, before the carrier
touches anything out of bounds. So three moments matter:
  ball    the ball first reaches the goal-line plane or the pylon
  feet    every step on the way: inside the sideline or on it. The one nearest the sideline decides
  out     the carrier first touches the ground out of bounds
Nothing is solved once and trusted. The whole reconstruction is repeated without each camera in turn and with
every camera, click and clock disturbed by as much as they are known to be off. The call is only made if
nearly every run agrees; otherwise it stays "undetermined".
Only the part of the run the cameras saw is judged. A foot they lost near the sideline counts as doubt.

Needs what body.py needs, plus bodies.npz. Uses the ball's true outline when outline.py has run. Saves <play folder>/call.json.
"""
import json
import sys
from pathlib import Path
import numpy as np
from replay4d import body, corner, outline, people, place, sync, video
from replay4d.people import J, JOINTS

BALL = np.array([0.085, 0.14])      # m: half width and half length of a ball
BOX = (np.array([-corner.PYLON, -corner.PYLON, 0]), np.array([0, 0, corner.PYLON_H]))      # the pylon where the rulebook puts it
NOISE_RUNS = 60        # with a few, a close call comes down to luck
CAMERA_OFF = 0.03      # m: a camera's whole picture can be this far off near the pylon (marks vs. other cameras)
GLOVE = 0.10           # m: far cameras see glove and ball as one blob, whose middle trails the ball by up to this
POINT_OFF = 0.02       # m: jitter of one point in one frame
CLOCK_OFF = 0.15       # live frames
TOE_HEIGHT = 0.03      # m: the toe joint of a planted shoe, give or take TOE_OFF
TOE_OFF = 0.01
SHORTEST_STEP = 1.5    # live frames (50 ms): a foot slowing for less is in the air; a sprinter's foot stays down 80 ms or more
SETTLE = 0.03          # m per live frame (0.9 m/s): a foot that never moves up or down slower than this didn't touch the ground
HIDDEN = 1.5           # live frames (50 ms) from one sighting of a foot to the next: in that time it can have touched the ground
REACH = 1.5            # m: a foot lands no further than this to the side of the hips, with room for error
LIMB = 0.05            # m: half as thick as an arm or a lower leg
SHOE = 0.02            # m of shoe beyond the toe joints
AGREE = 0.95           # share of runs that must agree before a call is made
# Height of a solved joint when that body part touches the ground: the joint is inside the body. A hand is
# given as a range, from lying flat to standing on its fingertips.
TOUCH = {"wrist": (0.05, 0.19), "elbow": (0.07, 0.07), "knee": (0.08, 0.08), "toe": (0.05, 0.05), "heel": (0.06, 0.06),
         "hip": (0.13, 0.13), "shoulder": (0.13, 0.13), "head_top": (0.10, 0.10)}


def first(t, below):
    """First moment a sampled value reaches zero from above, interpolated; None if it never does."""
    i = np.flatnonzero((below[1:] <= 0) & (below[:-1] > 0))
    return None if not len(i) else float(t[i[0]] + (t[i[0] + 1] - t[i[0]]) * below[i[0]] / (below[i[0]] - below[i[0] + 1]))


def front(B):
    """How far the ball's front is from the goal line. B (n, 3): middles, or (n, 5): middles and tilt from outline.py."""
    return B[:, 0] - (outline.reach(outline.axis(B[:, 3:]), [1, 0, 0]) if B.shape[1] == 5 else BALL[0])


def reaches(t, B, known, box=BOX):
    """{"pylon": moment, "plane": moment} the ball first touches each, for the time the ball is in view."""
    if not known.any():
        return {}
    fine = np.arange(t[known][0], t[known][-1], 0.02)
    at = np.stack([np.interp(fine, t, v) for v in B.T], 1)
    found = dict(pylon=first(fine, pylon_gap(at, box)),
                 plane=first(fine, np.where(at[:, 1] > box[0][1], front(at), 1.0)))
    return {k: v for k, v in found.items() if v is not None}


def pylon_gap(at, box=BOX):
    """How far the ball's surface is from the pylon, for ball middles (n, 3), or middles and tilt (n, 5)."""
    if at.shape[1] == 3:
        return np.linalg.norm(at - np.clip(at, *box), axis=1) - BALL.mean()
    spine = at[:, None, :3] + outline.SLICE[:, None] * outline.axis(at[:, 3:])[:, None]
    return (np.linalg.norm(spine - np.clip(spine, *box), axis=2) - outline.INNER).min(1)


def knocked(t, B, known, X):
    """The moment the pylon is run into, by the ball or any part of the carrier's body, or None."""
    fine = np.arange(t[0], t[-1], 0.05)
    at = lambda v: np.stack([np.interp(fine, t, v[:, k]) for k in range(3)], 1)
    gap = np.where(np.interp(fine, t, known) > 0, pylon_gap(at(B)), 1.0)
    for a, b in people.BONES:
        for share in np.linspace(0, 1, 6):
            gap = np.minimum(gap, pylon_gap(at((1 - share) * X[:, a] + share * X[:, b])) + BALL.mean() - LIMB)
    return first(fine, gap)


def ball_scores(t, B, known, box=BOX):
    """(moment, how, ball center): pylon touch or goal-line plane between the pylons, whichever is first."""
    found = reaches(t, B, known, box)
    if not found:
        return None
    how = min(found, key=found.get)
    return found[how], how, [float(np.interp(found[how], t, v)) for v in B.T]


def leaves_bounds(t, X, after):
    """First out-of-bounds ground touch after `after`: (earliest, latest, body part). The range is the hand's."""
    out = []
    for j, name in enumerate(JOINTS):
        part = name[:-2] if name[-2:] in ("_l", "_r") else name
        if part not in TOUCH:
            continue
        use = t >= after
        low, high = TOUCH[part]
        outside = np.where(X[use, j, 1] < 0, 0.0, 10.0)
        times = [first(t[use], X[use, j, 2] - h + outside) for h in (high, low)]
        if times[0] is not None:
            out.append((times[0], times[1] if times[1] is not None else times[0] + 3, name))
    return min(out) if out else None


def planted(views, timing, t, joint, start, end, height):
    """Where a joint stayed put between two moments: the one point at a known height that fits every sight line.
    Returns (x, y), or None if fewer than 4 pictures show it."""
    rows = [(A[joint], b[joint], w[joint]) for _, _, k, q, A, b, w in views.rows(timing, t)
            if start <= t[0] + (k + q) * body.STEP <= end and w[joint] > 0]
    if len(rows) < 4:
        return None
    A, b, w = (np.array(v) for v in zip(*rows))
    b = b - A[:, :, 2] * height
    fit, xy = w, None
    for _ in range(10):
        xy = np.linalg.lstsq((A[:, :, :2] * fit[:, None, None]).reshape(-1, 2), (b * fit[:, None]).ravel(), rcond=None)[0]
        fit = w * np.sqrt(body.robust(np.linalg.norm(A[:, :, :2] @ xy - b, axis=1), 0.05))
    return xy


def stretches(yes):
    """(first, last) index of every unbroken stretch of True."""
    return [(a, b - 1) for a, b in np.flatnonzero(np.diff(np.r_[0, yes, 0])).reshape(-1, 2)]


def steps(t, X, before, views, timing, height=TOE_HEIGHT):
    """Every step up to the dive, and why some may be missing: ([(moment it ends, body part, y of the shoe's outer
    edge, moment it stands still, moment it came down low)] in order, [doubts]). The shoe landed between the last two."""
    found, doubts = [], []
    at, saw = body.sightings(views, timing, t, X)
    start = at[saw.any(1)].min(initial=np.inf)                               # the cameras pick the player up
    near = (np.minimum(X[:, J["hip_l"], 1], X[:, J["hip_r"], 1]) < REACH) & (t < before)
    near &= t >= start
    for side in "lr":
        toes = [J[f"toe_{side}"], J[f"small_toe_{side}"]]
        toe = X[:, toes[0]]
        move = np.gradient(toe, t, axis=0)
        speed = np.linalg.norm(move[:, :2], axis=1)
        low = toe[:, 2] < 0.12
        for a, b in stretches(low & (speed < 0.06) & (t < before)):
            spots = [planted(views, timing, t, j, t[a], t[b], height) for j in toes]
            judged = all(p is not None for p in spots)
            edge = float(min(p[1] for p in spots) if judged else X[a:b + 1, toes, 1].min()) - SHOE
            if t[b] - t[a] < SHORTEST_STEP:
                if edge < 0 and np.abs(move[a:b + 1, 2]).min() < SETTLE:          # out, and down rather than passing over
                    doubts.append("a foot may have touched down out of bounds for a moment")
            elif judged:
                found.append((float(t[b]), f"toe_{side}", edge, float(t[a]), float(t[next(i for i, j in stretches(low) if i <= a <= j)])))
            elif near[a:b + 1].any():
                doubts.append("a step near the sideline was not seen well enough to judge")
        glimpses = np.sort(np.r_[start, at[saw[:, toes].any(1) & (at < before)], before])
        if any(b - a >= HIDDEN and near[(t >= a) & (t <= b)].any() for a, b in zip(glimpses, glimpses[1:])):
            doubts.append("a foot was out of sight near the sideline for long enough to touch the ground")
    return sorted(found), sorted(set(doubts))


def events(t, B, known, X, views, timing, height=TOE_HEIGHT, box=BOX):
    """What happened in one rebuild. `step` is the step that decides: the one nearest the sideline, or None. Two distances
    go with it: `short`, from the ball's front to the goal line as that shoe lands (least, most), and `wide`, from the ball to the
    pylon when it reaches the end zone."""
    hit = ball_scores(t, B, known, box)
    if hit is None:
        return None
    found, doubts = steps(t, X, hit[0], views, timing, height)
    step = min(found, key=lambda s: s[2]) if found else None
    seen = step and known.any() and step[4] >= t[known][0]
    return dict(ball=hit, step=step, steps=found, doubts=doubts, wide=max(0.0, float(pylon_gap(np.array([hit[2]]), box)[0])),
                short=front(np.stack([np.interp(step[3:], t, v) for v in B.T], 1)).tolist() if seen else None,
                out=leaves_bounds(t, X, (found[-1][0] if found else t[0]) + 1.5))


def disturbed(r, seed=None, without=None):
    """The same play rebuilt without one camera, or with every input off by about as much as it could be."""
    shots, timing, rng = r["shots"], dict(r["timing"]), np.random.default_rng(seed)
    views = [body.Views(shots, {k: v for k, v in view.seen.items() if k != without}) for view in (r["ball"], r["views"][0])]
    if seed is not None:
        for s in shots:
            if s is not shots[0]:
                timing[s.name] = sync.Clock(timing[s.name].frames, timing[s.name].at + rng.normal(0, CLOCK_OFF))
            off = rng.normal(0, CAMERA_OFF, 2)
            for v in views:
                f, uv, w = v.seen[s.name]
                P, _ = s.camera(f)
                px = sync.focal(P, s.size) / np.linalg.norm(P[:, 2, :3] @ [0, 0, 0.5] + P[:, 2, 3:].T, axis=0)     # px per m near the pylon
                v.seen[s.name] = f, uv + (off + rng.normal(0, POINT_OFF, uv.shape)) * px[:, None, None], w
            if s.blob:
                f, uv, w = views[0].seen[s.name]
                P, _ = s.camera(f)
                at = np.clip((r["timing"][s.name].live(f) - r["t"][0]) / body.STEP, 0, len(r["t"]) - 1).astype(int)
                X, ahead = r["Xb"][at, 0], np.gradient(r["Xb"][:, 0], axis=0)[at]
                ahead = ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6) * rng.uniform(0, GLOVE)
                depth = np.einsum("nj,nj->n", P[:, 2, :3], X) + P[:, 2, 3]
                move = np.einsum("nij,nj->ni", P[:, :2, :3] - uv[:, 0, :, None] * P[:, 2:, :3], ahead) / depth[:, None]
                views[0].seen[s.name] = f, uv + move[:, None], w
    Xb = body.solve(views[0], timing, r["t"], 1, False, X=r["Xb"], rounds=4)
    X = body.solve(views[1], timing, r["t"], len(JOINTS), True, X=r["Xs"][0], rounds=5)
    height = TOE_HEIGHT + (rng.normal(0, TOE_OFF) if seed is not None else 0)
    B, known = fitted_ball(r, rng if seed is not None else None) if r["fit"] else (Xb[:, 0], body.count_seen(views[0], timing, r["t"], Xb)[:, 0] > 0)
    return events(r["t"], B, known, X, views[1], timing, height, r["box"])


def fitted_ball(r, rng=None):
    """Middles and tilt of the ball from outline.py at the solved moments, and where it was fitted. With rng, off as a whole
    by one draw from the error it came with, which has room for a camera that is off."""
    o, t = r["fit"], r["t"]
    v = np.c_[o["ball"], o["tilt"]]
    if rng is not None:
        size, way = np.linalg.eigh(o["spread"])
        root = way @ (np.sqrt(np.maximum(size, 0))[:, :, None] * way.transpose(0, 2, 1))
        v = v + root @ rng.normal(size=5) + np.r_[rng.normal(0, outline.LINE_OFF, 2), 0, 0, 0]
    return np.stack([np.interp(t, o["t"], x) for x in v.T], 1), (t >= o["t"][2]) & (t <= o["t"][-3])


def decide(runs):
    """Verdict from all the disturbed rebuilds. A rebuild that finds no ball or no step agrees with nothing, and one
    that may have missed a step cannot say touchdown."""
    held = [e for e in runs if e and e["step"]]
    ball_first = [e["out"] is None or e["ball"][0] < e["out"][0] for e in held]
    out_first = [e["out"] is not None and e["ball"][0] > e["out"][1] for e in held]
    inside = [e["step"][2] > 0 for e in held]
    good = sum(a and b and not e["doubts"] for a, b, e in zip(inside, ball_first, held))
    bad = sum(not a or b for a, b in zip(inside, out_first))
    n, need = len(runs), int(np.ceil(AGREE * len(runs)))
    verdict = "touchdown" if n and good >= need else "no touchdown" if n and bad >= need else "undetermined"
    return dict(verdict=verdict, runs=n, need=need, touchdown=good, no_touchdown=bad,
                foot_inside=sum(inside), ball_before_out=sum(ball_first), out_before_ball=sum(out_first),
                in_doubt=sum(bool(e["doubts"]) for e in held))


def span(values):
    return [float(min(values)), float(max(values))] if values else None


def judge(r):
    B, known = fitted_ball(r) if r["fit"] else (r["Xb"][:, 0], body.count_seen(r["ball"], r["timing"], r["t"], r["Xb"])[:, 0] > 0)
    main = events(r["t"], B, known, r["Xs"][0], r["views"][0], r["timing"], box=r["box"])
    if main is None:
        return dict(verdict="undetermined", runs=0, reason="the ball never reaches the goal line in view")
    runs = [(f"without {s.name}", disturbed(r, without=s.name)) for s in r["shots"]]
    runs += [(f"disturbed {i + 1}", disturbed(r, seed=i)) for i in range(NOISE_RUNS)]
    for name, e in runs:
        print(f"  {name:<18}" + ("ball never crosses" if not e else f"ball {e['ball'][0]:.1f} ({e['ball'][1]})"
              + (f", nearest of {len(e['steps'])} steps {100 * e['step'][2]:+.0f} cm" if e["step"] else ", no step found")
              + (f", out {e['out'][0]:.1f}-{e['out'][1]:.1f} ({e['out'][2]})" if e["out"] else ", never out")
              + "".join(f", {d}" for d in e["doubts"])), flush=True)
    good = [e for _, e in runs if e and e["step"]]
    out = decide([e for _, e in runs]) | dict(main=main, feet=[e["step"][2] for e in good], spread=dict(
        ball=span([e["ball"][0] for e in good]), foot=span([e["step"][2] for e in good]),
        out=span([x for e in good if e["out"] for x in e["out"][:2]]),
        margin=span([e["out"][0] - e["ball"][0] for e in good if e["out"]]),
        short=span([x for e in good for x in e["short"] or []]), wide=span([e["wide"] for e in good])))
    return out


def load_solution(path):
    """What body.build() returned, read back from bodies.npz."""
    folder = Path(path).parent
    shots, d = sync.load(path), video.read_arrays(folder / "bodies.npz")
    timing = sync.load_clocks(folder / "sync.json")
    views, Xs = [], []
    while f"p{len(Xs)}" in d:
        i = len(Xs)
        views.append(body.Views(shots, {s.name: tuple(d[f"obs{i}_{s.name}_{q}"] for q in ("f", "uv", "w"))
                                        for s in shots if f"obs{i}_{s.name}_f" in d}))
        Xs.append(d[f"p{i}"])
    ball = body.Views(shots, {s.name: (s.frames, s.uv[:, None], np.ones((len(s.frames), 1))) for s in shots})
    box, fit = place.pylon(video.read_play(path)), folder / "outline.npz"
    return dict(box=(box.min(0), box.max(0)), fit=video.read_arrays(fit) if fit.exists() else None, shots=shots, timing=timing, t=d["t"], ball=ball, Xb=d["ball"][:, None], views=views, Xs=Xs)


def main(path):
    out = judge(load_solution(path))
    json.dump(out, open(Path(path).parent / "call.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

"""How far does the answer move when the inputs get worse?

    python -m replay4d.stress live.calib.json replay_a.calib.json [replay_b.calib.json]

Same arguments as sync.py, after running it. Redoes the timing and the 3D path from scratch with
(1) the first or last fifth of each ball track thrown away, and (2) noise on every track: a shift of
the whole track as large as that shot's calibration error, plus half as much jitter per frame.
Adds the range of answers to <calib>.sync.json as "stress".
"""
import contextlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from replay4d import sync

NOISE_RUNS = 12


def rerun(paths, case):
    """Leading-surface crossings [(live frame, ball centre xyz)] for one damaged copy of the inputs."""
    shots = [sync.Shot(p) for p in paths]
    kind, value = case
    if kind == "noise":
        rng = np.random.default_rng(value)
        for s in shots:
            px = s.cal["rms"]
            s.uv = s.uv + rng.normal(0, px, 2) + rng.normal(0, px / 2, s.uv.shape)
    else:
        s = shots[value]
        fifth = round(len(s.frames) / 5)
        keep = slice(fifth, None) if kind == "drop first fifth of" else slice(None, -fifth)
        s.frames, s.uv = s.frames[keep], s.uv[keep]
    with contextlib.redirect_stdout(io.StringIO()):
        timing = sync.find_timing(shots)
    path = sync.fit_path(*sync.ball_path(shots, timing))
    found = sync.crossings(path[0], path[2]) if path else []
    return [(t, *x) for label, t, x in found if label != "ball centre"]


def main(paths):
    if len(paths) < 2:
        raise SystemExit(__doc__)
    cases = [(kind, i) for kind in ("drop first fifth of", "drop last fifth of") for i in range(len(paths))]
    cases += [("noise", seed) for seed in range(NOISE_RUNS)]
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(rerun, [paths] * len(cases), cases))
    for (kind, value), run in zip(cases, runs):
        name = f"{kind} {value if kind == 'noise' else paths[value].split('/')[-1].split('.')[0]}"
        print(f"  {name:<32} " + ("; ".join(f"live {t:.1f}, {100 * y:+.0f} cm, {100 * z:.0f} cm up" for t, _, y, z in run)
                                  or "no crossing found"))
    hits = np.array([hit for run in runs for hit in run])
    lost = sum(not run for run in runs)
    print(f"{len(cases)} runs, {lost} without a crossing. Leading surface reaches the plane at live frame "
          f"{hits[:, 0].min():.1f}-{hits[:, 0].max():.1f}, centre {100 * hits[:, 2].min():+.0f} to "
          f"{100 * hits[:, 2].max():+.0f} cm from the sideline, {100 * hits[:, 3].min():.0f}-{100 * hits[:, 3].max():.0f} cm up")
    out = paths[0].replace(".calib.json", ".sync.json")
    with open(out) as fh:
        result = json.load(fh)
    result["stress"] = dict(runs=len(cases), lost=lost, t=[hits[:, 0].min(), hits[:, 0].max()],
                            y=[hits[:, 2].min(), hits[:, 2].max()], z=[hits[:, 3].min(), hits[:, 3].max()])
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

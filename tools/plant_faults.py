"""Does the self-check notice broken code? Break one thing at a time in a copy of the project and see.

    python tools/plant_faults.py            # about a minute of one core per fault
    python tools/plant_faults.py --jobs 4
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAULTS = [  # file, code, broken code, what it does
    ("geom.py", "u * P[2] - P[0], v * P[2] - P[1]", "u * P[2] - P[0], v * P[2] - P[0]", "triangulation equation wrong"),
    ("geom.py", "X = X - np.linalg.lstsq(J, res, rcond=None)[0]", "X = X + 0", "refinement does nothing"),
    ("geom.py", "rms > max_rms", "False", "bad simulated calibration not refused"),
    ("geom.py", "FIELD_W = 160 / 3", "FIELD_W = 150 / 3", "field width wrong"),
    ("corner.py", "GL_W = 8 * IN", "GL_W = 4 * IN", "goal line width wrong"),
    ("corner.py", "18 * IN", "12 * IN", "pylon height wrong"),
    ("synthetic.py", "acc = lambda v: -k *", "acc = lambda v: 0 *", "simulation has no air"),
    ("synthetic.py", "z[:3], z[3:6], z[6]", "z[:3], z[3:6], 0.0", "fitted drag thrown away"),
    ("synthetic.py", "Ke, Re, te, rms = geom.calibrate(land[vis], clicks, SIZE)", "Ke, Re, te, rms = K, R, tv, 0.0", "simulation uses the true cameras"),
    ("split.py", "HARD, GAP, MIN_LEN = 0.4", "HARD, GAP, MIN_LEN = 9", "cuts never found"),
    ("calib.py", "if imgs is not None:", "if False:", "paint fit skipped"),
    ("calib.py", "return ok & (uv > m).all(1) & (uv < 1 - m).all(1)", "return ok", "paint leaving the picture counts as a miss"),
    ("calib.py", "if rms > MAX_RMS:", "if False:", "bad calibration not refused"),
    ("track.py", "x, i, blind = x_key, key, 0", "x, i, blind = x_key, key, MAX_BLIND", "camera never followed"),
    ("track.py", "want, G = move(H, probe)", "want, G = move(np.eye(3), probe)", "camera assumed to stand still"),
    ("ball.py", "if np.linalg.norm(cen[i] - guess) > R:", "if np.linalg.norm(cen[i] - guess) < R:", "far ball tracker stops at once"),
    ("ball.py", "if score < min_score:", "if score > min_score:", "close ball tracker stops at once"),
    ("sync.py", "return self._convert(f, self.frames, self.at)", "return self._convert(f, self.frames, self.at) + 1", "clocks one frame late"),
    ("sync.py", "uv_b, P_b, ok_b = b.at(c + m * t)", "uv_b, P_b, ok_b = b.at(c + m * t + 1)", "replays matched one frame late"),
    ("body.py", "smooth = sp.kron(D,", "smooth = 50 * sp.kron(D,", "paths smoothed far too much"),
    ("body.py", "np.sqrt(robust(miss, 0.5 if loose else 3 * sigma))", "1", "wild sightings believed"),
    ("body.py", "tight = 0.06 if loose else 0.015", "tight = 1e6", "bones may stretch freely"),
    ("body.py", "EDGE = 6 ", "EDGE = -999 ", "joints cut off by the picture's edge believed"),
    ("body.py", "low = np.argwhere(X[:, :, 2] < 0.02)", "low = np.argwhere(X[:, :, 2] < -99)", "feet may sink into the ground"),
    ("body.py", "if g in now and cost(other[g]) < 0.7 * cost(now[g])", "if False", "left and right never swapped back"),
    ("body.py", "hit[max(0, k - 1):k + 2] |= (miss < 0.10) & (w > 0)", "hit[:] = True", "everything counted as seen"),
    ("people.py", "return np.arctan2(d[0], -d[1])", "return np.arctan2(d[0], d[1])", "player's crop turned the wrong way"),
    ("people.py", 'if t["bad"] < LOST', 'if t["bad"] < 1', "player dropped after one bad frame"),
    ("call.py", 'shots = [s for s in r["shots"] if s.name != without]', 'shots = list(r["shots"])', "no camera ever left out"),
    ("call.py", "CAMERA_OFF = 0.03", "CAMERA_OFF = 0.0", "cameras not disturbed"),
    ("call.py", "CLOCK_OFF = 0.15", "CLOCK_OFF = 0.0", "clocks not disturbed"),
    ("call.py", "NOISE_RUNS = 60", "NOISE_RUNS = 0", "no disturbed rebuilds"),
    ("call.py", "float(min(p[1] for p in at) - SHOE)", "float(min(p[1] for p in at) + 0.3)", "last step moved 32 cm"),
    ("call.py", "speed < 0.06", "speed < 9", "a moving foot counts as planted"),
    ("call.py", "SHORTEST_STEP = 1.5", "SHORTEST_STEP = 0", "a flicker counts as a step"),
    ("call.py", "AGREE = 0.95", "AGREE = 0.70", "a call on 70% of the rebuilds"),
    ("call.py", "BALL = np.array([0.085, 0.14])", "BALL = np.array([0.85, 1.4])", "ball ten times too big"),
    ("call.py", "n and good >= need", "n and good >= n / 2", "a call on half the rebuilds"),
    ("call.py", "n, need = len(runs)", "n, need = len(held)", "failed rebuilds dropped from the count"),
    ("call.py", "rng.uniform(0, GLOVE)", "0", "glove and ball blob not counted as doubt"),
]


def caught(fault):
    file, code, broken, _ = fault
    with tempfile.TemporaryDirectory() as folder:
        for part in ("replay4d", "web/assets", "selfcheck.py"):
            copy = Path(folder) / part
            copy.parent.mkdir(exist_ok=True)
            shutil.copytree(ROOT / part, copy) if (ROOT / part).is_dir() else shutil.copy(ROOT / part, copy)
        path = Path(folder) / "replay4d" / file
        text = path.read_text()
        if text.count(code) != 1:
            return None
        path.write_text(text.replace(code, broken))
        return subprocess.run([sys.executable, "selfcheck.py"], cwd=folder, capture_output=True,
                              env=dict(os.environ, OMP_NUM_THREADS="1")).returncode != 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    with ThreadPoolExecutor(ap.parse_args().jobs) as pool:
        results = []
        for fault, hit in zip(FAULTS, pool.map(caught, FAULTS)):
            results.append(hit)
            print(f"{'caught' if hit else 'OUT OF DATE' if hit is None else 'MISSED':12}{fault[0]:14}{fault[3]}", flush=True)
    print(f"{sum(r is True for r in results)} of {len(results)} caught")


if __name__ == "__main__":
    main()

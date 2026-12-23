"""Make the pictures on the website and in the README, from the real results of each step on the staged plays.

    python tools/pictures.py          after tools/stage.py; writes web/pictures/ and docs/side-by-side.webp
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from film import film  # noqa: E402
from replay4d import corner, geom, people, sync, video  # noqa: E402

OUT, SIZE, INK = ROOT / "web" / "pictures", (800, 500), (62, 210, 255)      # INK: the page's yellow, as blue, green, red
FULL = (1600, 1000)


def save(name, img, size=SIZE):
    Image.fromarray(cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)).save(OUT / f"{name}.webp", quality=82, method=6)


def cut(img, middle, wide):
    """A piece of a frame in the shape of the pictures, twice as large, and what moves a point of the frame into it."""
    w, h = wide, wide * SIZE[1] // SIZE[0]
    x, y = (int(np.clip(m - s / 2, 0, full - s)) for m, s, full in zip(middle, (w, h), img.shape[1::-1]))
    k = FULL[0] / w
    return cv2.resize(img[y:y + h, x:x + w], FULL, interpolation=cv2.INTER_CUBIC), lambda uv: np.round((np.asarray(uv) - [x, y]) * k).astype(int)


class Play:
    def __init__(self, name):
        self.folder, self.out = ROOT / "footage" / name, video.read_json(ROOT / "web" / "plays" / f"{name}.json")
        self.shots = {s.name: s for s in sync.load(self.folder / "play.json")}
        self.clocks, self.solved = sync.load_clocks(self.folder / "sync.json"), video.read_arrays(self.folder / "bodies.npz")
        self.call = video.read_json(self.folder / "call.json")

    def frame(self, shot, live):
        """The film frame nearest a live moment, and its number."""
        f = int(round(float(self.clocks[shot].frame(live))))
        return video.read_frame(self.folder / f"{shot}.mp4", f), f

    def sample(self, live):
        return (live - self.out["t"][0]) / (self.out["t"][1] - self.out["t"][0])


def cameras(play, shot, live):
    img, f = play.frame(shot, live)
    s = play.shots[shot]
    P = s.camera([f])[0][0]
    big, to = cut(img, (430, 330), 860)
    for a, b in corner.segments(s.offset):
        uv, depth = geom.project(P, np.linspace(a, b, 60))
        for p, q, ok in zip(uv, uv[1:], (depth[:-1] > 0) & (depth[1:] > 0)):
            if ok and np.abs(np.r_[p, q]).max() < 5000:
                cv2.line(big, tuple(map(int, to(p))), tuple(map(int, to(q))), INK, 5, cv2.LINE_AA)
    save("cameras", big)


def joints(play, shot, live):
    img, f = play.frame(shot, live)
    k = int(np.argmin(np.abs(play.solved[f"obs0_{shot}_f"] - f)))
    uv, w = play.solved[f"obs0_{shot}_uv"][k], play.solved[f"obs0_{shot}_w"][k]
    s = play.shots[shot]
    big, to = cut(img, uv.mean(0), 340)
    for a, b in people.BONES:
        cv2.line(big, tuple(map(int, to(uv[a]))), tuple(map(int, to(uv[b]))), INK, 4, cv2.LINE_AA)
    for p, sure in zip(uv, w):
        if sure > 0:
            cv2.circle(big, tuple(map(int, to(p))), 10, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(big, tuple(map(int, to(p))), 10, (30, 30, 30), 2, cv2.LINE_AA)
    ball = s.uv[int(np.argmin(np.abs(s.frames - f)))]
    cv2.rectangle(big, tuple(map(int, to(ball - 15))), tuple(map(int, to(ball + 15))), (14, 64, 235), 6, cv2.LINE_AA)
    save("joints", big)


def clocks(play, live):
    """The same instant in every film, with the frame it was found on."""
    parts, wide = [], FULL[0] // 3 - 6
    for name, s in play.shots.items():
        img, f = play.frame(name, live)
        k = int(np.argmin(np.abs(play.solved[f"obs0_{name}_f"] - f)))
        uv = play.solved[f"obs0_{name}_uv"][k]
        h = int(min(540, 1.7 * max(np.ptp(uv[:, 1]), np.ptp(uv[:, 0]) * FULL[1] / wide)))
        w = h * wide // FULL[1]
        x, y = (int(np.clip(m - q / 2, 0, full - q)) for m, q, full in zip((uv.max(0) + uv.min(0)) / 2, (w, h), (960, 540)))
        part = cv2.resize(img[y:y + h, x:x + w], (wide, FULL[1]), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(part, (0, FULL[1] - 90), (330, FULL[1]), (20, 19, 17), -1)
        cv2.putText(part, f"frame {f}", (24, FULL[1] - 28), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        parts += [part, np.full((FULL[1], 9, 3), 255, np.uint8)]
    save("clocks", np.hstack(parts[:-1]))


def drawn(play, live, eye, aim, fov, size=FULL, trail=False):
    return cv2.cvtColor(next(film(play.out, [dict(at=[play.sample(live)], views=[(eye, aim, fov)])], size, trail)), cv2.COLOR_RGB2BGR)


def call(play):
    """The nearest step, from beyond the sideline. One dot per rebuild: where its shoe edge was, across the sideline."""
    d, side = play.out["deciding"], play.out["side"]
    k = int(play.sample(d["t"])) + 2
    toe = np.reshape(play.out["people"][0]["joints"], (-1, 26, 3))[k, people.J[play.call["main"]["step"][1]]] / 1000
    eye, aim, fov = [toe[0] + 0.5, -1.7 * side, 1.15], [toe[0] - 0.05, 0, 0.12], 34
    img = drawn(play, d["t"] + 1, eye, aim, fov)
    P = geom.P_of(*geom.look_at(np.array(eye), np.array(aim), FULL[1] / 2 / np.tan(np.radians(fov / 2)), FULL))
    for i, y in enumerate(play.call["feet"]):
        u, v = geom.project(P, np.array([[toe[0] + 0.32 * (i / len(play.call["feet"]) - 0.5), side * y, 0.0]]))[0][0]
        cv2.circle(img, (int(u), int(v)), 11, INK, -1, cv2.LINE_AA)
        cv2.circle(img, (int(u), int(v)), 11, (30, 30, 30), 2, cv2.LINE_AA)
    save("call", img)


def together(play, shot, count=48):
    """The film beside the replay, as a moving picture for the README."""
    live = np.linspace(4, 27, count)
    c = next(c for c in play.out["clips"] if c["name"] == shot)
    ball = np.array(play.out["ball"])
    jobs = []
    for t in live:
        b = ball[int(play.sample(t))]
        jobs.append(dict(at=[play.sample(t)], views=[([b[0] + 1.9, b[1] - 2.2 * play.out["side"], 1.35], [b[0] + .35, b[1] + .25 * play.out["side"], max(.3, .9 * b[2])], 42)]))
    pairs = []
    for t, right in zip(live, film(play.out, jobs, (960, 540), True)):
        left = cv2.cvtColor(play.frame(c["name"], t)[0], cv2.COLOR_BGR2RGB)
        pairs.append(Image.fromarray(cv2.resize(np.hstack([left, np.full((540, 16, 3), 255, np.uint8), right]), (1200, 335), interpolation=cv2.INTER_AREA)))
    pairs[0].save(ROOT / "docs" / "side-by-side.webp", save_all=True, append_images=pairs[1:], duration=[90] * (count - 1) + [1200], loop=0, quality=70, method=6)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    close, inside, out = (Play(f"staged-{n}") for n in ("close", "inbounds", "stepped-out"))
    for name, play in (("staged-close", close), ("staged-inbounds", inside), ("staged-stepped-out", out)):
        save(name, play.frame("goalline", 17)[0], (320, 180))
    save("real-dive", video.read_frame(ROOT / "web" / "clips" / "real-dive-shot_002.mp4", 60), (320, 180))
    cameras(close, "goalline", 13)
    joints(out, "endzone", 13)
    clocks(close, 16)
    save("rebuild", drawn(close, 19, [-3.2, 3.6, 1.5], [1.1, 0.6, 0.6], 34, trail=True))
    call(out)
    together(close, "goalline")

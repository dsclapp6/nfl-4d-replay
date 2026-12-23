"""Make the pictures on the website and in the README, from the results of each step on the play that is published.

    python tools/pictures.py footage/my-play/play.json          after replay4d.build; writes web/pictures/ and docs/wipe.webp
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from film import film  # noqa: E402
from lineup import draw  # noqa: E402
from replay4d import calib, call, export, outline, people, place, video  # noqa: E402

OUT, SIZE = ROOT / "web" / "pictures", (960, 600)
YELLOW, WHITE = (255, 210, 62), (255, 255, 255)


def save(name, img):
    Image.fromarray(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)).save(OUT / f"{name}.webp", quality=82, method=6)


def cut(img, P, middle, wide):
    """A piece of a frame around a pixel, twice as large as the pictures, with the camera that belongs to it."""
    k = 2 * SIZE[0] / wide
    high = wide * SIZE[1] / SIZE[0]
    x, y = (np.clip(m - s / 2, 0, full - s) for m, s, full in zip(middle, (wide, high), img.shape[1::-1]))
    A = np.array([[k, 0, -k * x], [0, k, -k * y], [0, 0, 1]])
    return cv2.warpAffine(img, A[:2], (2 * SIZE[0], 2 * SIZE[1]), flags=cv2.INTER_CUBIC), A @ P, lambda uv: np.asarray(uv, float) @ A[:2, :2].T + A[:2, 2]


def main(path):
    folder, play = Path(path).parent, video.read_play(path)
    r, o = call.load_solution(path), video.read_arrays(folder / "outline.npz")
    shown, ball, axis, _ = export.outlined(r, folder, play, o)
    s, d = r["shots"][-1], video.read_arrays(folder / "bodies.npz")                   # the close shot
    clock, movie, when = r["timing"][s.name], [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in video.read_all(s.video)], play["moment"]["t"]
    x, y, w, h = play["show"][s.name]
    f = int(round(float(clock.frame(when))))
    P = s.camera(np.arange(len(movie)))[0]
    now = lambda i: int(round((float(clock.live(float(i))) - r["t"][0]) / 0.5))
    place_of = lambda P, X: ((P @ np.r_[X, 1])[:2] / (P @ np.r_[X, 1])[2])
    OUT.mkdir(exist_ok=True)

    k = 6                                                                             # the pylon still stands and nobody hides it
    img, Q, _ = cut(movie[k], P[k], (x + w * 0.56, y + h * 0.6), 800)
    draw(img, Q, place.pylon(play), [], None, 5)
    save("camera", img)

    seen = lambda k: int(np.argmin(np.abs(d[f"obs0_{s.name}_f"] - k)))
    k = f - 6
    uv, sure = d[f"obs0_{s.name}_uv"][seen(k)], d[f"obs0_{s.name}_w"][seen(k)]
    img, _, to = cut(movie[k], P[k], uv.mean(0), 380)
    for a, b in people.BONES:
        if min(sure[a], sure[b]) > 0:
            cv2.line(img, *(tuple(int(v) for v in to(uv[j])) for j in (a, b)), WHITE, 5, cv2.LINE_AA)
    for p in to(uv[sure > 0]):
        cv2.circle(img, tuple(int(v) for v in p), 11, YELLOW, -1, cv2.LINE_AA)
    save("joints", img)

    marks = {int(n): v for n, v in video.read_json(folder / "ball_marks.json")[s.name]["stripe"].items()}
    k = min((n for n in marks if n <= f), key=lambda n: abs(n - f + 6))
    img, Q, to = cut(movie[k], P[k], place_of(P[k], ball[now(k)]), 110)
    draw(img, Q, None, [], (ball[now(k)], axis[now(k)]), 8, lines=False)
    for p in to(marks[k]):
        cv2.circle(img, tuple(int(v) for v in p), 13, WHITE, -1, cv2.LINE_AA)
    save("ball", img)

    F, at = calib.world_flip(s.mirror), (when - r["t"][0]) / 0.5
    b = ball[int(at)] @ F
    side = F[1, 1]
    view = ([b[0] - 1.0, b[1] - 1.1 * side, 2.3], [b[0] + 0.1, b[1] + 0.05 * side, 0.1], 30)
    save("range", next(film(shown, [dict(at=[at], views=[view], fade=0.22)], (2 * SIZE[0], 2 * SIZE[1]))))

    # The README's film: the clip runs, and halfway it wipes to the replay from the same camera.
    c, flip = next(c for c in shown["clips"] if c["name"] == s.name), lambda i: np.array(c["P"][i])
    ours = list(film(shown, [dict(at=[now(i + c["first"])], views=[dict(P=flip(i).tolist(), size=c["size"])]) for i in range(0, len(c["P"]) - 10)], (w, h)))
    pictures = []
    for n in range(2 * len(ours)):
        i, u = n % len(ours), n / (2 * len(ours) - 1)
        real, split = movie[i + c["first"]][y:y + h, x:x + w], int(w * np.interp(u, [0, .15, .35, .6, .85, 1], [1, 1, .5, .5, 0, 0]))
        img = np.concatenate([real[:, :split], ours[i][:, split:]], 1)
        img[:, max(0, split - 1):split + 2] = 255
        pictures.append(Image.fromarray(cv2.resize(img, (800, round(800 * h / w)), interpolation=cv2.INTER_AREA)))
    pictures[0].save(ROOT / "docs" / "wipe.webp", save_all=True, append_images=pictures[1:], duration=50, loop=0, quality=60, method=6)


if __name__ == "__main__":
    main(*sys.argv[1:] or sys.exit(__doc__))

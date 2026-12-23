"""Put the one real broadcast play on the website, without a single broadcast picture.

    python tools/broadcast.py         needs the solved play in footage/pylon-dives-2/, which is not in the repo

The replay and the call are the saved results of replay4d.build. In place of the footage, each camera gets a film that shows
only what the program took from it, on plain green: the field lines where it placed them, the joints it used and the ball.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from replay4d import call, corner, export, geom, people, video  # noqa: E402

PLAY, NAME = ROOT / "footage" / "pylon-dives-2" / "play.json", "real-dive"
SHOWN = 145.0, 187.0                                # live frames: before and after these, one camera or none saw the runner
SCALE, FPS = 2, 30                                  # the broadcast is 640 x 360
GRASS, PAINT, LINE, OTHER, RUNNER, BALL, PYLON = (52, 86, 48), (96, 126, 92), (236, 240, 236), (158, 176, 156), (255, 255, 255), (62, 210, 255), (20, 100, 255)     # blue, green, red
COLORS = dict(jersey="#6b3a5e", helmet="#6b3a5e", number="#6b3a5e", pants="#dcdfe1", sock="#6b3a5e")      # made up, and without a number
OTHERS = dict(jersey="#e4e2da", helmet="#5d6b86", number="#e4e2da", pants="#5d6b86", sock="#e4e2da")


def trimmed(r, d):
    """The solved play for the moments shown, and who saw what in them."""
    use = (r["t"] >= SHOWN[0]) & (r["t"] <= SHOWN[1])
    seens = [d[f"seen{i}"][use] for i in range(len(r["Xs"]))]
    kept = [i for i, seen in enumerate(seens) if (seen > 1).mean(1).max() > 0.5]                 # whoever two cameras saw most of, at least once
    return r | dict(t=r["t"][use], Xb=r["Xb"][use], Xs=[r["Xs"][i][use] for i in kept], views=[r["views"][i] for i in kept]), d["ball_seen"][use], [seens[i] for i in kept]


def path(img, P, points, color, thick):
    """A line on the field, as this camera sees it."""
    uv, depth = geom.project(P, np.linspace(*points, 80))
    for a, b, ok in zip(uv, uv[1:], (depth[1:] > 0.3) & (depth[:-1] > 0.3)):
        if ok and np.abs(np.r_[a, b]).max() < 5000:
            cv2.line(img, *(tuple(int(round(16 * SCALE * x)) for x in p) for p in (a, b)), color, thick, cv2.LINE_AA, 4)


def area(img, P, x, y, color):
    """A painted stretch of the ground, as this camera sees it: whatever part of it lies in front of the lens."""
    ends = [(x[0], y[0], 0), (x[1], y[0], 0), (x[1], y[1], 0), (x[0], y[1], 0)]
    edge = np.concatenate([np.linspace(a, b, 200) for a, b in zip(ends, ends[1:] + ends[:1])])
    uv, depth = geom.project(P, edge)
    ok = (depth > 0.3) & (np.abs(uv).max(1) < 5000)
    if ok.sum() > 2:
        cv2.fillPoly(img, [np.round(16 * SCALE * uv[ok]).astype(np.int32)], color, cv2.LINE_AA, 4)


def picture(s, f, views, fallen):
    """What was taken from frame f of one camera. Once the pylon has fallen, only the outline of where it stood is left."""
    size = tuple(int(SCALE * x) for x in s.size)
    img, P, dot = np.full((*size[::-1], 3), GRASS, np.uint8), s.camera([f])[0][0], lambda p: tuple(int(round(16 * SCALE * x)) for x in p)
    lines, yd = corner.segments(s.offset), corner.YD
    area(img, P, (-11 * yd, 11 * yd), (-corner.BORDER, 0), PAINT)
    area(img, P, (-corner.GL_W, 0), (0, 8 * yd), PAINT)
    if not fallen:
        box = np.array([[x, y, z] for x in (-corner.PYLON, 0) for y in (-corner.PYLON, 0) for z in (0, corner.PYLON_H)])
        cv2.fillConvexPoly(img, cv2.convexHull(np.round(SCALE * geom.project(P, box)[0]).astype(np.int32)), PYLON, cv2.LINE_AA)
    for a, b in lines:
        path(img, P, (a, b), PYLON if np.abs(np.r_[a, b])[[0, 1, 3, 4]].max() <= corner.PYLON + 1e-6 else LINE, 3)
    for who, view in reversed(list(enumerate(views))):
        if s.name not in view.seen:
            continue
        frames, uv, w = view.seen[s.name]
        k = int(np.argmin(np.abs(frames - f)))
        if abs(frames[k] - f) > 0.5:
            continue
        color, thick = (OTHER, 3) if who else (RUNNER, 8)
        for a, b in people.BONES:
            if min(w[k, a], w[k, b]) > 0:
                cv2.line(img, dot(uv[k, a]), dot(uv[k, b]), color, thick, cv2.LINE_AA, 4)
        for p in uv[k][w[k] > 0]:
            cv2.circle(img, dot(p), 16 * (3 if who else 7), color, -1, cv2.LINE_AA, 4)
    if s.frames[0] <= f <= s.frames[-1]:
        u, v = s.at([f])[0][0]
        cv2.circle(img, dot((u, v)), 16 * 15, BALL, 4, cv2.LINE_AA, 4)
    return img


def main():
    import imageio_ffmpeg
    folder = PLAY.parent
    r, ball_seen, seens = trimmed(call.load_solution(PLAY), video.read_arrays(folder / "bodies.npz"))
    c = video.read_json(folder / "call.json")
    out = export.describe(r, c, ball_seen, seens, video.fps(r["shots"][0].video)) | dict(colors=COLORS)
    for p in out["people"][1:]:
        p["colors"] = OTHERS
    for s, clip in zip(r["shots"], out["clips"]):
        at = np.arange(s.cam_frames[0], s.cam_frames[-1] + 1)
        live = r["timing"][s.name].live(at)
        frames, _, w = r["views"][0].seen[s.name]
        at = at[(live >= SHOWN[0]) & (live <= SHOWN[1]) & (at <= frames[(w > 0).mean(1) > 0.3].max())]        # it ends when the runner leaves the picture
        film = imageio_ffmpeg.write_frames(str(ROOT / "web" / "clips" / f"{NAME}-{s.name}.mp4"), tuple(int(SCALE * x) for x in s.size), pix_fmt_in="bgr24", fps=FPS, codec="libx264",
                                           pix_fmt_out="yuv420p", macro_block_size=2, output_params=["-crf", "20", "-g", "10", "-movflags", "+faststart"])
        film.send(None)
        for f in at:
            film.send(picture(s, f, r["views"], r["timing"][s.name].live(f) > out["pylonDown"]).tobytes())
        film.close()
        clip["clock"][0] = [x - int(at[0]) for x in clip["clock"][0]]              # the film starts here, not where the broadcast shot did
        clip["fps"] = FPS
        print(f"{s.name}: {len(at)} frames", flush=True)
    target = ROOT / "web" / "plays" / f"{NAME}.json"
    target.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{target.name}: {len(out['people'])} players, {out['n']} moments, {out['verdict']}, {out['deciding']}")


if __name__ == "__main__":
    main()

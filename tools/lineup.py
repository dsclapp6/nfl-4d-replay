"""Shows how well a solved play lines up with its footage: one video per camera, for your own eyes.

    python tools/lineup.py footage/my-play/play.json

Each video shows the original with the solved lines, joints and ball drawn on it, wipes to the 3D play seen from the same
camera in the same frames, and then lets go of the camera and circles the play. Needs outline.npz and bodies.npz.
Written to <play folder>/lineup/, which git ignores with the rest of the footage.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replay4d import calib, call, corner, export, geom, oneway, outline, people, place, video      # noqa: E402
from replay4d.body import STEP                                                              # noqa: E402
from tools.film import film                                                                 # noqa: E402

W, H, FPS = 1280, 720, 30
SLOW = 8                  # output pictures per live frame, so 8 times slower than life
FLY = 9.0                 # s the free camera circles
YELLOW, WHITE, LINES = (255, 210, 62), (245, 245, 245), (111, 195, 242)


def describe(r, folder, o, play):
    """The play for the replay: the fitted ball and its tilt, the older path where the outline was not fitted."""
    F, t, d = calib.world_flip(r["shots"][0].mirror), r["t"], video.read_arrays(folder / "bodies.npz")
    last = float(o["until"]) if "until" in o else max(r["timing"][s.name].live(o["frame"][o["shot"] == i]).max(initial=0) for i, s in enumerate(r["shots"]))
    fitted = (t >= o["t"][1]) & (t <= last)                                    # up to the last picture that shows any of the ball's edge
    into = np.clip((t - o["t"][1]) / 4, 0, 1)[:, None]                       # two live frames to go from one path to the other
    at = lambda v: np.stack([np.interp(t, o["t"], x) for x in v.T], 1)
    ball = into * at(o["ball"]) + (1 - into) * r["Xb"][:, 0]
    a = outline.axis(at(o["tilt"]))
    out = export.describe(r, video.read_json(folder / "call.json"), d["ball_seen"], [d[f"seen{i}"] for i in range(len(r["Xs"]))], 30, [int(i) for i in play.get("looks", {})])
    out.update(ball=(ball @ F).tolist(), ballAxis=(a @ F).tolist(), ballSeen=np.where(fitted, 2, np.minimum(d["ball_seen"], 1)).tolist(),
               pylonDown=play.get("pylon_down"), deciding=None, pylon=play.get("pylon"), field=play.get("field"), sure=play.get("sure", 2), colors=play.get("colors", {}))
    V = np.stack([np.interp(t, o["t"], o["spread"][:, i, j]) + (i == j) * outline.LINE_OFF ** 2 for i, j in ((0, 0), (0, 1), (1, 1))], 1) * 1.645 ** 2 * [F[0, 0] ** 2, F[0, 0] * F[1, 1], F[1, 1] ** 2]
    out["ballRange"] = np.round(V, 5).tolist()                                  # the same 9 times out of 10 as the distances in words
    for p in out["people"]:
        p.update(play.get("looks", {}).get(str(p["solved"]), {}))
    return out, ball, a, fitted


def draw(img, P, box, joints, ball):
    """Lines, pylon, joints and the ball's outline as solved, drawn onto one picture that is W by H."""
    def path(points, color, thick=2, closed=False):
        uv, z = geom.project(P, np.asarray(points, float))
        for a, b in zip(range(len(uv) - (not closed)), [*range(1, len(uv)), 0]):
            if z[a] > 0 and z[b] > 0 and np.abs(uv[[a, b]]).max() < 5000:
                cv2.line(img, *(tuple(int(v) for v in np.round(uv[k] * 16)) for k in (a, b)), color, thick, cv2.LINE_AA, 4)
    s = np.linspace(0, 1, 60)[:, None]
    path(np.c_[-9 + 29 * s, 0 * s, 0 * s], LINES)
    path(np.c_[0 * s, 20 * s, 0 * s], LINES)
    for a in range(8 * (box is not None)):
        for b in range(a):
            if bin(a ^ b).count("1") == 1:
                path(box[[a, b]], LINES, 1)
    for i, X in joints:
        for a, b in people.BONES:
            path(X[[a, b]], YELLOW if i == 0 else WHITE)
    if ball is not None:
        uv = outline.edge(P[None], ball[0][None], ball[1][None], outline.normals(64))[1][0]
        cv2.polylines(img, [np.round(uv * 16).astype(np.int32)], True, YELLOW, 2, cv2.LINE_AA, 4)


def caption(img, words, sub=""):
    p = Image.fromarray(img)
    d = ImageDraw.Draw(p, "RGBA")
    big, small = ImageFont.load_default(26), ImageFont.load_default(20)
    wide = max(d.textlength(words, big), d.textlength(sub, small)) + 36
    d.rectangle([24, H - (92 if sub else 64), 24 + wide, H - 20], fill=(12, 14, 16, 205))
    d.text((42, H - (84 if sub else 57)), words, WHITE, big)
    if sub:
        d.text((42, H - 50), sub, YELLOW, small)
    return np.asarray(p)


def distance(goal, side, foot=None):
    """The ball's place in words, as the range that holds it 9 times out of 10. goal, side: draws in m."""
    def words(v, before, after, line):
        lo, hi = np.round(100 * np.percentile(v, [5, 95])).astype(int)
        return f"{lo} to {hi} cm {before} {line}" if lo > 0 else f"{-hi} to {-lo} cm {after} {line}" if hi < 0 else f"within {max(-lo, hi)} cm of {line}"
    near = words(goal, "before", "over", "the goal line") + ", " if np.median(goal) < 3 else ""
    return "Ball: " + near + words(side, "inside", "over", "the sideline") + ("" if foot is None else ". Foot: " + words(foot, "inside", "over", "it"))


def flight(P, size, targets):
    """Cameras that leave a solved camera, circle the target, one point per picture, and come close: [(3, 4)] in W by H pixels."""
    M = P / np.linalg.norm(P[2, :3])
    Q, R = np.linalg.qr(M[::-1, :3].T)                                        # M = K @ turn, K upper triangular
    K, turn = R.T[::-1, ::-1], Q.T[::-1]
    sign = np.sign(np.diag(K))
    K, turn = K * sign, turn * sign[:, None]
    C = -np.linalg.solve(M[:, :3], M[:, 3])
    K = np.diag([W / size[0], H / size[1], 1]) @ K
    f0, mid0 = (K[0, 0] + K[1, 1]) / 2, K[:2, 2]
    facing = lambda c, target: geom.look_at(c, target, 1, (W, H))[1]
    off = Rotation.from_matrix(turn @ facing(C, targets[0]).T).as_rotvec()
    v = C - targets[0]
    far, az, up = np.linalg.norm(v), np.arctan2(v[1], v[0]), np.arcsin(v[2] / np.linalg.norm(v))
    out = []
    for i, target in enumerate(targets):
        u = i / (len(targets) - 1)
        e = np.clip(u / 0.45, 0, 1)
        e = e * e * (3 - 2 * e)
        d, lift = far * (4.2 / far) ** e, up + (0.55 - up) * e
        turned = az + 2 * np.pi * u * u * (3 - 2 * u)
        c = target + d * np.array([np.cos(lift) * np.cos(turned), np.cos(lift) * np.sin(turned), np.sin(lift)])
        wide = f0 / far * d                                                   # keeps the players the same size as the lens gets shorter
        near = 0.5 * H / np.tan(np.radians(19))
        Kc = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        Kc[0, 0] = Kc[1, 1] = wide * (near / (f0 / far * 4.2)) ** e
        Kc[:2, 2] = mid0 * (1 - e) + np.array([W / 2, H / 2]) * e
        T = Rotation.from_rotvec(off * (1 - e)).as_matrix() @ facing(c, target)
        out.append(Kc @ np.c_[T, -T @ c])
    return out


def main(path, *only):
    import imageio_ffmpeg
    folder, play = Path(path).parent, video.read_play(path)
    r, o = call.load_solution(path), video.read_arrays(folder / "outline.npz")
    shown, ball, a, fitted = describe(r, folder, o, play)
    t, F, box = r["t"], calib.world_flip(r["shots"][0].mirror), place.pylon(play)
    flip = np.diag([*np.diag(F), 1.0]) if np.allclose(F, np.diag(np.diag(F))) else None
    assert flip is not None
    step = play.get("step")
    foot = oneway.footing(step, video.read_arrays(folder / "bodies.npz")) if step else None
    cross = np.mean(step["planted"]) if step else call.first(t[fitted], (ball[:, 0] - outline.reach(a, [1, 0, 0]))[fitted])      # the ball's front reaches the goal line
    (folder / "lineup").mkdir(exist_ok=True)
    at = lambda v, x: (lambda k: (1 - k % 1) * v[int(k)] + (k % 1) * v[min(int(k) + 1, len(v) - 1)])(np.clip((x - t[0]) / STEP, 0, len(t) - 1.001))
    for s in r["shots"]:
        if only and s.name not in only:
            continue
        clock, movie = r["timing"][s.name], video.read_all(s.video)
        live = clock.live(s.cam_frames)
        use = s.cam_frames[(live >= max(t[0], t[fitted][0] - 8)) & (live <= t[fitted][-1])].astype(int)
        live = clock.live(use)
        P = s.camera(use)[0]
        c = 1 / (1 - 2 * play.get("crop", 0))                                    # straightening the lens leaves a dark, stretched rim
        A = np.array([[c * W / s.size[0], 0, W * (1 - c) / 2], [0, c * H / s.size[1], H * (1 - c) / 2], [0, 0, 1]])
        big = A @ P
        real, lined = [], []
        for f, x, p in zip(use, live, big):
            img = cv2.cvtColor(cv2.warpAffine(movie[f], A[:2], (W, H), flags=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            real.append(img.copy())
            known = fitted[np.abs(t - x).argmin()]
            seen = [q["solved"] for q in shown["people"] if q["from"] <= (x - t[0]) / STEP <= q["to"]]
            draw(img, p, box if x < play.get("pylon_down", np.inf) else None, [(i, at(r["Xs"][i], x)) for i in seen], (at(ball, x), at(a, x) / np.linalg.norm(at(a, x))) if known else None)
            lined.append(img)
        hold = np.maximum(1, np.round(SLOW * np.gradient(live))).astype(int)   # so every camera runs at the same slow speed
        # The flight: stands still at the crossing, goes back and through the play again in slow motion, and ends on the crossing.
        u = np.linspace(0, 1, int(FLY * FPS))
        moment = np.interp(u, [0, .32, .42, .85, .92, 1], [cross, cross, t[fitted][0], t[fitted][-1], cross, cross])
        fly = flight(big[np.abs(live - cross).argmin()] @ flip, (W, H), np.array([at(ball, x) for x in moment]) @ F * [1, 1, 0.9])      # as the field really lies, not mirrored
        jobs = [dict(at=[(x - t[0]) / STEP], views=[dict(P=(p @ flip).tolist(), size=[W, H])]) for x, p in zip(live, big)]
        fade = np.interp(u, [0, .15, .25, .37, .42, .85, .9, 1], [1, 1, .3, .3, 1, 1, .3, .3])
        jobs += [dict(at=[(x - t[0]) / STEP], views=[dict(P=p.tolist(), size=[W, H])], fade=v) for x, p, v in zip(moment, fly, fade)]
        ours = list(film(shown, jobs, (W, H)))
        name = folder / "lineup" / f"{s.name}.mp4"
        out = imageio_ffmpeg.write_frames(str(name), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", output_params=["-crf", "17"])
        out.send(None)
        many = np.repeat(np.arange(len(use)), hold)
        for i in many:
            out.send(caption(lined[i], "The original, with our lines, joints and ball").tobytes())
        for n, i in enumerate(many):                                          # the wipe goes to the middle, back, and all the way
            u = n / (len(many) - 1)
            x = int(W * np.interp(u, [0, .1, .3, .45, .6, .8, .95, 1], [1, 1, .35, .35, .8, .3, 0, 0]))
            img = np.concatenate([real[i][:, :x], ours[i][:, x:]], 1)
            if 1 < x < W - 1:
                img[:, x - 1:x + 2] = 255
            out.send(caption(img, "Left: the original. Right: our 3D play, same camera, same frame").tobytes())
        mid = np.abs(live - cross).argmin()
        for img in [ours[mid]] * int(0.5 * FPS):
            out.send(caption(img, "Our 3D play").tobytes())
        for x, img in zip(moment, ours[len(use):]):
            goal, side = outline.ranges(o, [x])
            out.send(caption(img, "Our 3D play, free camera", distance(goal[0], side[0], foot if step and x >= step["planted"][0] else None)).tobytes())
        out.close()
        print(f"{name}: {len(use)} pictures of the play", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) > 1 else sys.exit(__doc__)

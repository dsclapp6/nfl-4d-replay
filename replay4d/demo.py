"""Render the demo video: the 3D reconstruction only, never a pixel of footage.

    pip install -r requirements-demo.txt      # an ffmpeg binary, for H.264
    python -m replay4d.demo

Part 1 is the measured play (demo/measured_play.json, the output of sync.py and stress.py on real footage).
Part 2 is the synthetic play (synthetic.py), where the truth is known and the error can be measured.
Writes demo/demo.mp4 and demo/still.png.
"""
import json
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from replay4d import corner, geom, sync, synthetic

HERE = Path(__file__).resolve().parent.parent / "demo"
SIZE, FPS, SS = (1280, 720), 30, 2            # SS: draw this much larger, then shrink (antialiasing)
BIG = (SIZE[0] * SS, SIZE[1] * SS)
# colours are RGB
GRASS, GRASS2, PAINT, OUTSIDE = (28, 62, 46), (32, 69, 51), (226, 232, 228), (20, 44, 36)
BALL, TRAIL, RAY, PLANE, PYLON = (176, 98, 58), (255, 196, 92), (112, 196, 255), (90, 160, 255), (255, 122, 40)
TEXT, DIM, MEASURED, SYNTHETIC = (245, 247, 246), (176, 190, 184), (255, 196, 92), (150, 220, 160)


def ease(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


class Scene:
    """Draws 3D shapes through one virtual camera, back to front in call order."""

    def __init__(self, eye, aim, focal):
        self.eye = np.array(eye, float)
        self.K, self.R, self.t = geom.look_at(eye, aim, focal * SS, BIG)
        self.img = np.full((BIG[1], BIG[0], 3), (13, 20, 24), np.uint8)

    def pixels(self, X):
        uv, _ = geom.project(geom.P_of(self.K, self.R, self.t), np.atleast_2d(np.asarray(X, float)))
        return uv

    def clip(self, X, closed):
        """Cut away what is behind the camera or far outside the picture."""
        X, cam = np.asarray(X, float), np.hstack([self.R, self.t[:, None]])
        w, h = 1.5 * self.K[0, 2] / self.K[0, 0], 1.5 * self.K[1, 2] / self.K[1, 1]      # 1.5x the view
        for plane in np.array([[0, 0, 1], [1, 0, w], [-1, 0, w], [0, 1, h], [0, -1, h]]) @ cam:
            if not len(X):
                break
            d, out = X @ plane[:3] + plane[3] - 0.01, []
            for i in range(len(X)):
                if d[i] > 0:
                    out.append(X[i])
                j = (i + 1) % len(X)
                if (d[i] > 0) != (d[j] > 0) and (closed or j):
                    out.append(X[i] + (X[j] - X[i]) * d[i] / (d[i] - d[j]))
            X = np.array(out)
        return X

    def ints(self, X):
        return np.round(self.pixels(X) * 16).astype(np.int32)      # 4 sub-pixel bits

    def blend(self, alpha, paint):
        if alpha == 1:
            paint(self.img)
            return
        layer = self.img.copy()
        paint(layer)
        self.img = cv2.addWeighted(layer, alpha, self.img, 1 - alpha, 0)

    def poly(self, X, colour, alpha=1.0):
        X = self.clip(X, True)
        if len(X) >= 3:
            p = [self.ints(X)]
            self.blend(alpha, lambda im: cv2.fillPoly(im, p, colour, cv2.LINE_AA, 4))

    def line(self, X, colour, width=2, alpha=1.0):
        X = self.clip(X, False)
        if len(X) >= 2:
            p = [self.ints(X)]
            self.blend(alpha, lambda im: cv2.polylines(im, p, False, colour, int(width * SS), cv2.LINE_AA, 4))

    def dots(self, X, colour, radius=3, alpha=1.0):
        if len(X):
            p = self.ints(X)
            self.blend(alpha, lambda im: [cv2.circle(im, tuple(map(int, c)), int(radius * SS * 16), colour, -1,
                                                     cv2.LINE_AA, 4) for c in p])

    def ball(self, X, radius):
        """Shaded sphere; its shadow on the ground shows height."""
        a = np.linspace(0, 2 * np.pi, 40)
        self.poly(np.c_[X[0] + radius * np.cos(a), X[1] + radius * np.sin(a), 0 * a], (8, 18, 14), 0.55)
        self.line([X, [X[0], X[1], 0]], DIM, 1, 0.5)
        r = self.K[0, 0] * radius / np.linalg.norm(X - self.eye) / SS
        c = self.pixels(X)[0]
        for k in np.linspace(0, 1, 10):      # nested discs, sliding toward the light
            at = np.round((c + [-0.32 * r * k * SS, -0.38 * r * k * SS]) * 16).astype(int)
            colour = tuple(int(v * (0.62 + 0.55 * k)) if v * (0.62 + 0.55 * k) < 255 else 255 for v in BALL)
            cv2.circle(self.img, tuple(map(int, at)), int(r * SS * 16 * (1 - 0.85 * k)), colour, -1, cv2.LINE_AA, 4)

    def box(self, lo, hi, colour):
        """Axis-aligned box: only the faces turned toward the camera."""
        lo, hi = np.array(lo, float), np.array(hi, float)
        for axis, shade in ((0, 0.8), (1, 0.65), (2, 1.0)):
            for side in (lo, hi):
                if (self.eye[axis] - side[axis]) * (1 if side is hi else -1) <= 0:
                    continue
                u, v = [k for k in range(3) if k != axis]
                face = np.array([lo, lo, lo, lo])
                face[:, axis] = side[axis]
                face[1:3, u], face[2:4, v] = hi[u], hi[v]
                self.poly(face, tuple(int(c * shade) for c in colour))

    def finish(self):
        return Image.fromarray(cv2.resize(self.img, SIZE, interpolation=cv2.INTER_AREA))


@lru_cache
def font(px, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, px)


def caption(img, tag, tag_colour, title, lines, footer):
    """Tag saying whether this is measured or synthetic, title, read-outs, and a footnote."""
    shade = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    d = ImageDraw.Draw(shade)
    d.rectangle((0, 0, SIZE[0], 104), fill=(10, 16, 18, 205))
    d.rectangle((0, SIZE[1] - 52, SIZE[0], SIZE[1]), fill=(10, 16, 18, 205))
    top = SIZE[1] - 84 - 34 * len(lines)      # read-outs sit bottom left, clear of the ball's path
    d.rounded_rectangle((40, top, 476, SIZE[1] - 68), 8, fill=(10, 16, 18, 205))
    img = Image.alpha_composite(img.convert("RGBA"), shade)
    d = ImageDraw.Draw(img)
    d.text((40, 18), tag, font=font(19, True), fill=tag_colour)
    d.text((40, 50), title, font=font(29, True), fill=TEXT)
    for i, (name, value) in enumerate(lines):
        d.text((56, top + 9 + 34 * i), name, font=font(18), fill=DIM)
        d.text((460, top + 9 + 34 * i), value, font=font(18, True), fill=TEXT, anchor="ra")
    d.text((40, SIZE[1] - 38), footer, font=font(17), fill=DIM)
    return img.convert("RGB")


def label(img, at, text, colour=TEXT):
    d = ImageDraw.Draw(img)
    d.text(tuple(at), text, font=font(17, True), fill=colour, stroke_width=3, stroke_fill=(10, 16, 18))


def stripe(s, x0, y0, x1, y1, colour=PAINT):
    s.poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], colour)


# ---- part 1: the measured play ---------------------------------------------------------------

def draw_corner(s):
    """Goal-line corner at true scale: end zone x < 0, out of bounds y < 0."""
    far, w = 12.0, corner.GL_W / 4       # w: half of a 4 in line
    stripe(s, -far, -far, far, far, OUTSIDE)
    stripe(s, -far, 0, 0, far, GRASS2)
    stripe(s, 0, 0, far, far, GRASS)
    stripe(s, -far, -corner.BORDER, far, 0, (150, 160, 155))       # white border outside the sideline
    stripe(s, -corner.GL_W, 0, 0, far)
    for k in range(1, 10):
        y = (0.25, 0.25 + corner.MARK_LEN) if k % 5 else (0.25, far)
        stripe(s, k * corner.YD - w, y[0], k * corner.YD + w, y[1])


def measured_part(play):
    fit, span = np.array(play["fit"]), play["span"]
    T, X = np.array(play["t"]), np.array(play["ball"])
    keep = (T >= span[0]) & (T <= span[1])
    T, X = T[keep], X[keep]
    hit = play["crossings"][1]["t"]                                # leading surface, ball side-on
    cams = [np.array(c) for c in play["cameras"].values()]
    # (seconds, live frame at start, live frame at end): slow motion, hold on the plane, run out
    script = [(7.0, span[0], hit), (5.0, hit, hit), (1.5, hit, span[1])]
    total, i = sum(p[0] for p in script), 0
    for seconds, t0, t1 in script:
        for k in range(int(seconds * FPS)):
            t, now = t0 + (t1 - t0) * k / (seconds * FPS), i / FPS / total
            ball = sync.position(fit, t)
            a = np.radians(62 - 76 * ease(now))                    # orbit from the field to along the goal line
            aim = np.array([0.35 * (1 - ease(now * 1.6)), 0.0, 0.32])
            dist = 4.6 - 1.9 * ease(now * 1.5)
            eye = aim + dist * np.array([np.sin(a), np.cos(a), 0.36])
            s = Scene(eye, aim, 1150)
            draw_corner(s)
            path = sync.position(fit, np.linspace(span[0], t, 60))
            plane = np.array([(0, -0.6, 0), (0, 1.4, 0), (0, 1.4, 1.1), (0, -0.6, 1.1)])
            crossed = t >= hit - 1e-9
            def pylon(): s.box((-corner.PYLON, -corner.PYLON, 0), (0, 0, corner.PYLON_H), PYLON)
            def the_plane():
                s.poly(plane, (255, 214, 120) if crossed else PLANE, 0.30)
                s.line([*plane, plane[0]], (255, 224, 150) if crossed else PLANE, 1.5, 0.8)
            def the_ball():
                for C in cams:
                    s.line([C, ball], RAY, 1.2, 0.55)
                s.line(path, TRAIL, 2)
                s.dots(X[T <= t], TRAIL, 2.6, 0.8)
                s.ball(ball, sync.LEADING[1][1])
            behind = [the_plane, pylon] if (eye[0] > 0) == (ball[0] > 0) else [pylon]
            for f in behind + [the_ball] + ([] if len(behind) == 2 else [the_plane]):
                f()
            img = s.finish()
            put = lambda X: s.pixels(X)[0] / SS
            label(img, np.maximum(put((0, 1.4, 1.1)) + [8, -24], [0, 110]), "goal-line plane")     # below the title bar
            label(img, put((0, -corner.PYLON, 0)) + [10, 6], "pylon")
            rows = [("live frame (33 ms each)", f"{t:.1f}"), ("ball height", f"{100 * ball[2]:.0f} cm"),
                    ("ball centre to plane", f"{100 * max(ball[0], 0):.0f} cm")]
            title = "Ball path rebuilt from three camera angles"
            if crossed:
                runs = play["stress"]
                side = [f"{100 * abs(y):.0f} cm {'in' if y > 0 else 'out'}" for y in runs["y"]]
                title = "The ball's leading edge reaches the goal-line plane"
                rows = [("range over stress tests", f"{runs['runs']} runs"),
                        ("live frame", f"{runs['t'][0]:.1f} to {runs['t'][1]:.1f}"),
                        ("centre height (pylon 46 cm)", f"{100 * runs['z'][0]:.0f} to {100 * runs['z'][1]:.0f} cm"),
                        ("from the sideline", " to ".join(side))]
            yield caption(img, "MEASURED FROM REAL FOOTAGE", MEASURED, title, rows,
                          "Blue: sight lines from the cameras. Not measured: ball angle, the player's body, "
                          "whether a hand touched out of bounds first.")
            i += 1


# ---- part 2: the synthetic play --------------------------------------------------------------

def draw_field(s):
    L, W, yd = 100 * geom.YD, geom.FIELD_W, geom.YD
    stripe(s, -25, -25, L + 25, W + 25, OUTSIDE)
    stripe(s, -10 * yd, -1.8, L + 10 * yd, 0)
    stripe(s, -10 * yd, W, L + 10 * yd, W + 1.8)
    for k in range(-10, 110, 5):
        stripe(s, k * yd, 0, (k + 5) * yd, W, GRASS if k % 10 else GRASS2)
    for k in range(0, 101, 5):
        stripe(s, k * yd - 0.06, 0, k * yd + 0.06, W)


def synthetic_part():
    rng = np.random.default_rng(0)
    cams = [geom.look_at(C, tgt, f) for _, C, tgt, f in synthetic.RIG]
    land = np.array([65.0, 0.05])
    t, X, V = synthetic.throw(*land)
    runs = [synthetic.trial(rng, cams, t, X, V) for _ in range(300)]
    spots = np.array([r["spot"] for r in runs])
    one, mean, sd = runs[0], 100 * spots[:, 1].mean(), 100 * spots[:, 1].std()
    inside = np.mean(spots[:, 1] >= 0)
    fly, zoom, hold = 4.0, 2.5, 3.5
    for k in range(int((fly + zoom + hold) * FPS)):
        now = k / FPS
        tb = min(now / fly, 1) * one["tc"]
        z = ease((now - fly) / zoom)
        a = np.radians(-118 + 5 * now)
        aim = np.array([54, 14, 3]) * (1 - z) + np.array([*land, 0]) * z
        dist = 62 ** (1 - z) * 1.5 ** z
        eye = aim + dist * np.array([np.cos(a) * 0.8, np.sin(a) * 0.8, 0.5])
        s = Scene(eye, aim, 1050)
        draw_field(s)
        at = lambda tt: one["p0"] + np.outer(tt, one["v0"]) + np.outer(np.square(tt), [0, 0, -synthetic.G / 2])
        ball = at([tb])[0]
        if z == 0:
            for (_, C, *_), (K, R, tv) in zip(synthetic.RIG, cams):
                s.line([C, ball], RAY, 1.2, 0.55)
                s.dots([C], RAY, 6)
        s.line(at(np.linspace(0, tb, 80)), TRAIL, 2.5)
        s.dots(one["pts"][one["ts"] <= tb], TRAIL, 2.5, 0.7)
        if z < 1:
            s.ball(ball, synthetic.BALL_R * (1 + 4 * (1 - z)))      # oversized from far away, true size close up
        if z > 0:
            s.dots(np.c_[spots, 0 * spots[:, 0]], SYNTHETIC, 3.5, 0.75 * z)
            s.dots([[*land, 0]], (255, 255, 255), 6, z)
        img = s.finish()
        if z == 1:
            put = lambda X: s.pixels(X)[0] / SS
            label(img, put((*land, 0)) + [14, -30], "true landing spot")
            label(img, put((land[0] + 0.25, -0.12, 0)), "sideline (out)")
        rows = [("simulated cameras", str(len(cams))), ("flight time", f"{tb:.2f} s")]
        title = "The same method on a simulated pass"
        if z > 0.5:
            title = f"Call: {'IN' if mean >= 0 else 'OUT'}, in {100 * inside:.0f}% of 300 noisy repeats"
            rows = [("true distance inside the line", f"{100 * land[1]:.1f} cm"),
                    ("estimated", f"{mean:.1f} ± {sd:.1f} cm")]
        yield caption(img, "SYNTHETIC, TRUTH KNOWN", SYNTHETIC, title, rows,
                      "Simulated pixels with added noise and hidden views. Ball drawn oversized from far away."
                      if z < 1 else "Each dot is the landing spot estimated from one noisy repeat.")


def fade(frames, n=12):
    """Fade a part in and out of black."""
    frames = list(frames)
    for i, f in enumerate(frames):
        k = min(1, (i + 1) / n, (len(frames) - i) / n)
        yield np.asarray(f) if k == 1 else (np.asarray(f) * k).astype(np.uint8)


def main():
    import imageio_ffmpeg
    play = json.loads((HERE / "measured_play.json").read_text())
    out = HERE / "demo.mp4"
    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    n = 0
    for part in (measured_part(play), synthetic_part()):
        for frame in fade(part):
            if n == 8 * FPS:       # inside the hold on the goal-line plane
                Image.fromarray(frame).save(HERE / "still.png", optimize=True)
            ff.stdin.write(frame.tobytes())
            n += 1
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {n / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

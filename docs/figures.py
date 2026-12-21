"""Draws the pictures in README.md from the included play (web/plays), which holds measured positions and no footage.

    pip install -r requirements-demo.txt
    python docs/figures.py            then leave the browser tab it opens in front
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from record_demo import film  # noqa: E402
from replay4d import corner, geom  # noqa: E402
from replay4d.people import J  # noqa: E402

PLAY = json.loads((ROOT / "web/plays/pylon-dive-play-a.json").read_text())
WIDE, W, H = 1760, 560, 420          # drawn at twice the size it is shown
THEMES = {"light": dict(paper="#ffffff", ink="#1f2328", mute="#59636e", faint="#d1d9e0", field="#e6ebe4", accent="#c2410c"),
          "dark": dict(paper="#0d1117", ink="#f0f6fc", mute="#9198a1", faint="#3d444d", field="#1b231d", accent="#ff6a1a")}
KEY = round((PLAY["zero"] - PLAY["t"][0]) / (PLAY["t"][1] - PLAY["t"][0]))         # the ball meets the pylon
EMPTY, POSES = 45, (86, 102, KEY)                         # at 45 the runner is still out of the picture
BALL = np.array(PLAY["ball"])
RUNNER = np.array(PLAY["people"][0]["joints"]).reshape(PLAY["n"], -1, 3) / 1000
SEEN = np.array(PLAY["people"][0]["seen"]).reshape(PLAY["n"], -1)
CAMERAS = np.array([c["position"] for c in PLAY["cameras"]])
BONES = ("neck head_top neck shoulder_l neck shoulder_r shoulder_l elbow_l elbow_l wrist_l shoulder_r elbow_r elbow_r wrist_r neck pelvis "
         "pelvis hip_l pelvis hip_r hip_l knee_l knee_l ankle_l hip_r knee_r knee_r ankle_r ankle_l toe_l ankle_r toe_r ankle_l heel_l ankle_r heel_r toe_l small_toe_l toe_r small_toe_r head_top nose neck nose").split()
# How many of the real dive's 64 rebuilds said so. The last is also in the play file; all three are in README.md.
VOTES = (("ball at the pylon before anything lands out", 64), ("nearest step inside the sideline", 58), ("touchdown, with every doubt counted", 36))
NEED = 61
assert f"{VOTES[2][1]} of 64 rebuilds" in PLAY["call"]["confidence"] and f"needs {NEED}" in PLAY["call"]["confidence"]
assert PLAY["call"]["title"] == "Undetermined" and len(CAMERAS) == 4

PAGE = """<script>
const load = window.fetch;                          // only the runner, so nobody stands in front of the camera
window.fetch = async (url, o) => {
  const r = await load(url, o);
  if (!String(url).startsWith('plays/')) return r;
  const play = await r.json();
  play.people.length = 1;
  return new Response(JSON.stringify(play));
};
</script>
<script type="module">
while (!window.replay || document.body.dataset.act === 'load') await new Promise((r) => setTimeout(r, 100));
const { renderer, camera, scene, seek, take } = replay, [W, H] = %s;
take(); renderer.setAnimationLoop(null); renderer.setPixelRatio(1); renderer.setSize(W, H, false);
camera.clearViewOffset(); camera.aspect = W / H; camera.fov = %f; camera.updateProjectionMatrix();
camera.position.set(...%s); camera.lookAt(...%s); camera.updateMatrixWorld();
scene.children.find((o) => o.known).visible = false;      // the ball path would cut across the poses
for (const [k, n] of %s.entries()) {
  seek(n); renderer.render(scene, camera);
  await fetch('/frame/0/' + k, { method: 'POST', body: renderer.domElement.toDataURL('image/jpeg', .97) });
}
await fetch('/done', { method: 'POST' });
document.body.textContent = 'Done. You can close this tab.';
</script>"""


def font(size, bold=True):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=int(bold))


def tag(img, words, x, y, size=28):
    """White words on a picture, with a soft shadow."""
    shadow = Image.new("L", img.size)
    ImageDraw.Draw(shadow).text((x, y), words, 255, font(size), anchor="ls", stroke_width=4)
    img.paste((0, 0, 0), mask=shadow.filter(ImageFilter.GaussianBlur(5)).point(lambda v: v * 0.7))
    ImageDraw.Draw(img).text((x, y), words, (255, 255, 255), font(size), anchor="ls")


def canvas(t, w=W, h=H):
    img = Image.new("RGB", (2 * w, 2 * h), t["paper"])
    return img, ImageDraw.Draw(img)


def dot(d, p, r, color):
    d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), color)


def strobe(size=(1760, 760), fov=17.5, eye=(1.35, 1.5, -9.2), aim=(1.35, .66, 0), poses=POSES):
    """The runner at several moments in one picture. Where a pose differs from the empty field, it is laid on top."""
    shots = [np.asarray(Image.open(io.BytesIO(v)).convert("RGB")).astype(float)
             for v in film(PAGE % (list(size), fov, list(eye), list(aim), [EMPTY, *poses])).values()]
    empty = shots[0]
    out = empty.copy()
    for s in shots[1:]:
        differs = Image.fromarray((np.abs(s - empty).max(2).clip(0, 60) * 4.25).astype(np.uint8)).filter(ImageFilter.MedianFilter(3))
        a = np.asarray(differs)[..., None] / 255
        a = np.clip(a * 3, 0, 1)
        out = out * (1 - a) + s * a
    return Image.fromarray(out.round().astype(np.uint8))


def cameras(t):
    """The field from straight above, to scale, with where each camera stood."""
    img, d = canvas(t)
    s = 1040 / np.ptp([*CAMERAS[:, 0], 0])
    ox, oy = 40 - s * CAMERAS[:, 0].min(), 745 - s * 0
    at = lambda x, y: (ox + s * x, oy - s * y)
    yd, deep = corner.YD, 160 / 3 * corner.YD
    d.rectangle((*at(-10 * yd, deep), *at(110 * yd, 0)), t["field"])
    for k in range(0, 101, 10):
        d.line((*at(k * yd, 0), *at(k * yd, deep)), t["mute"] if k == 0 else t["faint"], 5 if k == 0 else 3)
    for x, y, _ in CAMERAS:
        d.line((*at(x, y), *at(0, 0)), t["ink"], 4)
        px, py = at(x, y)
        d.rectangle((px - 17, py - 13, px + 17, py + 13), t["ink"])
    dot(d, at(0, 0), 17, t["accent"])
    return img.resize((W, H), Image.LANCZOS)


def joints(t, k=102):
    """The runner's 26 measured joints and the ball. Joints fewer than two cameras saw are faded."""
    img, d = canvas(t)
    X = RUNNER[k]
    eye, aim = X[J["pelvis"]] + [-1.2, 6, .6], X.mean(0)
    P = geom.P_of(*geom.look_at(eye, aim, 2500, (2 * W, 2 * H)))
    uv, b = geom.project(P, X)[0], geom.project(P, BALL[k][None])[0][0]
    sure = SEEN[k] >= 2
    for i, j in zip(BONES[::2], BONES[1::2]):
        i, j = J[i], J[j]
        d.line((*uv[i], *uv[j]), t["ink"] if sure[i] and sure[j] else t["faint"], 9)
    small = [J[n] for n in ("eye_l", "eye_r", "ear_l", "ear_r")]
    for i, (p, yes) in enumerate(zip(uv, sure)):
        dot(d, p, 7 if i in small else 13, t["ink"] if yes else t["faint"])
    dot(d, b, 26, t["accent"])
    return img.resize((W, H), Image.LANCZOS)


def clocks(t):
    """Lines from each camera to the ball: each at a different moment, then all at the same one. Drawn from the rebuilt path."""
    img, d = canvas(t)
    for q, (name, late) in enumerate((("wrong timing", (-5, 4, 7, -3)), ("right timing", (0, 0, 0, 0)))):
        half = Image.new("RGB", (W - 20, 2 * H), t["paper"])
        g, k = ImageDraw.Draw(half), KEY - 14
        c, s = np.array([W / 2 - 10, H - 40]), 330 / .55                          # from straight above, pixels for one meter
        at = lambda X: c + s * (X[:2] - BALL[k][:2]) * [1, -1]
        for C, shift in zip(CAMERAS, late):
            X = BALL[k + shift]
            u = (X - C)[:2] / np.linalg.norm((X - C)[:2])
            g.line((*at(X - [*u * 3, 0]), *at(X + [*u * 3, 0])), t["ink"], 5)
        if q:
            dot(g, at(BALL[k]), 26, t["accent"])
        g.rectangle((0, 2 * H - 90, W, 2 * H), t["paper"])
        g.text((0, 2 * H - 20), name, t["mute"], font(54, False), anchor="ls")
        img.paste(half, (q * (W + 20), 0))
    return img.resize((W, H), Image.LANCZOS)


def votes(t, w):
    """One tick for each of the 64 rebuilds, on three questions."""
    phone, gap = w < 1000, 104 if w > 1000 else 118
    img, d = canvas(t, w, 3 * gap + 60)
    left, step = (0, 2 * w / 64) if phone else (1330, (2 * w - 1330) / 64)
    for k, (name, n) in enumerate(VOTES):
        y = 2 * (30 + gap * k)
        if phone:
            d.text((0, y + 48), name, t["ink"], font(52, False), anchor="ls")
        else:
            d.text((0, y + 100), name, t["ink"], font(56, False), anchor="ls")
        d.text((2 * w if phone else 1290, y + (48 if phone else 100)), f"{n}", t["ink"], font(56), anchor="rs")
        top = y + (80 if phone else 44)
        for i in range(64):
            x = left + step * i
            d.rectangle((x, top, x + step * .6, top + 78), t["accent"] if i < n else t["faint"])
    x = left + step * (NEED - .2)
    for k in range(3):
        top = 2 * (30 + gap * k) + (80 if phone else 44)
        d.line((x, top - 14, x, top + 92), t["ink"], 6)
    d.text((x, 2 * (3 * gap + 60) - 12), f"{NEED} needed", t["ink"], font(52), anchor="rs")
    return img.resize((w, 3 * gap + 60), Image.LANCZOS)


def main():
    dive = strobe()
    tag(dive, "a real dive, drawn in 3D from its measurements", 28, dive.height - 28)
    small = strobe((720, 720), 29.0, (1.15, 1.5, -7.6), (1.15, .75, 0), (100, KEY))
    tag(small, "a real dive, drawn from its measurements", 20, small.height - 22, 30)
    for theme, t in THEMES.items():
        for phone in (False, True):
            w = 720 if phone else WIDE
            parts = [("Find the cameras", cameras(t)), ("Find the ball and the joints", joints(t)), ("Line up the clocks", clocks(t)),
                     ("Rebuild the play", small if phone else dive), ("Check the call", votes(t, w))]
            if phone:
                parts = [(n, p.resize((720, 540), Image.LANCZOS) if p.size == (W, H) else p) for n, p in parts]
            spots, y = [], 0
            for k, (_, p) in enumerate(parts):
                spots.append((k * (W + 40) if k < 3 and not phone else 0, y))
                y += p.height + 104 if phone or k > 1 else 0
            sheet = Image.new("RGB", (w, y - 40), t["paper"])
            d = ImageDraw.Draw(sheet)
            for k, ((name, p), (x, y)) in enumerate(zip(parts, spots)):
                d.text((x, y + 36), str(k + 1), t["accent"], font(34), anchor="ls")
                d.text((x + 34, y + 36), name, t["ink"], font(34), anchor="ls")
                sheet.paste(p, (x, y + 64))
            sheet.save(ROOT / f"docs/how-it-works-{'phone-' * phone}{theme}.webp", quality=88, method=6)


if __name__ == "__main__":
    main()

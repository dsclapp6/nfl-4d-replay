"""Make the website's sample clips: the included dive, moved infield, filmed on the 3D field by pretend
cameras.

    python tools/record_sample.py            then leave the browser tab it opens in front

Writes live.mp4, slow.mp4 and front.mp4 to web/sample, and sample.json with the marks a visitor would set, each a pixel
or so off.
The clips are computer drawings, and where everything is in them is known. The real dive is too close to call. Here every
step is INFIELD further from the sideline, and a foot that is down stays put, so this one is a clean touchdown.
"""
import io
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from replay4d import call, corner, geom  # noqa: E402
from replay4d.people import J, JOINTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE, SMALL, FPS = (960, 540), (640, 360), 30       # filmed at SIZE; the page works at SMALL
WHEN = (152, 181)                                   # live frames of the play
INFIELD = 1.0                                       # m
CAMERAS = {"live": dict(at=(4.5, -12, 4.5), aim=(1.6, 0.6, 0.7), f=2300, rate=1, yards=3),
           "slow": dict(at=(9, -5, 4), aim=(1.6, 0.7, 0.8), f=1500, rate=4, yards=3),
           "front": dict(at=(-5.5, -8, 2.2), aim=(1.4, 0.6, 0.7), f=2000, rate=3, yards=3)}
PAGE = """<style>body > :not(canvas) { display: none !important } canvas { width: %dpx !important; height: %dpx !important; position: static !important }</style>
<script>
const load = window.fetch;                          // as filmed: nothing is marked as guessed, and the marks are where browser.py expects them
window.fetch = async (url, o) => {
  const r = await load(url, o);
  if (!String(url).startsWith('plays/')) return r;
  const play = %s;
  play.ballSeen.fill(4); play.people.forEach((p) => p.seen.fill(4)); play.offset = %s; play.pylonHit = null;
  return new Response(JSON.stringify(play));
};
</script>
<script type="module">
while (!window.replay) await new Promise((r) => setTimeout(r, 100));
const { seek, camera, scene, play, renderer } = replay, [W, H] = %s;
replay.take(); camera.clearViewOffset(); scene.children.find((o) => o.known).visible = false;       // no ball path in the picture
renderer.setAnimationLoop(null); renderer.setPixelRatio(1); renderer.setSize(W, H, false);
for (const [i, c] of %s.entries()) {
  camera.fov = 360 / Math.PI * Math.atan(H / 2 / c.f); camera.aspect = W / H; camera.updateProjectionMatrix();
  camera.position.set(c.at[0], c.at[2], -c.at[1]); camera.lookAt(c.aim[0], c.aim[2], -c.aim[1]);
  for (let k = 0; k <= (%d - %d) * c.rate; k++) {
    seek((%d + k / c.rate - play.t[0]) / (play.t[1] - play.t[0]));
    renderer.render(scene, camera);
    await fetch('/frame/' + i + '/' + k, { method: 'POST', body: renderer.domElement.toDataURL('image/jpeg', 0.95) });
  }
}
await fetch('/done', { method: 'POST' });
document.body.textContent = 'Recorded. You can close this tab.';
</script>"""


def sample_play():
    play = json.loads((ROOT / "web/plays/pylon-dive-play-a.json").read_text())
    t = play["t"][0] + np.arange(play["n"]) * (play["t"][1] - play["t"][0])
    X = np.reshape(play["people"][0]["joints"], (play["n"], len(JOINTS), 3)) / 1000
    for side in "lr":                                # the measured feet slide and float a little while they are down; these don't
        toe = X[:, J[f"toe_{side}"]].copy()
        slow = np.linalg.norm(np.gradient(toe[:, :2], t, axis=0), axis=1) < 0.06
        for a, b in call.stretches((toe[:, 2] < 0.12) & slow & (t > WHEN[0]) & (t < play["zero"])):
            near = np.clip(np.arange(len(t)), a, b)
            shift = ([*toe[a:b + 1, :2].mean(0), call.TOE_HEIGHT] - toe[near]) * np.clip(1 - np.abs(np.arange(len(t)) - near) / 6, 0, 1)[:, None]
            for part, share in (("toe", 1), ("small_toe", 1), ("heel", 1), ("ankle", 1), ("knee", 0.5)):
                X[:, J[f"{part}_{side}"]] += share * shift
    X[:, :, 1] += INFIELD
    play["people"][0]["joints"] = (1000 * X).round().astype(int).ravel().tolist()
    play["ball"] = [[x, y + INFIELD, z] for x, y, z in play["ball"]]
    return play


def marks(cam, play, rng):
    """Where a careful visitor would put the dots, in the page's pixels."""
    k = SMALL[0] / SIZE[0]
    P = geom.P_of(*geom.look_at(cam["at"], cam["aim"], cam["f"] * k, SMALL))
    near = lambda X: (geom.project(P, np.atleast_2d(X).astype(float))[0] + rng.normal(0, 0.7, (len(np.atleast_2d(X)), 2))).round(1)
    far = lambda axis: next(u for L in (6, 5, 4, 3, 2, 1) for u in near(np.eye(3)[axis] * L) if (u > 8).all() and (u < np.array(SMALL) - 8).all())
    p, n = corner.PYLON / 2, (WHEN[1] - WHEN[0]) * cam["rate"]
    field = dict(zip(("top", "bottom", "yard"), near([[-p, -p, corner.PYLON_H], [-p, -p, 0], [cam["yards"] * corner.YD, corner.OFFSET0[1], 0]]).tolist()))
    field |= dict(goal=far(1).tolist(), side=far(0).tolist(), yards=cam["yards"])
    shown = np.linspace(0, n, 7).round().astype(int)
    t = (WHEN[0] + shown / cam["rate"] - play["t"][0]) / (play["t"][1] - play["t"][0])
    ball = near(np.array([np.interp(t, np.arange(play["n"]), b) for b in np.array(play["ball"]).T]).T)
    key = int(round((play["zero"] - WHEN[0]) * cam["rate"]))
    return dict(rate=cam["rate"], key=key, fieldFrame=key, marks=field, ball={int(f): b for f, b in zip(shown, ball.tolist())})


if __name__ == "__main__":
    import imageio_ffmpeg                            # here, so selfcheck.py can use sample_play() without them
    from PIL import Image
    from record_demo import film
    play = sample_play()
    out, rng = ROOT / "web/sample", np.random.default_rng(0)
    out.mkdir(exist_ok=True)
    shots = film(PAGE % (*SIZE, json.dumps(play), json.dumps(corner.OFFSET0), json.dumps(SIZE), json.dumps(list(CAMERAS.values())), WHEN[1], WHEN[0], WHEN[0]))
    for i, name in enumerate(CAMERAS):
        ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(FPS),
                               "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        for (j, _), jpeg in shots.items():
            if i == j:
                ff.stdin.write(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")).tobytes())
        ff.stdin.close()
        assert ff.wait() == 0
    (out / "sample.json").write_text(json.dumps([dict(file=f"{n}.mp4", **marks(c, play, rng)) for n, c in CAMERAS.items()]))
    print("wrote", ", ".join(f"{p.name} ({p.stat().st_size / 1e3:.0f} kB)" for p in sorted(out.iterdir())))

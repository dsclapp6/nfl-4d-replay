"""Film the opening page: demo/demo.mp4, demo/demo.webp and demo/still.jpg.

    pip install -r requirements-demo.txt
    python tools/record_demo.py            then leave the browser tab it opens in front

The tab draws every frame of the opening and of the two screens below it and sends them back here, so the video
shows what the page shows.
"""
import base64
import http.server
import io
import subprocess
import threading
import webbrowser
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZE, FPS = (1280, 720), 30
LOOP, STILL = (0.6, 8.6), 4.2                     # seconds of the video: the short loop, and the still
PAGE = """<script type="module">
const [W, H] = %s, FPS = %d;
while (document.body.dataset.act === 'load') await new Promise((r) => setTimeout(r, 100));
await document.fonts.load('800 99px "Big Shoulders"');
const { renderer, camera, controls, open, direct, draw, chapter, play } = replay, $ = (q) => document.querySelector(q);
Object.defineProperties(window, { innerWidth: { value: W }, innerHeight: { value: H } });
renderer.setAnimationLoop(null); renderer.setPixelRatio(1); replay.resize();
const page = Object.assign(document.createElement('canvas'), { width: W, height: H }), g = page.getContext('2d');
let k = 0;
async function shoot(lines, small) {
  camera.lookAt(controls.target); camera.updateMatrixWorld();
  draw();
  g.drawImage(renderer.domElement, 0, 0, W, H);
  if (lines.length) {
    const dim = g.createLinearGradient(0, 0, .55 * W, 0); dim.addColorStop(0, 'rgb(8 7 6 / .72)'); dim.addColorStop(1, 'rgb(8 7 6 / 0)');
    g.fillStyle = dim; g.fillRect(0, 0, W, H);
  }
  g.fillStyle = '#f4f0ea'; g.font = '800 118px "Big Shoulders"';
  lines.forEach((t, i) => g.fillText(t.toUpperCase(), 64, 150 + 102 * i));
  if (small) { g.font = '600 32px "Sofia Sans"'; g.fillText(small, 66, 166 + 102 * lines.length - 60); }
  const r = await fetch('/frame/0/' + k++, { method: 'POST', body: page.toDataURL('image/jpeg', .95) });
  if (!r.ok) throw new Error('stopped');
}
open();
for (let held = 0; held < 3 * FPS;) {                          // the opening, and three seconds on the call
  direct(1 / FPS);
  const act = document.body.dataset.act, call = act === 'call';
  await shoot({ run: [], stop: ['Stop time.'], walk: ['Stop time.', 'Walk', 'around it.'], call: [$('#verdict').textContent] }[act], call ? $('#margin').textContent : '');
  held += call;
}
for (const n of [1, 2]) {                                       // the two screens below it
  chapter(n); replay.land();
  const words = $(['#sight h2', '#measure h2'][n - 1]).textContent.split(' '), lines = [''];
  for (const w of words) { if ((lines.at(-1) + w).length > 11) lines.push(''); lines[lines.length - 1] += w + ' '; }
  for (let i = 0; i < 4 * FPS; i++) {
    const u = i / (4 * FPS);
    if (n === 2) { $('#wipe').value = .42 + .5 * (.5 - .5 * Math.cos(2 * Math.PI * u)); $('#wipe').dispatchEvent(new Event('input')); }
    else camera.position.sub(controls.target).applyAxisAngle(camera.up, .3 / (4 * FPS)).add(controls.target);
    await shoot(lines);
  }
}
await fetch('/done', { method: 'POST' });
document.body.textContent = 'Recorded. You can close this tab.';
</script>"""


def film(page):
    """Open the page with `page` added to it and collect the JPEGs it posts to /frame/<i>/<k>: {(i, k): bytes}."""
    frames, done = {}, threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a):
            super().__init__(*a, directory=ROOT / "web")

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/":
                return super().do_GET()
            html = (ROOT / "web" / "index.html").read_text().replace("</body>", page + "</body>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode())

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/done":
                done.set()
            else:
                frames[tuple(map(int, self.path.split("/")[2:]))] = base64.b64decode(data.split(b",")[1])
            self.send_response(204)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(url, flush=True)
    webbrowser.open(url)
    done.wait()

    server.shutdown()
    return dict(sorted(frames.items()))


def main():
    images = [Image.open(io.BytesIO(v)).convert("RGB") for v in film(PAGE % (list(SIZE), FPS)).values()]
    out = ROOT / "demo"
    out.mkdir(exist_ok=True)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE,
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(out / "demo.mp4")], stdin=subprocess.PIPE)
    for img in images:
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    assert ff.wait() == 0
    loop = [img.resize((800, 450), Image.LANCZOS) for img in images[int(LOOP[0] * FPS):int(LOOP[1] * FPS):2]]
    loop[0].save(out / "demo.webp", save_all=True, append_images=loop[1:], duration=2000 // FPS, loop=0, quality=62, method=4)
    images[int(STILL * FPS)].save(out / "still.jpg", quality=90)
    images[int(STILL * FPS)].save(ROOT / "web" / "still.jpg", quality=85)
    for f in ("demo.mp4", "demo.webp", "still.jpg"):
        print(f"{f}: {(out / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

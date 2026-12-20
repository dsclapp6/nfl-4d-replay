"""Film the viewer: demo/demo.mp4, demo/demo.webp and demo/still.jpg.

    pip install -r requirements-demo.txt
    python tools/record_demo.py            then leave the browser tab it opens in front

The tab renders every frame of the camera moves below and sends it back here, so the video shows exactly what
the viewer shows and nothing else.
"""
import base64
import http.server
import io
import json
import subprocess
import threading
import webbrowser
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE, FPS = (1280, 720), 30
# Each move: caption, seconds, live frames from the key moment (start, end), camera (eye, target) at start and end.
MOVES = [
    ("A real dive at the pylon, rebuilt in 3D from broadcast replays. Stripes: estimated", 5, (-24, 10), ((5.6, 2.4, -6.6), (1.6, 0.7, 0)), ((2.0, 1.4, -4.2), (0.5, 0.5, 0))),
    ("The same moment from a camera that never existed", 6, (-12, 8), ((-4.6, 1.5, 1.4), (0.8, 0.6, 0)), ((-2.2, 0.75, 1.5), (0.3, 0.45, 0))),
    ("Time stopped as the ball reaches the pylon", 6, (0, 0), ((-2.2, 0.75, 1.5), (0.3, 0.45, 0)), ((1.2, 1.5, -3.6), (0.5, 0.5, 0))),
    ("Measured joints: green from two or more cameras, amber estimated", 5, (-20, 8), ((3.4, 2.0, -4.6), (1.0, 0.7, 0)), ((1.4, 1.4, -4.2), (0.4, 0.5, 0))),
    ("{call}", 4, (8, 14), ((1.4, 1.4, -4.2), (0.4, 0.5, 0)), ((0.0, 2.5, -3.2), (0.3, 0.3, 0))),
]
SKELETON, STILL, LOOP = 3, (1, 0.62), (1, 2)      # moves: shows joints; the still (move, how far in); the short loop
PAGE = """<style>body > :not(canvas) { display: none !important } canvas { width: %dpx !important; height: %dpx !important; position: static !important }</style>
<script type="module">
const moves = %s, W = %d, H = %d, FPS = %d;
while (!window.replay) await new Promise((r) => setTimeout(r, 100));
const { seek, camera, scene, play, renderer } = replay;
renderer.setAnimationLoop(null); renderer.setPixelRatio(1); renderer.setSize(W, H, false);
camera.fov = 42; camera.aspect = W / H; camera.updateProjectionMatrix();
const skeleton = document.getElementById('skeleton'), key = (play.zero - play.t[0]) / (play.t[1] - play.t[0]);
let n = 0;
for (const [i, [, seconds, time, a, b]] of moves.entries()) {
  if (skeleton.checked !== (i === %d)) skeleton.click();
  if (i === %d) document.querySelector('#people input').value = 0.35; else document.querySelector('#people input').value = 1;
  document.querySelector('#people input').dispatchEvent(new Event('input'));
  for (let k = 0; k < seconds * FPS; k++) {
    const u = k / (seconds * FPS - 1), e = u * u * (3 - 2 * u), mix = (p, q) => p.map((v, j) => v + (q[j] - v) * e);
    seek(key + (time[0] + (time[1] - time[0]) * u) / (play.t[1] - play.t[0]));
    camera.position.set(...mix(a[0], b[0])); camera.lookAt(...mix(a[1], b[1]));
    renderer.render(scene, camera);
    const r = await fetch('/frame/' + i + '/' + k, { method: 'POST', body: renderer.domElement.toDataURL('image/jpeg', 0.95) });
    if (!r.ok) throw new Error('stopped');
  }
}
await fetch('/done', { method: 'POST' });
document.body.textContent = 'Recorded. You can close this tab.';
</script>"""


def caption(img, text):
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default(30)
    box = draw.textbbox((0, 0), text, font=font)
    x, y = 40, SIZE[1] - 74
    draw.rectangle((x - 16, y - 12, x + box[2] + 16, y + box[3] + 12), fill=(13, 18, 16, 215))
    draw.text((x, y), text, font=font, fill=(242, 244, 243, 255))
    return img


def film(page):
    """Open the viewer with `page` added to it and collect the JPEGs it posts to /frame/<i>/<k>: {(i, k): bytes}."""
    frames, done = {}, threading.Event()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a):
            super().__init__(*a, directory=ROOT / "web")

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path != "/":
                return super().do_GET()
            html = (ROOT / "web" / "viewer.html").read_text().replace("</body>", page + "</body>")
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
    frames = film(PAGE % (*SIZE, json.dumps(MOVES), *SIZE, FPS, SKELETON, SKELETON))
    call = json.loads((ROOT / "web/plays/pylon-dive-play-a.json").read_text())["call"]["title"]
    out = ROOT / "demo"
    out.mkdir(exist_ok=True)
    images = {k: Image.open(io.BytesIO(v)).convert("RGB") for k, v in frames.items()}
    assert len(images) == sum(m[1] * FPS for m in MOVES)
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE,
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(out / "demo.mp4")], stdin=subprocess.PIPE)
    for (move, _), img in images.items():
        ff.stdin.write(np.asarray(caption(img.copy(), MOVES[move][0].format(call=f"The call: {call.lower()}"))).tobytes())
    ff.stdin.close()
    assert ff.wait() == 0
    loop = [img.resize((800, 450), Image.LANCZOS) for (move, k), img in images.items() if move in LOOP and k % 2 == 0]
    loop[0].save(out / "demo.webp", save_all=True, append_images=loop[1:], duration=2000 // FPS, loop=0, quality=62, method=4)
    images[STILL[0], int(STILL[1] * MOVES[STILL[0]][1] * FPS)].save(out / "still.jpg", quality=90)
    for f in ("demo.mp4", "demo.webp", "still.jpg"):
        print(f"{f}: {(out / f).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Draws a play on the website's 3D field in a hidden browser and hands back the pictures."""
import functools
import http.server
import io
import json
import sys
import threading
from pathlib import Path
import numpy as np
from PIL import Image

WEB = Path(__file__).resolve().parent.parent / "web"
GPU = ["--enable-gpu"] + ["--use-angle=metal"] * (sys.platform == "darwin")
PAGE = """<!doctype html><body style="margin:0"><canvas id="c"></canvas><script type="module">
import * as THREE from './vendor/three.module.js';
import { makeReplay } from './replay.js';
window.replay = await makeReplay(document.getElementById('c'));
const { camera, renderer, scene } = replay;
/** Stand exactly where a solved camera stood: P turns field meters into pixels of a w by h picture. */
function stand(P, w, h) {
  const m = P.map((r) => [r[0], r[2], -r[1], r[3]]);                                   // field axes to scene axes
  const near = 0.05, far = 1200, size = Math.hypot(...m[2].slice(0, 3));
  const [a, b, c] = m.map((r) => r.map((v) => v / size)), z = (near + far) / (far - near), q = -2 * far * near / (far - near);
  // Row by row: across, up, depth, distance. What three.js calls the projection takes the place of both of its own matrices.
  const M = new THREE.Matrix4().set(...a.map((v, i) => 2 / w * (v + 0.5 * c[i]) - c[i]), ...b.map((v, i) => c[i] - 2 / h * (v + 0.5 * c[i])), ...c.map((v, i) => z * v + (i === 3 ? q : 0)), ...c);
  // Lighting needs the eye and the way it looks, so split off a real camera pose and keep the rest as its projection.
  const A = new THREE.Matrix3().set(...a.slice(0, 3), ...b.slice(0, 3), ...c.slice(0, 3)), eye = new THREE.Vector3(-a[3], -b[3], -c[3]).applyMatrix3(A.invert());
  camera.position.copy(eye); camera.up.set(0, 1, 0); camera.lookAt(eye.clone().add(new THREE.Vector3(...c.slice(0, 3))));
  camera.updateMatrixWorld();
  camera.projectionMatrix.copy(M).multiply(camera.matrixWorld);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}
window.shoot = (jobs, W, H) => jobs.map(({ at, views, bare, fade }) => {
  // each job: one picture, the average of a few moments while the shutter is open
  const mix = Object.assign(document.createElement('canvas'), { width: W, height: H }), g = mix.getContext('2d');
  at.forEach((k, i) => {
    replay.show(k);
    if (fade != null) for (const p of replay.people) if (p.figure.mesh.visible) p.figure.fade(Math.min(fade, p.figure.materials[0].opacity));      // see-through players, so nothing hides the ball
    if (bare) scene.children.find((o) => o.isGroup && o.name === 'ball').visible = false;
    if (views[i].P) { stand(views[i].P, ...views[i].size); renderer.render(scene, camera); g.globalAlpha = 1 / (i + 1); g.drawImage(renderer.domElement, 0, 0); return; }
    const [eye, aim, fov] = views[i];
    camera.fov = fov; camera.aspect = W / H; camera.updateProjectionMatrix();
    camera.position.set(eye[0], eye[2], -eye[1]); camera.lookAt(aim[0], aim[2], -aim[1]);
    renderer.render(scene, camera);
    g.globalAlpha = 1 / (i + 1); g.drawImage(renderer.domElement, 0, 0);
  });
  return mix.toDataURL('image/png');
});
window.ready = true;
</script>"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path != "/film":
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(PAGE.encode())


def serve():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=WEB))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/"


def film(play, jobs, size, trail=False):
    """jobs: [dict(at=[sample, ...], views=[(eye, aim, fov), ...])], one per picture. Yields (h, w, 3) arrays, RGB.
    A view may also be dict(P=3x4 camera matrix, size=(w, h) of its picture), to stand exactly where a camera stood."""
    import base64
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(args=GPU)
        page = browser.new_page()
        wrong = []
        page.on("pageerror", lambda e: wrong.append(str(e)))
        page.on("console", lambda m: m.type == "error" and wrong.append(m.text))
        page.goto(serve() + "film")
        while not page.evaluate("window.ready"):
            assert not wrong, wrong
            page.wait_for_timeout(100)
        page.evaluate("([play, W, H, trail]) => { replay.load(play); replay.resize(W, H, 1); if (replay.trail) replay.trail.visible = trail; }",
                      [json.loads(json.dumps(play)), *size, trail])
        for i in range(0, len(jobs), 8):
            for url in page.evaluate("([jobs, W, H]) => shoot(jobs, W, H)", [jobs[i:i + 8], *size]):
                yield np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))
            assert not wrong, wrong
        browser.close()

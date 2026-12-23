// The 3D replay of one play: the field, the runner, the ball, and the cameras to watch from.
//   const replay = await makeReplay(canvas); replay.load(play); replay.show(sample); replay.look('goal')
// `play` is what replay4d/export.py writes. A sample is one solved moment, half a live film frame apart.
import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { Figure, JOINTS, shod } from './figure.js';
import { buildBeam } from './beam.js';
import { buildBall, buildField, buildLight, buildPylon, buildStands } from './field.js';

const COLORS = { skin: '#8a5a3c', jersey: '#1d4a94', pants: '#c9ccd0', sock: '#e6e7e8', shoe: '#1b1c1e', glove: '#e9eaeb', helmet: '#1d4a94', number: '#f2f3f4' };
const J3 = JOINTS.length * 3, HIP = 3 * JOINTS.indexOf('pelvis');
const GRIP = 0.155, HELD = 0.32;                                // m from the wrist to the middle of a held ball, and how near a measured ball counts as held
const SOLE = 0.02;                                              // m of shoe beyond the toe joint, as in call.py
const PYLON = [0.1016, 0.4572];                                 // m: how wide and how tall the pylon is
const FALL = 7;                                                 // live frames the pylon takes to go down. The fall is drawn, not measured
const clamp = THREE.MathUtils.clamp, smooth = (u) => u * u * (3 - 2 * u);

/** The fixed places to watch from, around the pylon. a: the play's side; ball: where the ball is. */
const near = (b) => Math.min(1.5, Math.max(-1.4, b.x * 0.6));       // beside the goal line, a little toward the ball
const VIEWS = {
  moment: { eye: (s, b) => [b.x / 2, 1.9, s * 4.6], aim: (s, b) => [b.x / 2, 0.45, 0], fov: 38 },
  shoe: { eye: (s, b, toe) => [toe.x - 2.6, 0.8, toe.z * 0.4], aim: (s, b, toe) => [toe.x, 0.4, toe.z * 0.7], fov: 36 },
  through: { eye: (s, b) => [-2.6, 1.5, b.z + s * 0.5], aim: (s, b) => [0.3, 0.4, b.z / 2], fov: 38 },
  goal: { eye: (s, b) => [near(b), 0.75, s * 4.9], aim: (s, b) => [near(b), 0.5, 0], fov: 38 },
  above: { eye: (s, b) => [b.x + 0.01, 8.2, b.z], aim: (s, b) => [b.x, 0, b.z], fov: 34 },
  ball: { eye: (s, b) => [b.x + 1.9, 1.35, b.z + s * 2.2], aim: (s, b) => [b.x + 0.35, Math.max(0.3, b.y * 0.9), b.z - s * 0.25], fov: 42 },
};

export async function makeReplay(canvas, { small = false } = {}) {
  const [body, helmet] = await Promise.all([fetch('assets/body.json').then((r) => r.json()).then(shod), new GLTFLoader().loadAsync('assets/helmet.glb').then((g) => g.scene)]);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;                        // drawn again only when something on the field moves
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 16 / 9, 0.05, 1200);
  scene.fog = new THREE.Fog('#a9bccb', 120, 700);
  scene.environment = shine(renderer);
  scene.environmentIntensity = 0.45;

  const ball = buildBall();
  ball.name = 'ball';
  scene.add(ball);
  const beam = buildBeam();
  scene.add(beam);

  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, maxPolarAngle: Math.PI / 2 - 0.02, minDistance: 1.2, maxDistance: 30, enablePan: false, enableZoom: false });
  canvas.style.touchAction = 'pan-y';                           // a sideways drag turns the replay, an upward one scrolls the page

  let sure = 2;                                                 // cameras that must have seen a thing for it to count as measured. A play filmed from one side only says 1
  let play, set, people = [], pylon, trail, plane, ruler, view = 'free', at = 0, dirty = true, glide = null, footage = 0;
  controls.addEventListener('change', () => { dirty = true; });
  controls.addEventListener('start', () => { if (view !== 'free') { view = 'free'; glide = null; api.onview?.('free'); } });
  const place = ([x, y, z]) => new THREE.Vector3(x, z, -y), spot = new THREE.Vector3();

  function load(next) {
    if (set) { set.traverse((o) => { o.geometry?.dispose(); [o.material].flat().forEach((m) => m?.dispose()); }); set.removeFromParent(); }
    play = next;
    sure = play.sure ?? 2;
    scene.add(set = new THREE.Group());
    pylon = buildPylon(play.side, play.pylon ?? undefined);
    set.add(buildField(play.offset, play.side, small, play.field), buildLight(small, play.side, play.field?.cloudy), buildStands(play.side), pylon);
    people = play.people.map((p) => {
      const n = play.n, figure = new Figure(body, helmet, { ...COLORS, ...play.colors, ...p.colors }, p.number), path = new Float32Array(p.joints.length), guess = new Float32Array(p.seen.length);
      for (let i = 0; i < path.length; i += 3) { path[i] = p.joints[i] / 1000; path[i + 1] = p.joints[i + 2] / 1000; path[i + 2] = -p.joints[i + 1] / 1000; }
      for (let i = 0; i < guess.length; i++) {                  // averaged over a few moments, so a part fades instead of flickering
        let sum = 0, count = 0;
        for (let q = i - 5 * JOINTS.length; q <= i + 5 * JOINTS.length; q += JOINTS.length) if (q >= 0 && q < n * JOINTS.length) { sum += p.seen[q] < sure; count++; }
        guess[i] = sum / count;
      }
      set.add(figure.mesh);
      return { ...p, figure, path, guess, points: new Float32Array(J3), now: new Float32Array(JOINTS.length) };
    });
    // The ball's measured path, and the upright plane over the goal line that it has to reach.
    const known = play.ball.map((p, i) => [place(p), i]).filter(([, i]) => play.ballSeen[i] >= sure);
    trail = null;
    if (known.length > 3) {
      const curve = new THREE.CatmullRomCurve3(known.map(([p]) => p)), far = curve.getLengths(known.length - 1);
      set.add(trail = new THREE.Mesh(new THREE.TubeGeometry(curve, 300, 0.008, 6), new THREE.MeshBasicMaterial({ color: '#ffd23e', transparent: true, opacity: 0.9, depthWrite: false })));
      trail.known = known.map(([, i], k) => [i, far[k] / far.at(-1)]);
    }
    const sheet = new THREE.MeshBasicMaterial({ color: '#6fc3f2', transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }), edge = new THREE.MeshBasicMaterial({ color: '#6fc3f2' });
    set.add(plane = new THREE.Group());
    plane.visible = false;
    for (const [w, h, y, z, material] of [[4, 1.6, 0.8, 2, sheet], [4, 0.03, 0.03, 2, edge], [0.03, 1.6, 0.8, 0, edge], [4, 0.03, 1.6, 2, edge]]) {      // the sheet, and its edges: from the side only those show
      const part = new THREE.Mesh(new THREE.BoxGeometry(material === sheet ? 0.002 : 0.03, h, w), material);
      part.position.set(0, y, -play.side * z);
      plane.add(part);
    }
    ruler = null;
    if (play.deciding) {                                        // from the ball to the goal line or the pylon, or from the shoe to the sideline, when the call is decided
      const k = clamp((play.deciding.t - play.t[0]) / (play.t[1] - play.t[0]), 0, play.n - 1.001), s = play.side;
      const toe = play.deciding.shoe && toeAt(k), b = toe ? toe.clone().setZ(toe.z + s * SOLE) : moment(play.ball, Math.floor(k), k % 1);
      const to = toe ? b.clone().setZ(0) : play.deciding.short ? new THREE.Vector3(0, b.y, b.z) : new THREE.Vector3(clamp(b.x, -PYLON[0], 0), clamp(b.y, 0, PYLON[1]), s > 0 ? clamp(b.z, 0, PYLON[0]) : clamp(b.z, -PYLON[0], 0));
      const from = toe ? b : b.clone().add(to.clone().sub(b).setLength(Math.min(play.deciding.short ? 0.085 : 0.1, b.distanceTo(to))));
      ruler = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, from.distanceTo(to), 8), new THREE.MeshBasicMaterial({ color: '#ffd23e', depthTest: false, transparent: true }));
      ruler.position.lerpVectors(from, to, 0.5);
      ruler.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
      ruler.renderOrder = 9; ruler.visible = false;
      set.add(ruler);
    }
    show(at = 0);
  }

  /** The toe that the call hangs on, just above the ground. */
  function toeAt(at) {
    const i = Math.floor(at), start = J3 * i + 3 * JOINTS.indexOf(play.deciding.shoe), path = people[0].path, toe = new THREE.Vector3().fromArray(path, start).lerp(new THREE.Vector3().fromArray(path, start + J3), at - i);
    return toe.setY(0.02);
  }

  // Between two solved moments everything follows a smooth curve through the moments around them.
  const curve = (p, q, r, s, f) => q + f / 2 * (r - p + f * (2 * p - 5 * q + 4 * r - s + f * (3 * (q - r) + s - p)));
  const between = (a, k, f, i) => curve(a[Math.max(k - 1, 0)][i], a[k][i], a[k + 1][i], a[Math.min(k + 2, a.length - 1)][i], f);
  const moment = (a, k, f) => place([0, 1, 2].map((i) => between(a, k, f, i)));

  /** Puts everything where it was at one sample, which may fall between two solved moments. */
  function show(sample) {
    const here = at = clamp(sample, 0, play.n - 1);
    const k = Math.min(Math.floor(at), play.n - 2), f = at - k, near = Math.round(at);
    spot.copy(moment(play.ball, k, f));
    people.forEach((p, who) => {
      const at = who ? here : clamp(here, p.from, p.to), k = Math.min(Math.floor(at), play.n - 2), f = at - k;
      const before = J3 * Math.max(k - 1, 0), now = J3 * k, next = now + J3, after = J3 * Math.min(k + 2, play.n - 1);
      for (let i = 0; i < J3; i++) p.points[i] = curve(p.path[before + i], p.path[now + i], p.path[next + i], p.path[after + i], f);
      for (let i = 0; i < JOINTS.length; i++) p.now[i] = p.guess[k * JOINTS.length + i] * (1 - f) + p.guess[(k + 1) * JOINTS.length + i] * f;
      let held = null;
      if (who === 0 && play.ballSeen[near]) {                   // a ball in the hand is drawn in the hand, a few cm from where it was measured
        const wrist = ['wrist_l', 'wrist_r'].map((n) => new THREE.Vector3().fromArray(p.points, 3 * JOINTS.indexOf(n))).sort((a, b) => a.distanceTo(spot) - b.distanceTo(spot))[0];
        const gap = wrist.distanceTo(spot);
        if (gap < HELD && play.ballAxis) held = spot.clone();     // its outline was fitted, so it stays exactly where it was seen
        else if (gap < HELD) held = spot.sub(wrist).multiplyScalar(GRIP / Math.max(gap, 1e-3)).add(wrist).clone();
      }
      p.figure.pose(p.points, p.now, held);
      p.figure.fade(who ? clamp(Math.min(at - p.from, p.to - at) / 4 + 0.25, 0, 1) : Number(Math.abs(at - here) < 4));      // others fade in and out where the cameras pick them up and lose them; the runner holds still for the odd frame at either end
    });
    ball.position.copy(spot);
    const j = people[0].figure.joints, side = j.wrist_l.distanceTo(spot) < j.wrist_r.distanceTo(spot) ? 'l' : 'r';
    const across = new THREE.Vector3().subVectors(j[`wrist_${side}`], j[`elbow_${side}`]).cross(new THREE.Vector3(0, 1, 0));
    if (play.ballAxis) ball.lookAt(spot.clone().add(moment(play.ballAxis, k, f)));
    else if (across.lengthSq() > 1e-4) ball.lookAt(spot.clone().add(across));
    beam.visible = Boolean(play.ballAxis) && play.ballSeen[near] >= sure;
    if (beam.visible) beam.place(spot, moment(play.ballAxis, k, f).normalize(), play.ballRange?.[near]);
    ball.traverse((o) => { if (o.isMesh) o.material.opacity = play.ballSeen[near] < sure ? 0.5 : 1; });
    ball.visible = play.ballSeen[near] > 0;                     // never show a ball nobody saw
    if (trail) {
      const i = trail.known.findLastIndex(([m]) => m <= at);
      trail.geometry.setDrawRange(0, i < 0 ? 0 : 36 * Math.round(300 * trail.known[i][1]));
    }
    const fall = play.pylonDown == null ? 0 : clamp((play.t[0] + at * (play.t[1] - play.t[0]) - play.pylonDown) / FALL, 0, 1);
    pylon.rotation.z = fall * fall * Math.PI / 2;
    renderer.shadowMap.needsUpdate = dirty = true;
  }

  /** Where the camera of the current view stands now: [eye, aim, fov]. */
  function stand() {
    if (view === 'broadcast') {                                 // the camera that filmed the clip on the left, as it was solved
      const c = play.clips[footage], i = clamp(at - c.first, 0, c.eye.length - 1), k = Math.min(Math.floor(i), c.eye.length - 2), f = i - k;
      return [moment(c.eye, k, f), moment(c.aim, k, f), c.fov[k] * (1 - f) + c.fov[k + 1] * f];
    }
    const v = VIEWS[view !== 'moment' ? view : play.deciding?.shoe ? 'shoe' : play.deciding?.short ? 'moment' : 'through'], b = moment(play.ball, Math.min(Math.floor(at), play.n - 2), at - Math.min(Math.floor(at), play.n - 2));
    const wide = clamp(1.5 / camera.aspect, 1, 1.6), toe = v === VIEWS.shoe && toeAt(Math.min(at, play.n - 1.001)), aim = new THREE.Vector3(...v.aim(play.side, b, toe));
    return [new THREE.Vector3(...v.eye(play.side, b, toe)).sub(aim).multiplyScalar(wide).add(aim), aim, v.fov];
  }

  function look(name, seconds = 0.9) {
    view = name;
    if (name === 'free') return;
    if (seconds && !matchMedia('(prefers-reduced-motion: reduce)').matches) glide = { t: 0, seconds, eye: camera.position.clone(), aim: controls.target.clone(), fov: camera.fov };
    else glide = null;
    dirty = true;
  }

  function aim(dt) {
    if (view === 'free') return controls.update();
    const [eye, to, fov] = stand();
    if (glide) {                                                // swings round the target instead of cutting through the players
      glide.t = Math.min(1, glide.t + dt / glide.seconds);
      const e = smooth(glide.t), a = new THREE.Spherical().setFromVector3(glide.eye.clone().sub(glide.aim)), b = new THREE.Spherical().setFromVector3(eye.clone().sub(to));
      const turn = Math.atan2(Math.sin(b.theta - a.theta), Math.cos(b.theta - a.theta));
      controls.target.lerpVectors(glide.aim, to, e);
      camera.position.setFromSphericalCoords(a.radius * (b.radius / a.radius) ** e, a.phi + (b.phi - a.phi) * e, a.theta + turn * e).add(controls.target);
      camera.fov = glide.fov + (fov - glide.fov) * e;
      if (glide.t === 1) glide = null;
      dirty = true;
    } else { camera.position.copy(eye); controls.target.copy(to); camera.fov = fov; }
    camera.updateProjectionMatrix();
    camera.lookAt(controls.target);
  }

  function resize(w, h, ratio = Math.min(devicePixelRatio, small ? 1.5 : 2)) {
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    dirty = true;
  }

  let before = 0;
  /** Draws the scene if anything changed. Returns whether it did. */
  function draw(now = performance.now()) {
    const dt = Math.min(0.1, (now - before) / 1000);
    before = now;
    aim(dt);
    if (!dirty) return false;
    dirty = false;
    plane.visible = view === 'goal' || view === 'free' || !!ruler?.visible;
    renderer.render(scene, camera);
    return true;
  }

  const api = { load, show, look, draw, resize, scene, camera, controls, renderer, beam, ball,
    get view() { return view; }, get people() { return people; }, get trail() { return trail; }, set footage(i) { footage = i; dirty = true; },
    /** The line that shows the deciding distance: on or off. */
    set measuring(on) { if (ruler) { ruler.visible = on; dirty = true; } },
    /** Turn the camera with the keyboard: degrees to the side, and up. */
    turn(side, up) {
      if (view !== 'free') { view = 'free'; glide = null; api.onview?.('free'); }
      const s = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
      s.theta += side * Math.PI / 180; s.phi = clamp(s.phi - up * Math.PI / 180, 0.05, controls.maxPolarAngle);
      camera.position.setFromSpherical(s).add(controls.target);
      dirty = true;
    } };
  return api;
}

/** A bright sky over grass, for the shine on helmets and the ball. */
function shine(renderer) {
  const room = new THREE.Scene(), at = (m, x, y, z) => { m.position.set(x, y, z); room.add(m); };
  at(new THREE.Mesh(new THREE.SphereGeometry(40, 24, 12), new THREE.MeshBasicMaterial({ color: '#8fb0d4', side: THREE.BackSide })), 0, 0, 0);
  at(new THREE.Mesh(new THREE.CylinderGeometry(40, 40, 0.1), new THREE.MeshBasicMaterial({ color: '#34502a' })), 0, -4, 0);
  const sun = new THREE.MeshBasicMaterial({ color: '#fff3dc' });
  sun.color.multiplyScalar(30);
  at(new THREE.Mesh(new THREE.SphereGeometry(2.4), sun), 20, 24, 18);
  const made = new THREE.PMREMGenerator(renderer), map = made.fromScene(room, 0.03).texture;
  made.dispose();
  return map;
}

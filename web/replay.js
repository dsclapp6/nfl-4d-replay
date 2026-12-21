// The replay: it opens on the dive at real speed, stops time as the ball meets the pylon, swings the camera
// round it, lets the dive finish and shows the call. After that, or at the first touch, it belongs to the visitor.
import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { Figure, JOINTS, shod } from './figure.js';
import { margin } from './margin.js';
import { buildField, buildLights, buildPylon, placeStadium } from './field.js';

const $ = (id) => document.getElementById(id);
const COLORS = {
  carrier: { skin: '#7d5b45', jersey: '#aeaba6', pants: '#8f8c88', sock: '#aeaba6', shoe: '#23211f', glove: '#a5a29d', helmet: '#c4c1bc' },
  other: { skin: '#7d5b45', jersey: '#2b2a29', pants: '#4c4a48', sock: '#2b2a29', shoe: '#1a1919', glove: '#3a3837', helmet: '#232221' },
};
const WORDS = { Touchdown: 'Touchdown', 'No touchdown': 'No touchdown', Undetermined: 'Too close' };
const BONES = 'neck head_top neck shoulder_l neck shoulder_r shoulder_l elbow_l elbow_l wrist_l shoulder_r elbow_r elbow_r wrist_r neck pelvis pelvis hip_l pelvis hip_r hip_l knee_l knee_l ankle_l hip_r knee_r knee_r ankle_r ankle_l toe_l ankle_r toe_r'.split(' ').map((k) => JOINTS.indexOf(k));
const J3 = JOINTS.length * 3, HIP = 3 * JOINTS.indexOf('pelvis');
const small = Math.min(screen.width, screen.height) < 700 || (navigator.deviceMemory ?? 8) < 4;
const calm = matchMedia('(prefers-reduced-motion: reduce)');
const clamp = THREE.MathUtils.clamp, smooth = (u) => u * u * (3 - 2 * u);

// Camera positions round the pylon: [degrees around, meters away, eye height, aim x, aim y, aim z].
// 0 degrees looks from the field of play along the sideline, 90 from out of bounds, 180 from the end zone.
const OPEN = [[148, 5.4, 0.6, 0.9, 0.75, 0], [156, 3.4, 0.45, 0.35, 0.6, 0.1]];           // the run-in
const SWING = [OPEN[1], [225, 3.1, 0.7, 0.35, 0.6, 0.1], [310, 3.4, 1.6, 0.45, 0.6, 0.15], [400, 3.3, 1.2, 0.45, 0.55, 0.2], [480, 3.5, 0.75, 0.3, 0.5, 0.25]];
const LANDING = [SWING.at(-1), [502, 4.9, 1.25, -0.35, 0.35, 0.9]];
const SIGHT = [400, 8, 3.8, 0.3, 0.6, 0], CLOSE = [405, 3.6, 1.2, 0, 0.85, 0];         // the two screens below
const RUN = 1.5, TURN = 7, SLOW = 0.22;                                                   // seconds at full speed, seconds stopped, speed of the landing

const toScene = ([x, y, z]) => new THREE.Vector3(x, z, -y);
function along(keys, u) {                                       // a smooth path through camera positions
  const x = u * (keys.length - 1), i = Math.min(keys.length - 2, Math.floor(x)), f = x - i, at = (k) => keys[clamp(k, 0, keys.length - 1)];
  return keys[0].map((_, n) => {
    const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)].map((k) => k[n]);
    return b + f * ((c - a) / 2 + f * (a - 2.5 * b + 2 * c - d / 2 + f * (1.5 * (b - c) + (d - a) / 2)));
  });
}
function place([deg, away, high, x, y, z]) {
  const a = THREE.MathUtils.degToRad(deg), aim = new THREE.Vector3(x, y, z);
  return [new THREE.Vector3(aim.x + away * Math.cos(a), high, aim.z + away * Math.sin(a)), aim];
}

let kit, play = null, people = [], at = 0, first = 0, last = 1, key = 0, end = 0, mixed = 0;
let mode = 'free', clock = 0, playing = false, glide = null, dirty = true, wipe = null, act = '', section = 0;
let renderer, scene, camera, controls, field, pylon, ball, trail, rays, wire, knobs, parts, cut = [0];

async function fetchKit() {
  const gltf = new GLTFLoader(), jobs = [fetch('assets/body.json').then((r) => r.json()), gltf.loadAsync('assets/helmet.glb'), gltf.loadAsync('assets/ball.glb'), gltf.loadAsync('assets/stadium.glb')];
  const [body, helmet, ballModel, stadium] = await Promise.all(jobs);
  return { body: shod(body), helmet: helmet.scene, ball: ballModel.scene, stadium: stadium.scene };
}

function build() {
  const canvas = $('view');
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 1.75 : 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;                        // drawn again only when something on the field moves
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
  scene = new THREE.Scene();
  scene.background = new THREE.Color('#0c0b0a');
  scene.fog = new THREE.Fog('#0c0b0a', 30, 230);
  scene.environment = reflections();
  scene.environmentIntensity = 0.35;
  pylon = buildPylon();
  scene.add(buildLights(small), placeStadium(kit.stadium, small), pylon);

  ball = new THREE.Group();
  kit.ball.scale.setScalar(0.28 / 16.5);                        // the model's long axis is z, 16.5 units
  kit.ball.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.material.transparent = true; if (o.material.color.getHSL({}).l < 0.4) o.material.color.set('#5b2f1a'); } });
  ball.add(kit.ball);
  scene.add(ball);

  rays = new THREE.Group(); rays.visible = false;
  parts = new THREE.Group(); parts.visible = false;
  scene.add(rays, parts);
  camera = new THREE.PerspectiveCamera(38, 1, 0.05, 400);
  controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, maxPolarAngle: Math.PI / 2 - 0.03, minDistance: 1.2, maxDistance: 30, enablePan: false, enableZoom: false });
  canvas.style.touchAction = 'pan-y';                           // a sideways drag turns the replay, an upward one scrolls the page
  canvas.addEventListener('wheel', (e) => { if (e.ctrlKey) { e.preventDefault(); zoom(Math.exp(e.deltaY / 120)); } }, { passive: false });
  const fingers = new Map();
  let apart = 0;
  const spread = () => { const [p, q] = [...fingers.values()]; return Math.hypot(p[0] - q[0], p[1] - q[1]); };
  canvas.addEventListener('pointerdown', (e) => { fingers.set(e.pointerId, [e.clientX, e.clientY]); if (fingers.size === 2) apart = spread(); });
  canvas.addEventListener('pointermove', (e) => { if (!fingers.has(e.pointerId)) return; fingers.set(e.pointerId, [e.clientX, e.clientY]); if (fingers.size === 2) { zoom(apart / spread()); apart = spread(); } });
  for (const k of ['pointerup', 'pointercancel']) canvas.addEventListener(k, (e) => fingers.delete(e.pointerId));
  controls.addEventListener('start', () => take());
  controls.addEventListener('change', () => { dirty = true; });
}

/** A dark room with four bright panels, for the shine on helmets and the ball. */
function reflections() {
  const room = new THREE.Scene(), panel = new THREE.MeshBasicMaterial({ color: '#ffffff' });
  panel.color.multiplyScalar(14);
  room.add(new THREE.Mesh(new THREE.BoxGeometry(40, 40, 40), new THREE.MeshBasicMaterial({ color: '#1b1a19', side: THREE.BackSide })));
  for (const [x, z] of [[-13, 10], [13, 10], [-13, -13], [13, -13]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(6, 3, 0.2), panel);
    m.position.set(x, 12, z); m.lookAt(0, 0, 0); room.add(m);
  }
  const made = new THREE.PMREMGenerator(renderer), map = made.fromScene(room, 0.03).texture;
  made.dispose();
  return map;
}

function clear(group) {
  group.traverse((o) => { o.geometry?.dispose(); [o.material].flat().forEach((m) => m?.dispose()); });
  group.removeFromParent();
}

/** Put a play on the field. */
function set(next) {
  play = next;
  for (const p of people) clear(p.figure.mesh);
  if (field) clear(field);
  if (trail) clear(trail);
  for (const g of [rays, parts]) { [...g.children].forEach(clear); }
  scene.add(field = buildField(play.offset, small));
  const need = play.angles === 1 ? 1 : 2, R = 5;                // cameras that must have seen a thing for it to count as measured
  people = play.people.map((p) => {
    const figure = new Figure(kit.body, kit.helmet, p.role === 'carrier' ? COLORS.carrier : COLORS.other);
    scene.add(figure.mesh);
    const path = new Float32Array(p.joints.length), n = play.n, guess = new Float32Array(p.seen.length);
    for (let i = 0; i < p.joints.length; i += 3) { path[i] = p.joints[i] / 1000; path[i + 1] = p.joints[i + 2] / 1000; path[i + 2] = -p.joints[i + 1] / 1000; }
    for (let j = 0; j < JOINTS.length; j++) for (let k = 0; k < n; k++) {               // averaged over a few moments, so a part fades instead of flickering
      let s = 0, c = 0;
      for (let q = Math.max(0, k - R); q <= Math.min(n - 1, k + R); q++) { s += p.seen[q * JOINTS.length + j] < need; c++; }
      guess[k * JOINTS.length + j] = s / c;
    }
    return { ...p, figure, path, guess, points: new Float32Array(J3), now: new Float32Array(JOINTS.length) };
  });

  const step = play.t[1] - play.t[0], index = (t) => (t - play.t[0]) / step, { from, to, path } = people[0];
  const sure = (k) => seen(people[0], k, need) > 0.4;
  last = to; first = from; key = index(play.zero);
  while (last > key + 2 && !sure(last)) last--;
  while (first < last - 1 && Math.hypot(path[first * J3 + HIP], path[first * J3 + HIP + 2]) > 6) first++;             // from the runner coming within 6 m of the pylon
  end = Math.min(last, Math.max(key + 0.1 * play.fps / step, ...play.events.map((e) => index(e.t) + 2)));              // when the call is in

  // For the last screen: the moment nearest a third of the runner being guessed, so both kinds show.
  const gap = (k) => Math.abs(seen(people[0], k, need) - 0.67);
  mixed = Math.round(key);
  for (let k = Math.ceil(first); k <= end; k++) if (gap(k) < gap(mixed)) mixed = k;

  const known = play.ball.map((p, i) => [toScene(p), i]).filter(([, i]) => i >= first && play.ballSeen[i] >= need);
  trail = new THREE.Group(); cut = [0];
  if (known.length > 3) {
    const curve = new THREE.CatmullRomCurve3(known.map(([p]) => p)), lengths = curve.getLengths(known.length - 1);
    trail.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 300, 0.007, 6), new THREE.MeshBasicMaterial({ color: '#ff6a1a', transparent: true, opacity: 0.8, depthWrite: false })));
    trail.known = known.map(([, i], k) => [i, lengths[k] / lengths.at(-1)]);
  }
  scene.add(trail);

  // Sight lines, from where each camera stood.
  const beam = new THREE.CylinderGeometry(1, 1, 1, 6, 1, true).rotateX(Math.PI / 2).translate(0, 0, 0.5);
  for (const c of play.cameras) {
    const ray = new THREE.Mesh(beam.clone(), new THREE.MeshBasicMaterial({ color: '#f2efea', transparent: true, opacity: 0.75, depthWrite: false, fog: false }));
    ray.from = toScene(c.position);
    rays.add(ray);
  }
  // The measurement itself: every joint and the lines between them.
  const plain = () => new THREE.MeshBasicMaterial({ color: '#ffffff' });
  knobs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.03, 12, 8), plain(), people.length * JOINTS.length);
  wire = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.011, 0.011, 1, 6), plain(), people.length * BONES.length / 2);
  for (const m of [knobs, wire]) { m.frustumCulled = false; parts.add(m); }

  const call = play.angles === 1 ? 'One angle, approximate.' : WORDS[play.call.title] ?? play.call.title;
  $('verdict').textContent = call;
  $('margin').textContent = play.angles === 1 ? '' : margin(play.call);
  $('time').style.setProperty('--spot', `${share(key)}`);
  resize();
  at = first;
  show();
}
const seen = (p, k, need) => p.seen.slice(k * JOINTS.length, (k + 1) * JOINTS.length).filter((s) => s >= need).length / JOINTS.length;
const share = (k) => (k - first) / (last - first);

// ---- drawing one moment ----
const spot = new THREE.Vector3(), p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), tone = new THREE.Color();
function show() {
  const n = play.n, k = clamp(Math.floor(at), 0, n - 2), f = at - k, near = Math.round(at), need = play.angles === 1 ? 1 : 2;
  spot.copy(toScene(play.ball[k])).lerp(toScene(play.ball[k + 1]), f);
  people.forEach((p, q) => {
    for (let i = 0; i < J3; i++) p.points[i] = p.path[k * J3 + i] * (1 - f) + p.path[(k + 1) * J3 + i] * f;
    for (let i = 0; i < JOINTS.length; i++) p.now[i] = p.guess[k * JOINTS.length + i] * (1 - f) + p.guess[(k + 1) * JOINTS.length + i] * f;
    p.there = clamp(Math.min(at - p.from, p.to - at) / 4 + 0.25, 0, 1);     // fades in and out where the cameras pick the player up and lose them
    p.figure.fade(p.there);
    if (p.there > 0) p.figure.pose(p.points, p.now, p.role === 'carrier' && play.ballSeen[near] ? spot.clone() : null);
    for (let i = 0; i < JOINTS.length; i++) {
      knobs.setMatrixAt(q * JOINTS.length + i, M.makeScale(...Array(3).fill(p.there > 0 ? 1 - 0.3 * p.now[i] : 0)).setPosition(p.points[3 * i], p.points[3 * i + 1], p.points[3 * i + 2]));
      knobs.setColorAt(q * JOINTS.length + i, tone.setScalar(0.95 - 0.83 * p.now[i]));
    }
    for (let b = 0; b < BONES.length; b += 2) {
      const [i, j] = [BONES[b], BONES[b + 1]];
      p0.fromArray(p.points, 3 * i); p1.fromArray(p.points, 3 * j);
      const long = p0.distanceTo(p1);
      Q.setFromUnitVectors(up, p1.clone().sub(p0).normalize());
      const w = p.there > 0 ? 1 : 0;
      wire.setMatrixAt(q * BONES.length / 2 + b / 2, M.compose(p0.clone().lerp(p1, 0.5), Q, new THREE.Vector3(w, w * long, w)));
      wire.setColorAt(q * BONES.length / 2 + b / 2, tone.setScalar(0.75 - 0.65 * Math.max(p.now[i], p.now[j])));
    }
  });
  for (const m of [knobs, wire]) { m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true; }

  ball.position.copy(spot);
  const j = people[0].figure.joints, side = j.wrist_l.distanceTo(spot) < j.wrist_r.distanceTo(spot) ? 'l' : 'r';
  const across = new THREE.Vector3().subVectors(j[`wrist_${side}`], j[`elbow_${side}`]).cross(up);
  if (across.lengthSq() > 1e-4) ball.lookAt(spot.clone().add(across));
  kit.ball.traverse((o) => { if (o.isMesh) o.material.opacity = play.ballSeen[near] < need ? 0.5 : 1; });
  ball.visible = play.ballSeen[near] > 0;                       // never show a ball nobody saw
  if (trail.known) {
    const i = trail.known.findLastIndex(([m]) => m <= at), mesh = trail.children[0];
    mesh.geometry.setDrawRange(0, i < 0 ? 0 : 36 * Math.round(300 * trail.known[i][1]));
  }
  for (const ray of rays.children) {
    const far = ray.from.distanceTo(spot);
    ray.position.copy(spot); ray.lookAt(ray.from); ray.scale.set(0.02, 0.02, Math.min(far, 90)); ray.visible = ball.visible;
  }
  // The pylon is seen standing until the ball hits it and lying down afterwards; the fall between is drawn, not measured.
  const now = play.t[0] + at * (play.t[1] - play.t[0]), fall = play.pylonHit == null ? 0 : clamp((now - play.pylonHit) / 6, 0, 1);
  pylon.rotation.z = fall * fall * Math.PI / 2;

  const s = (now - play.zero) / play.fps;
  $('time').value = share(at);
  $('time').style.setProperty('--at', share(at));
  $('time').setAttribute('aria-valuetext', `${Math.abs(s).toFixed(2)} seconds ${s < 0 ? 'before' : 'after'} the ball arrives`);
  renderer.shadowMap.needsUpdate = dirty = true;
}

// ---- time ----
const speed = () => play.fps / (play.t[1] - play.t[0]);          // samples per second at real speed
function say(next) { if (next !== act) document.body.dataset.act = act = next; }
const settle = () => say(at >= end - 0.01 ? 'call' : 'walk');
export function seek(k) { at = clamp(k, first, last); show(); if (mode === 'free') settle(); }
function setPlaying(on) {
  playing = on;
  $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
  $('play').dataset.on = on;
}
/** The visitor takes the camera. Time stays where it is. */
function take() {
  glide = null;
  if (mode === 'free') return;
  mode = 'free'; setPlaying(false); settle();
}
function zoom(by) {
  take();
  const d = camera.position.clone().sub(controls.target);
  camera.position.copy(controls.target).add(d.setLength(clamp(d.length() * by, controls.minDistance, controls.maxDistance)));
  dirty = true;
}

/** The opening: run, stop, swing, land, call. */
export function open() {
  scrollTo({ top: 0, behavior: 'instant' });
  if (calm.matches) { mode = 'free'; setPlaying(false); seek(end); look(LANDING.at(-1)); return settle(); }
  mode = 'show'; clock = 0; setPlaying(true); say('run');
}
function direct(dt) {
  clock += dt;
  const start = Math.max(first, key - RUN * speed()), run = (key - start) / speed(), slow = (Math.min(last, end + 14) - key) / (speed() * SLOW);
  if (clock < run) { seek(start + clock * speed()); look(along(OPEN, smooth(clock / run))); say('run'); return; }
  if (at < key) seek(key);
  const turn = clock - run;
  if (turn < TURN) { const u = turn / TURN; look(along(SWING, smooth(u) * 0.75 + u * 0.25)); say(u < 0.16 ? 'stop' : 'walk'); return; }
  const u = Math.min(1, (turn - TURN) / slow);
  seek(key + u * (Math.min(last, end + 14) - key));
  look(along(LANDING, smooth(u)));
  settle();
  if (u === 1) { mode = 'free'; setPlaying(false); }
}

const reach = () => clamp(1.15 / camera.aspect, 1, 1.75);         // stand back on a narrow screen
function look(where) {
  const [eye, aim] = place(where);
  camera.position.copy(eye.sub(aim).multiplyScalar(reach()).add(aim)); camera.position.y = Math.max(0.12, camera.position.y);
  controls.target.copy(aim);
  dirty = true;
}
function land() {
  if (glide) { controls.target.copy(glide.aim1); camera.position.copy(glide.eye1); }
  glide = null;
}
function fly(where, seconds) {
  if (calm.matches) return look(where);
  const eye = camera.position.clone(), aim = controls.target.clone();
  look(where);
  glide = { t: 0, seconds, eye, aim, eye1: camera.position.clone(), aim1: controls.target.clone() };
  camera.position.copy(eye); controls.target.copy(aim);
}

/** The screens below the first: 1 shows the sight lines, 2 the measurement under the players. */
export function chapter(n) {
  if (n === section || !play) return;
  const from = section;
  section = n;
  rays.visible = n === 1; wipe = n === 2 ? +$('wipe').value : null;
  if (from === 0) take();
  if (n) { setPlaying(false); seek(n === 1 ? key : mixed); }
  const body = people[0].points, close = [...CLOSE];            // the last screen looks at the runner, wherever they are then
  close[3] += body[HIP]; close[5] += body[HIP + 2];
  fly([SWING.at(-1), SIGHT, close][n], 1.4);
  dirty = true;
}

// ---- the loop ----
function resize() {
  const w = innerWidth, h = innerHeight;
  if (!w) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = w < h ? 46 : 38;
  const right = w > 900 ? 0.19 * w : 0, down = w > 900 ? 0.02 * h : 0.07 * h;      // the action sits beside the words, or below them
  camera.setViewOffset(w, h, -right, -down, w, h);
  dirty = true;
}
function draw() {
  people.forEach((p) => {                                       // whoever the camera passes close to steps aside
    if (p.role === 'carrier') return;
    const d = Math.hypot(camera.position.x - p.points[HIP], camera.position.z - p.points[HIP + 2]);
    p.figure.fade(p.there * smooth(clamp(d - 1.1, 0, 1)));
  });
  if (wipe === null) { parts.visible = false; people.forEach((p) => { p.figure.mesh.visible &&= p.there > 0; }); renderer.render(scene, camera); return; }
  const w = innerWidth, h = innerHeight, x = Math.round(w * wipe);
  renderer.setScissorTest(true);
  for (const bare of [false, true]) {
    parts.visible = bare;
    people.forEach((p) => { p.figure.mesh.visible = !bare && p.there > 0; });
    renderer.setScissor(bare ? 0 : x, 0, bare ? x : w - x, h);
    if (bare ? x > 0 : x < w) renderer.render(scene, camera);
  }
  renderer.setScissorTest(false);
}
let before = 0, slowFrames = 0;
function tick(now) {
  const dt = Math.min(0.1, (now - before) / 1000);
  before = now;
  if (!innerWidth || !play || document.body.classList.contains('busy')) return;
  if (mode === 'show') direct(Math.min(dt, 0.05));
  else if (playing) { seek(at + dt * speed() * 0.25); if (at >= last) setPlaying(false); }
  if (glide) {
    glide.t = Math.min(1, glide.t + dt / glide.seconds);
    const e = smooth(glide.t), far = glide.eye.clone().sub(glide.aim), near = glide.eye1.clone().sub(glide.aim1);      // swings round the target instead of cutting through the players
    const a = new THREE.Spherical().setFromVector3(far), b = new THREE.Spherical().setFromVector3(near);
    b.theta = a.theta + Math.atan2(Math.sin(b.theta - a.theta), Math.cos(b.theta - a.theta));
    controls.target.lerpVectors(glide.aim, glide.aim1, e);
    camera.position.setFromSphericalCoords(a.radius + (b.radius - a.radius) * e, a.phi + (b.phi - a.phi) * e, a.theta + (b.theta - a.theta) * e).add(controls.target);
    if (glide.t === 1) glide = null;
    dirty = true;
  }
  if (mode === 'show') camera.lookAt(controls.target); else controls.update();
  if (!dirty) return;
  dirty = false;
  draw();
  slowFrames = dt > 0.034 ? slowFrames + 1 : Math.max(0, slowFrames - 1);               // a slow device gets fewer pixels
  if (slowFrames > 24 && renderer.getPixelRatio() > 0.8) { slowFrames = 0; renderer.setPixelRatio(renderer.getPixelRatio() * 0.8); resize(); }
}

/** Show a play from the top. `own` is one the visitor made. */
export function present(next, own) { document.body.classList.toggle('own', !!own); set(next); open(); }

export async function start() {
  const name = new URLSearchParams(location.search).get('play') ?? 'pylon-dive-play-a';
  if (!/^[\w-]+$/.test(name)) throw new Error('There is no such play.');
  const r = fetch(`plays/${name}.json`);
  kit = await fetchKit();
  const got = await r;
  if (!got.ok) throw new Error('There is no such play.');
  build();
  const story = await got.json();
  set(story);
  addEventListener('resize', resize);
  $('play').onclick = () => {
    if (mode === 'show') return take();
    if (at >= last - 0.5) return section ? (seek(first), setPlaying(true)) : open();
    setPlaying(!playing);
  };
  $('time').oninput = (e) => { const v = +e.target.value; take(); setPlaying(false); seek(first + v * (last - first)); };
  $('wipe').oninput = (e) => { wipe = +e.target.value; e.target.style.setProperty('--at', wipe); dirty = true; };
  addEventListener('keydown', (e) => {
    if (document.body.classList.contains('busy') || e.target.matches('input, select, button, a, summary') || e.metaKey || e.ctrlKey || e.altKey) return;
    const turn = { ArrowLeft: -0.12, ArrowRight: 0.12 }[e.key];
    if (e.key === ' ' && e.target === $('view')) { e.preventDefault(); $('play').click(); }
    else if (turn && e.target === $('view')) { take(); camera.position.sub(controls.target).applyAxisAngle(up, turn).add(controls.target); dirty = true; }
    else if (e.key === '+' || e.key === '=') zoom(0.9);
    else if (e.key === '-') zoom(1.1);
  });
  window.replay = { seek, camera, controls, scene, play: story, renderer, resize, look, open, direct, draw, land, chapter, take, end, key };          // used by tools/record_*.py
  renderer.setAnimationLoop(tick);
  return story;
}

// The 3D replay of one play: the field, the players, the ball, and the camera.
//   const replay = await makeReplay(canvas); replay.load(play); replay.show(sample); replay.through(P, w, h); replay.draw()
// `play` is what replay4d/export.py writes. A sample is one solved moment, half a live film frame apart.
// The camera is either locked to the one that filmed the clip or loose, and glides from one to the other.
import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { Figure, JOINTS, shod } from './figure.js';
import { buildBeam, buildSheet } from './beam.js';
import { buildBall, buildField, buildLight, buildPylon, buildStands } from './field.js';

const COLORS = { skin: '#8a5a3c', jersey: '#1d4a94', pants: '#c9ccd0', sock: '#e6e7e8', shoe: '#1b1c1e', glove: '#e9eaeb', helmet: '#1d4a94', number: '#f2f3f4' };
const J3 = JOINTS.length * 3, HIP = 3 * JOINTS.indexOf('pelvis');
const GRIP = 0.155, HELD = 0.32;                                // m from the wrist to the middle of a held ball, and how near a measured ball counts as held
const FALL = 2.25;                                              // live frames the pylon takes to go down, read off the film along with the way it falls
const clamp = THREE.MathUtils.clamp, smooth = (u) => u * u * (3 - 2 * u);

const LENS = 32, NEAR = 0.2, FAR = 1200;                        // degrees and m: the loose camera
// Where the loose camera can jump to, in m from the corner of the goal line: what it looks at and where it stands,
// each as [downfield, up, toward the outside].
const VIEWS = { goal: [[0, 0.38, -0.1], [0.02, 0.5, -2.7]], above: [[0, 0, 0], [0.01, 3.4, 0.02]], pylon: [[0.1, 0.35, 0], [-2.4, 0.75, -1.4]] };
const LEAVE = 1.7;                                              // s to glide between the two
const CHASE = 5.2;                                              // m from the runner while the camera follows him
const lift = (turn, e) => 0.75 * Math.min(1, Math.abs(turn) / 2) * Math.sin(Math.PI * e);      // a long way round goes over the top, where left and right stay clear

export async function makeReplay(canvas, { small = false } = {}) {
  const [body, helmet] = await Promise.all([fetch('assets/body.json').then((r) => r.json()).then(shod), new GLTFLoader().loadAsync('assets/helmet.glb').then((g) => g.scene)]);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;                        // drawn again only when something on the field moves
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(LENS, 16 / 9, NEAR, FAR);
  scene.fog = new THREE.Fog('#a9bccb', 120, 700);
  scene.environment = shine(renderer);
  scene.environmentIntensity = 0.45;

  const ball = buildBall();
  ball.name = 'ball';
  scene.add(ball);
  const beam = buildBeam();
  scene.add(beam);

  const free = camera.clone(), controls = new OrbitControls(free, canvas);
  Object.assign(controls, { enableDamping: true, maxPolarAngle: Math.PI / 2 - 0.02, minDistance: 1.6, maxDistance: 26, enablePan: false, enableZoom: false });

  let sure = 2;                                                 // cameras that must have seen a thing for it to count as measured. A play filmed from one side only says 1
  let play, set, people = [], pylon, trail, at = 0, dirty = true, held = false, clear = 1;
  let ghost = 1, pin = null, flight = null, slip = 0, sheet;                // pin: what a chosen view looks at. slip: -1 to 1, the ball moved along the direction it is least sure in
  let solved = null, loose = 0, goal = 0, middle = new THREE.Vector3();      // solved: the filming camera. loose: 0 locked to it, 1 free
  controls.addEventListener('start', () => { held = true; });
  controls.addEventListener('end', () => { held = false; });
  controls.addEventListener('change', () => { dirty = true; if (held) flight = null; if (held && !goal) leave(); });
  // Zoomed out all the way, the wheel scrolls the page again. This listens on the element around the canvas: with one on the
  // canvas alone, Safari's engine scrolled the page and zoomed at once.
  canvas.parentElement.addEventListener('wheel', (e) => {
    if (e.deltaY > 0 && controls.getDistance() > controls.maxDistance * 0.98) e.stopImmediatePropagation();
  }, { capture: true, passive: false });
  const place = ([x, y, z]) => new THREE.Vector3(x, z, -y), spot = new THREE.Vector3();

  function load(next) {
    if (set) { set.traverse((o) => { o.geometry?.dispose(); [o.material].flat().forEach((m) => m?.dispose()); }); set.removeFromParent(); }
    play = next;
    sure = play.sure ?? 2;
    scene.add(set = new THREE.Group());
    pylon = buildPylon(play.side, play.pylon ?? undefined);
    set.add(buildField(play.offset, play.side, small, play.field), buildLight(small, play.side, play.field?.cloudy), buildStands(play.side), pylon, sheet = buildSheet(play.side));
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
    // The ball's path so far. Only the loose camera shows it.
    const known = play.ball.map((p, i) => [place(p), i]).filter(([, i]) => play.ballSeen[i] >= sure);
    trail = null;
    if (known.length > 3) {
      const curve = new THREE.CatmullRomCurve3(known.map(([p]) => p)), far = curve.getLengths(known.length - 1);
      set.add(trail = new THREE.Mesh(new THREE.TubeGeometry(curve, 300, 0.008, 6), new THREE.MeshBasicMaterial({ color: '#ffd23e', transparent: true, opacity: 0.9, depthWrite: false })));
      trail.known = known.map(([, i], k) => [i, far[k] / far.at(-1)]);
    }
    show(at = 0);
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
    const aside = astray(play.ballRange?.[near]);
    spot.add(aside);
    people.forEach((p, who) => {
      const at = who ? here : clamp(here, p.from, p.to), k = Math.min(Math.floor(at), play.n - 2), f = at - k;
      const before = J3 * Math.max(k - 1, 0), now = J3 * k, next = now + J3, after = J3 * Math.min(k + 2, play.n - 1);
      for (let i = 0; i < J3; i++) p.points[i] = curve(p.path[before + i], p.path[now + i], p.path[next + i], p.path[after + i], f) + (who || i % 3 === 1 ? 0 : i % 3 ? aside.z : aside.x);      // the runner moves with the ball
      for (let i = 0; i < JOINTS.length; i++) p.now[i] = p.guess[k * JOINTS.length + i] * (1 - f) + p.guess[(k + 1) * JOINTS.length + i] * f;
      let hand = null;
      if (who === 0 && play.ballSeen[near]) {                   // a ball in the hand is drawn in the hand, a few cm from where it was measured
        const wrist = ['wrist_l', 'wrist_r'].map((n) => new THREE.Vector3().fromArray(p.points, 3 * JOINTS.indexOf(n))).sort((a, b) => a.distanceTo(spot) - b.distanceTo(spot))[0];
        const gap = wrist.distanceTo(spot);
        if (gap < HELD && play.ballAxis) hand = spot.clone();     // its outline was fitted, so it stays exactly where it was seen
        else if (gap < HELD) hand = spot.sub(wrist).multiplyScalar(GRIP / Math.max(gap, 1e-3)).add(wrist).clone();
      }
      p.figure.pose(p.points, p.now, hand);
      p.figure.fade(p.solid = clear * (who ? 1 : ghost) * (who ? clamp(Math.min(at - p.from, p.to - at) / 4 + 0.25, 0, 1) : Number(Math.abs(at - here) < 4)));      // others fade in and out where the cameras pick them up and lose them; the runner holds still for the odd frame at either end
    });
    ball.position.copy(spot);
    const j = people[0].figure.joints, side = j.wrist_l.distanceTo(spot) < j.wrist_r.distanceTo(spot) ? 'l' : 'r';
    const across = new THREE.Vector3().subVectors(j[`wrist_${side}`], j[`elbow_${side}`]).cross(new THREE.Vector3(0, 1, 0));
    if (play.ballAxis) ball.lookAt(spot.clone().add(moment(play.ballAxis, k, f)));
    else if (across.lengthSq() > 1e-4) ball.lookAt(spot.clone().add(across));
    beam.visible = Boolean(play.ballAxis) && play.ballSeen[near] >= sure;
    if (beam.visible) beam.place(spot, moment(play.ballAxis, k, f).normalize(), play.ballRange?.[near], aside);
    sheet.lit(beam.visible && edge() < 0);
    ball.traverse((o) => { if (o.isMesh) o.material.opacity = play.ballSeen[near] < sure ? 0.5 : 1; });
    ball.visible = play.ballSeen[near] > 0;                     // never show a ball nobody saw
    if (trail) {
      const i = trail.known.findLastIndex(([m]) => m <= at);
      trail.geometry.setDrawRange(0, i < 0 ? 0 : 36 * Math.round(300 * trail.known[i][1]));
    }
    const fall = play.pylonDown == null ? 0 : clamp((play.t[0] + at * (play.t[1] - play.t[0]) - play.pylonDown) / FALL, 0, 1);
    pylon.quaternion.setFromAxisAngle(new THREE.Vector3(play.side, 0, 1).normalize(), fall ** 1.3 * Math.PI / 2);      // toward the end zone and out of bounds
    follow();
    renderer.shadowMap.needsUpdate = dirty = true;
  }

  /** How far the ball is moved now: `slip` of the way to the end of the area it could be in, +1 the farthest past the goal line. */
  function astray(range) {
    if (!slip || !range) return new THREE.Vector3();
    const [xx, xy, yy] = range, turn = Math.atan2(2 * xy, xx - yy) / 2, far = Math.sqrt((xx + yy) / 2 + Math.hypot((xx - yy) / 2, xy)) * slip * (Math.cos(turn) > 0 ? -1 : 1);
    return new THREE.Vector3(far * Math.cos(turn), 0, -far * Math.sin(turn));
  }
  /** From the ball's nearest point to the goal line, in m. Below 0 it is past it. */
  function edge() { return Math.min(...beam.points.map((p) => p.x)); }

  /** Flies the loose camera to one of VIEWS. */
  function view(name) {
    const [look, stand] = VIEWS[name].map(([x, y, z]) => new THREE.Vector3(x, y, z * play.side));
    const from = free.position.clone().sub(controls.target), to = stand.sub(look), wide = Math.max(1, 1.25 / free.aspect);
    flight = { look0: controls.target.clone(), look, a: new THREE.Spherical().setFromVector3(from), b: new THREE.Spherical().setFromVector3(to.multiplyScalar(wide)), u: 0 };
    pin = look;
    ghost = name === 'above' ? 0.14 : 1; show(at);               // from above he covers the ball
    if (goal && !matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    flight.u = 1; fly(0);
    if (!goal) leave();
  }
  /** Lets go of a chosen view and keeps the runner in the picture, seen from the same side. */
  function chase() {
    pin = null; ghost = 1;
    const a = new THREE.Spherical().setFromVector3(free.position.clone().sub(controls.target)), b = a.clone();
    b.radius = CHASE * Math.max(1, 1.25 / free.aspect); b.phi = Math.max(a.phi, 1.25);
    flight = { look0: controls.target.clone(), a, b, u: 0 };
    show(at);
  }
  function fly(dt) {
    if (!flight) return;
    flight.u = Math.min(1, flight.u + dt / LEAVE);
    const { a, b, look0, look = runner(), u } = flight, e = smooth(u), turn = Math.atan2(Math.sin(b.theta - a.theta), Math.cos(b.theta - a.theta));
    controls.target.lerpVectors(look0, look, e); middle = controls.target.clone();
    free.position.setFromSphericalCoords(a.radius + (b.radius - a.radius) * e, Math.max(0.05, a.phi + (b.phi - a.phi) * e - lift(turn, e)), a.theta + turn * e).add(controls.target);
    dirty = true;
    if (u === 1) flight = null;
  }

  /** Where the runner's hips are, averaged over half a second. */
  function runner() {
    const next = new THREE.Vector3(), p = people[0], span = 8;
    for (let i = -span; i <= span; i++) next.add(new THREE.Vector3().fromArray(p.path, J3 * Math.round(clamp(at + i, p.from, p.to)) + HIP));
    return next.divideScalar(2 * span + 1).setY(0.55);
  }
  /** Keeps the loose camera beside him. */
  function follow() {
    if (pin || flight) return;
    const next = runner();
    free.position.add(next).sub(middle); controls.target.copy(next);
    middle = next;
  }

  /** The camera that filmed the clip, for the picture shown now: P turns meters on the field into pixels of a w by h picture. */
  function through(P, w, h) {
    const m = P.map((r) => [r[0], r[2], -r[1], r[3]]), size = Math.hypot(...m[2].slice(0, 3));                       // field axes to scene axes
    const [a, b, c] = m.map((r) => r.map((v) => v / size)), z = (NEAR + FAR) / (FAR - NEAR), q = -2 * FAR * NEAR / (FAR - NEAR);
    // Row by row: across, up, depth, distance. Lighting needs to know where the eye is and which way it looks, so a real pose
    // is split off, and whatever is left becomes the lens.
    const M = new THREE.Matrix4().set(...a.map((v, i) => 2 / w * (v + 0.5 * c[i]) - c[i]), ...b.map((v, i) => c[i] - 2 / h * (v + 0.5 * c[i])), ...c.map((v, i) => z * v + (i === 3 ? q : 0)), ...c);
    const eye = new THREE.Vector3(-a[3], -b[3], -c[3]).applyMatrix3(new THREE.Matrix3().set(...a.slice(0, 3), ...b.slice(0, 3), ...c.slice(0, 3)).invert());
    const pose = new THREE.PerspectiveCamera();
    pose.position.copy(eye); pose.lookAt(eye.clone().add(new THREE.Vector3(...c.slice(0, 3)))); pose.updateMatrixWorld();
    solved = { eye, turn: pose.quaternion.clone(), lens: M.multiply(pose.matrixWorld) };
    dirty = true;
  }

  /** The loose camera starts out in line with the filming one, only closer. */
  function begin() {
    if (!solved || goal || loose || held || flight || pin) return;
    free.position.copy(solved.eye).sub(controls.target).setLength(clamp(9.5 / free.aspect, 5, 11)).add(controls.target);
    controls.update();
  }
  function leave() { goal = 1; controls.enableZoom = true; canvas.style.touchAction = 'none'; dirty = true; api.onmove?.(true); }
  function back() { goal = 0; pin = flight = null; ghost = 1; show(at); controls.enableZoom = false; canvas.style.touchAction = 'pan-y'; dirty = true; api.onmove?.(false); }
  canvas.style.touchAction = 'pan-y';                           // locked to the clip, an upward swipe still scrolls the page

  /** Puts the camera between the filming one and the loose one. The players keep their size while the lens changes. */
  function aim(dt) {
    begin();
    fly(dt);
    controls.update();
    if (loose !== goal) {
      loose = matchMedia('(prefers-reduced-motion: reduce)').matches ? goal : clamp(loose + Math.sign(goal - loose) * dt / LEAVE, 0, 1);
      dirty = true;
    }
    if (!solved || loose === 1) {
      camera.copy(free, false);
      return;
    }
    const e = smooth(loose), from = solved.eye.clone().sub(middle), to = free.position.clone().sub(middle), far = from.length(), near = to.length();
    const lens = 1 / Math.tan(THREE.MathUtils.degToRad(LENS / 2)), ours = solved.lens.elements, wide = ours[5];
    const away = far * (near / far) ** e, zoom = wide / far * (lens / near / (wide / far)) ** e * away / wide;
    const s = new THREE.Spherical().setFromVector3(from), t = new THREE.Spherical().setFromVector3(to), turn = Math.atan2(Math.sin(t.theta - s.theta), Math.cos(t.theta - s.theta));
    camera.position.setFromSphericalCoords(away, Math.max(0.05, s.phi + (t.phi - s.phi) * e - lift(turn, e)), s.theta + turn * e).add(middle);
    // How far the filming camera looked past the runner fades out along the way.
    const looking = (eye) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(eye, middle, new THREE.Vector3(0, 1, 0)));
    const off = looking(solved.eye).invert().multiply(solved.turn);
    camera.quaternion.copy(looking(camera.position)).multiply(new THREE.Quaternion().slerp(off, 1 - e));
    camera.updateMatrixWorld();
    const p = camera.projectionMatrix.copy(solved.lens).elements;
    for (const i of [0, 1, 4, 5]) p[i] *= zoom;
    p[0] += (zoom * wide / free.aspect - p[0]) * e; p[1] *= 1 - e; p[4] *= 1 - e; p[8] *= 1 - e; p[9] *= 1 - e;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }

  function resize(w, h, ratio = Math.min(devicePixelRatio, small ? 1.5 : 2)) {
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    free.aspect = camera.aspect = w / h;
    free.updateProjectionMatrix();
    camera.updateProjectionMatrix();
    dirty = true;
  }

  let before = 0;
  /** Draws the scene if anything changed. Returns whether it did. */
  /** Somebody standing between the loose camera and the ball turns to glass. */
  function aside(p) {
    const hip = new THREE.Vector3().fromArray(p.points, HIP), way = ball.position.clone().sub(camera.position), far = way.length();
    const along = hip.clone().sub(camera.position).dot(way.normalize()), off = hip.distanceTo(way.multiplyScalar(along).add(camera.position));
    const blocks = along < far - 0.3 ? clamp((1.1 - off) / 0.4, 0, 1) * loose : 0, now = p.solid * (1 - blocks);
    if (Math.abs(now - p.figure.materials[0].opacity) > 0.005) { p.figure.fade(now); renderer.shadowMap.needsUpdate = true; }
  }

  function draw(now = performance.now()) {
    const dt = Math.min(0.1, (now - before) / 1000);
    before = now;
    aim(dt);
    if (!dirty) return false;
    dirty = false;
    if (trail) trail.visible = loose > 0.5;
    if (loose) people.slice(1).forEach(aside);
    renderer.render(scene, camera);
    return true;
  }

  const api = { load, show, through, leave, back, view, chase, edge, draw, resize, scene, camera, renderer, beam, ball,
    get people() { return people; }, get trail() { return trail; }, get pylon() { return pylon; },
    get loose() { return smooth(loose); }, get wantsLoose() { return goal === 1; }, get pinned() { return pin !== null; },
    /** How solid the players are, from 0 to 1. */
    set solid(v) { clear = v; if (play) show(at); },
    /** Moves the ball, and the runner with it, through the area it could be in: -1 to 1. */
    set slip(v) { slip = v; if (play) show(at); }, get slip() { return slip; },
    /** Turn and zoom with the keyboard: degrees to the side, degrees up, and times closer. */
    turn(side, up, closer = 1) {
      const s = new THREE.Spherical().setFromVector3(free.position.clone().sub(controls.target));
      s.theta += side * Math.PI / 180; s.phi = clamp(s.phi - up * Math.PI / 180, 0.05, controls.maxPolarAngle);
      s.radius = clamp(s.radius / closer, controls.minDistance, controls.maxDistance);
      free.position.setFromSpherical(s).add(controls.target);
      flight = null;
      if (!goal) leave();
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

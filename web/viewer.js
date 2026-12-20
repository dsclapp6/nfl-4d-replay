import * as THREE from './vendor/three.module.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { Figure, JOINTS } from './figure.js';
import { buildField, buildPlane, buildPylon, placeStadium } from './field.js';

const $ = (id) => document.getElementById(id);
const COLORS = {
  carrier: { skin: '#8d6a52', jersey: '#1f6f54', pants: '#e4e7e4', sock: '#1f6f54', shoe: '#e9ecea', glove: '#d9dedb', helmet: '#1f6f54' },
  other: { skin: '#8d6a52', jersey: '#c9ced3', pants: '#3b4753', sock: '#c9ced3', shoe: '#22262b', glove: '#59636d', helmet: '#3b4753' },
};
const toScene = ([x, y, z], mirror) => new THREE.Vector3(x, z, mirror ? y : -y);

async function load() {
  const name = new URLSearchParams(location.search).get('play') ?? 'pylon-dive-play-a';
  const made = name === 'made-here' && parent !== window ? parent.madeHere : null;       // a play the page around this one just rebuilt
  if (!/^[\w-]+$/.test(name)) throw new Error('That is not a play name.');
  const json = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`Could not load ${url} (${r.status}).`); return r.json(); };
  const gltf = new GLTFLoader();
  const [play, body, helmet, ball, stadium] = await Promise.all([made ?? json(`plays/${name}.json`), json('assets/body.json'),
    gltf.loadAsync('assets/helmet.glb'), gltf.loadAsync('assets/ball.glb'), gltf.loadAsync('assets/stadium.glb')]);
  return { play, body, helmet: helmet.scene, ballModel: ball.scene, stadium: stadium.scene };
}

function start({ play, body, helmet, ballModel, stadium }) {
  const renderer = new THREE.WebGLRenderer({ canvas: $('view'), antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#10171a');
  scene.fog = new THREE.Fog('#10171a', 45, 190);
  scene.add(new THREE.HemisphereLight('#dfeaf5', '#3a4a35', 1.5));
  const sun = new THREE.DirectionalLight('#fff6e6', 2.6);
  sun.position.set(6, 16, 7);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -9, right: 12, top: 12, bottom: -9, far: 45 });
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, buildField(play.offset), placeStadium(stadium));
  const pylon = buildPylon(), planes = { goal: buildPlane('goal'), side: buildPlane('side') };
  planes.side.visible = false;
  scene.add(pylon, planes.goal, planes.side);

  // ---- people and ball ----
  const n = play.n, need = play.angles === 1 ? 1 : 2;          // cameras that must have seen a thing for it to count as measured
  const people = play.people.map((p) => {
    const f = new Figure(body, helmet, p.role === 'carrier' ? COLORS.carrier : COLORS.other, need);
    scene.add(f.mesh);
    const at = new Float32Array(p.joints.length);
    for (let i = 0; i < p.joints.length; i += 3) {
      at[i] = p.joints[i] / 1000; at[i + 1] = p.joints[i + 2] / 1000; at[i + 2] = -p.joints[i + 1] / 1000;
    }
    return { ...p, figure: f, at, opacity: 1 };
  });
  const ball = new THREE.Group();
  ballModel.scale.setScalar(0.28 / 16.5);                    // the model's long axis is z, 16.5 units
  ballModel.traverse((o) => { if (o.isMesh) { o.castShadow = true; if (o.material.color.getHSL({}).l < 0.4) o.material.color.set('#7a4023'); } });
  ball.add(ballModel);
  const halo = new THREE.Mesh(new THREE.SphereGeometry(0.17, 24, 16), new THREE.MeshBasicMaterial({ color: '#f2a900', transparent: true, opacity: 0.22, depthWrite: false }));
  ball.add(halo);
  scene.add(ball);

  const seenPath = play.ball.filter((_, i) => play.ballSeen[i] >= need).map((p) => toScene(p));
  const trail = new THREE.Group();
  if (seenPath.length > 1) trail.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(seenPath), 120, 0.008, 6),
    new THREE.MeshBasicMaterial({ color: '#f5d76e', transparent: true, opacity: 0.75 })));
  scene.add(trail);

  const joints = new THREE.Points(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(people.length * JOINTS.length * 3), 3))
    .setAttribute('color', new THREE.BufferAttribute(new Float32Array(people.length * JOINTS.length * 3), 3)),
    new THREE.PointsMaterial({ size: 7, toneMapped: false, sizeAttenuation: false, vertexColors: true, depthTest: false, transparent: true }));
  joints.visible = false; joints.frustumCulled = false; joints.renderOrder = 5;
  scene.add(joints);

  // ---- the cameras that filmed it ----
  const rigs = new THREE.Group();
  rigs.visible = false;
  for (const c of play.cameras) {
    const from = toScene(c.position), aim = toScene(c.aim), d = from.distanceTo(aim);
    const near = d > 25 ? aim.clone().lerp(from, 25 / d) : from;        // far cameras are drawn closer, on the same sight line
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.35, 0.7, 4), new THREE.MeshBasicMaterial({ color: '#4ea3ff', wireframe: true }));
    cone.position.copy(near); cone.lookAt(aim); cone.rotateX(-Math.PI / 2);
    rigs.add(cone, new THREE.Line(new THREE.BufferGeometry().setFromPoints([near, aim]), new THREE.LineBasicMaterial({ color: '#4ea3ff', transparent: true, opacity: 0.4 })));
  }
  scene.add(rigs);

  // ---- camera ----
  const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 300);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI / 2 - 0.02;
  if (parent !== window) {                            // inside the page: scrolling moves the page until the replay is clicked
    $('view').style.touchAction = 'pan-y';
    controls.enableZoom = false;
    $('view').addEventListener('pointerdown', () => { controls.enableZoom = true; }, true);
    $('view').addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') controls.enableZoom = false; });
  }
  controls.minDistance = 0.6; controls.maxDistance = 60;
  const VIEWS = {
    Broadcast: [[3.4, 2.6, -7.2], [0.9, 0.6, 0.1]], 'Down the goal line': [[0, 0.75, -4.2], [0, 0.45, 0.4]],
    'Down the sideline': [[-4.8, 0.9, 0.05], [1, 0.5, 0.05]], Pylon: [[-1.5, 0.55, 1.5], [0.15, 0.4, 0]],
    Overhead: [[0.8, 8.5, 0.01], [0.8, 0, 0]], Follow: null,
  };
  let follow = false, glide = null;
  const reach = () => Math.min(1.5, Math.max(1, 1.25 / camera.aspect));           // stand back on a narrow screen, but not into the stands
  function setView(name, jump) {
    follow = name === 'Follow';
    const [eye, aim] = VIEWS[name] ?? [[...carrierAt().add(new THREE.Vector3(1.2, 1.0, -4.2))], [...carrierAt()]];
    const to = new THREE.Vector3(...aim), from = new THREE.Vector3(...eye).sub(to).multiplyScalar(reach()).add(to);
    if (jump || matchMedia('(prefers-reduced-motion: reduce)').matches) { camera.position.copy(from); controls.target.copy(to); }
    else glide = { t: 0, p0: camera.position.clone(), q0: controls.target.clone(), p1: from, q1: to };
    for (const b of $('views').children) b.setAttribute('aria-pressed', b.textContent === name);
  }
  Object.keys(VIEWS).forEach((name, i) => {
    const b = document.createElement('button');
    b.textContent = name; b.title = `Key ${i + 1}`;
    b.onclick = () => setView(name);
    $('views').append(b);
  });
  controls.addEventListener('start', () => { glide = null; for (const b of $('views').children) if (!follow) b.setAttribute('aria-pressed', false); });

  // ---- time ----
  let at = 0, playing = false;
  // the timeline runs from the ball carrier coming within 6 m of the pylon, where the views look, to the last sight of them
  const { from, to: last, at: path } = people[0], hip = 3 * JOINTS.indexOf('pelvis'), hips = (k) => 3 * k * JOINTS.length + hip;
  let first = from;
  while (first < last - 1 && Math.hypot(path[hips(first)], path[hips(first) + 2]) > 6) first++;
  const share = (k) => (k - first) / (last - first), seconds = (k) => (play.t[0] + k * (play.t[1] - play.t[0]) - play.zero) / play.fps;
  const spot = new THREE.Vector3(), points = new Float32Array(JOINTS.length * 3), old = new THREE.Vector3();
  const mixed = (a, stride, i, k, f) => a[k * stride + i] * (1 - f) + a[(k + 1) * stride + i] * f;
  const carrierAt = () => new THREE.Vector3().fromArray(points0(), 3 * JOINTS.indexOf('pelvis'));
  const points0 = () => { const k = Math.min(n - 2, Math.floor(at)); for (let i = 0; i < points.length; i++) points[i] = mixed(people[0].at, points.length, i, k, at - k); return points; };

  function show() {
    const k = Math.min(n - 2, Math.floor(at)), f = at - k, near = Math.round(at), held = play.ballSeen[near] < need;
    spot.copy(toScene(play.ball[k])).lerp(toScene(play.ball[k + 1]), f);
    people.forEach((p, q) => {
      for (let i = 0; i < points.length; i++) points[i] = mixed(p.at, points.length, i, k, f);
      const seen = p.seen.slice(near * JOINTS.length, (near + 1) * JOINTS.length);
      const present = at >= p.from && at <= p.to;
      p.figure.fade(present ? p.opacity : 0);
      if (present) p.figure.pose(points, seen, p.role === 'carrier' && play.ballSeen[near] ? spot.clone() : null);
      for (let i = 0; i < JOINTS.length; i++) {
        joints.geometry.attributes.position.setXYZ(q * JOINTS.length + i, points[3 * i], present ? points[3 * i + 1] : -99, points[3 * i + 2]);
        const c = seen[i] >= need ? [0.25, 0.9, 0.4] : [0.95, 0.66, 0];
        joints.geometry.attributes.color.setXYZ(q * JOINTS.length + i, ...c);
      }
    });
    joints.geometry.attributes.position.needsUpdate = joints.geometry.attributes.color.needsUpdate = true;
    ball.position.copy(spot);
    const j = people[0].figure.joints, side = j.wrist_l.distanceTo(spot) < j.wrist_r.distanceTo(spot) ? 'l' : 'r';
    const across = new THREE.Vector3().subVectors(j[`wrist_${side}`], j[`elbow_${side}`]).cross(new THREE.Vector3(0, 1, 0));
    if (across.lengthSq() > 1e-4) ball.lookAt(spot.clone().add(across));
    halo.visible = held;
    ball.visible = play.ballSeen[near] > 0;            // never show a ball nobody saw
    // The pylon is seen standing until the ball hits it and lying down afterwards; the fall between is drawn, not measured.
    const fall = play.pylonHit == null ? 0 : THREE.MathUtils.clamp((play.t[0] + at * (play.t[1] - play.t[0]) - play.pylonHit) / 6, 0, 1);
    pylon.rotation.z = fall * fall * Math.PI / 2;
    if (follow) {
      const p = carrierAt();
      if (old.lengthSq()) { const d = p.clone().sub(old); camera.position.add(d); controls.target.add(d); }
      old.copy(p);
    } else old.set(0, 0, 0);
    $('time').value = share(at);
    const s = seconds(at);
    $('clock').textContent = `${s < 0 ? '−' : '+'}${Math.abs(s).toFixed(2)} s`;
    $('time').setAttribute('aria-valuetext', $('clock').textContent);
  }
  const seek = (k) => { at = THREE.MathUtils.clamp(k, first, last); show(); };
  const setPlaying = (on) => {
    if (on && at >= last) at = first;
    playing = on;
    $('play').textContent = on ? '❚❚' : '▶';
    $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
  };
  $('play').onclick = () => setPlaying(!playing);
  $('time').oninput = (e) => { setPlaying(false); seek(first + e.target.value * (last - first)); };
  for (const e of play.events) {
    const b = document.createElement('button'), k = (e.t - play.t[0]) / (play.t[1] - play.t[0]);
    b.textContent = e.label; b.style.left = `${100 * THREE.MathUtils.clamp(share(k), 0, 1)}%`;
    b.onclick = () => { setPlaying(false); seek(k); };
    $('marks').append(b);
  }
  addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, summary') || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === ' ' && !e.target.matches('button')) { e.preventDefault(); setPlaying(!playing); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { setPlaying(false); seek(at + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 5 : 1)); }
    else if (+e.key >= 1 && +e.key <= Object.keys(VIEWS).length) setView(Object.keys(VIEWS)[e.key - 1]);
  });

  // ---- panels ----
  people.forEach((p) => {
    const l = document.createElement('label'), s = document.createElement('input');
    Object.assign(s, { type: 'range', min: 0, max: 1, step: 0.05, value: 1 });
    s.setAttribute('aria-label', `${p.name} opacity`);
    s.oninput = () => { p.opacity = +s.value; show(); };
    l.append(p.name, s);
    $('people').append(l);
  });
  const toggle = (id, thing) => { $(id).onchange = () => { thing.visible = $(id).checked; }; };
  toggle('goal-plane', planes.goal); toggle('side-plane', planes.side); toggle('trail', trail); toggle('cameras', rigs); toggle('skeleton', joints);
  $('layers').open = innerWidth > 900;
  const panels = [$('layers'), $('call').querySelector('details')];
  panels.forEach((d, i) => d.addEventListener('toggle', () => { if (d.open && innerWidth <= 640) panels[1 - i].open = false; }));
  if (need === 1) $('stripes').textContent = 'Striped parts were hidden from the camera. How far away everything is, is a guess.';
  $('verdict').textContent = play.call.title;
  $('confidence').textContent = play.call.confidence;
  for (const r of play.call.reasons) { const li = document.createElement('li'); li.textContent = r; $('reasons').append(li); }
  $('limits').textContent = play.call.limits;
  $('call').hidden = false;

  // ---- loop ----
  const resize = () => {
    if (!innerWidth) return;
    renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.fov = camera.aspect < 0.8 ? 60 : 42;
    camera.updateProjectionMatrix();
    const placed = [];                                // lift a label until it clears the ones already placed
    for (const b of $('marks').children) {
      const { left, right } = b.getBoundingClientRect();
      let level = 0;
      while (placed.some((q) => q.level === level && left < q.right && right > q.left)) level++;
      placed.push({ left, right, level });
      b.style.setProperty('--level', level);
    }
  };
  addEventListener('resize', resize);
  resize();
  seek((play.zero - play.t[0]) / (play.t[1] - play.t[0]));
  setView('Broadcast', true);
  let before = performance.now();
  renderer.setAnimationLoop((now) => {
    const dt = Math.min(0.1, (now - before) / 1000);
    before = now;
    if (!innerWidth) return;                          // hidden by the page around it while a clip is being worked on
    if (playing) {
      at = Math.min(last, at + dt * play.fps * $('speed').value / (play.t[1] - play.t[0]));
      show();
      if (at >= last) setPlaying(false);
    }
    if (glide) {
      glide.t = Math.min(1, glide.t + dt / 0.6);
      const e = 1 - (1 - glide.t) ** 3;
      camera.position.lerpVectors(glide.p0, glide.p1, e); controls.target.lerpVectors(glide.q0, glide.q1, e);
      if (glide.t === 1) glide = null;
    }
    controls.update();
    renderer.render(scene, camera);
  });
  $('status').hidden = true;
  window.replay = { seek, camera, scene, play, renderer, setView };     // used by tools/record_demo.py
}

load().then(start).catch((e) => { $('status').textContent = e.message; console.error(e); });

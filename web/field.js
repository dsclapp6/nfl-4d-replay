// The corner of the field at night: turf, paint, pylon, floodlights and stands.
// Scene space: x downfield from the goal line, y up, z = -(distance into the field from the sideline).
import * as THREE from './vendor/three.module.js';

export const YD = 0.9144, IN = 0.0254, PYLON = 4 * IN, PYLON_H = 18 * IN;
const WIDTH = 160 / 3 * YD;

// Grass and paint as one function of the spot on the ground, so the flat turf and the blades standing on it always match.
const GROUND = `
uniform vec2 marks;                                  // where the yard lines start: shift along the field, gap from the sideline
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float box(vec2 p, vec4 r, float e) {                 // r: x0, x1, y0, y1. e: how soft the edge is
  vec2 c = clamp((min(p - r.xz, r.yw - p)) / e + 0.5, 0.0, 1.0);
  return c.x * c.y;
}
float paint(vec2 p, float e) {
  const float W = ${WIDTH.toFixed(4)}, YD = 0.9144, B = 1.83, END = 91.44;
  float a = box(p, vec4(-9.144 - B, END + 9.144 + B, -B, 0), e);
  a = max(a, box(p, vec4(-9.144 - B, END + 9.144 + B, W, W + B), e));
  a = max(a, box(p, vec4(-9.144 - B, -9.144, 0, W), e));
  a = max(a, box(p, vec4(END + 9.144, END + 9.144 + B, 0, W), e));
  a = max(a, box(p, vec4(-0.2032, 0, 0, W), e));
  a = max(a, box(p, vec4(END, END + 0.2032, 0, W), e));
  float k = floor((p.x - marks.x) / YD + 0.5), x = p.x - marks.x - k * YD;
  if (k > 0.5 && k < 99.5) {
    vec2 q = vec2(x, p.y);
    if (mod(k + 0.5, 5.0) < 1.0) a = max(a, box(q, vec4(-0.0508, 0.0508, marks.y, W), e));
    else a = max(a, max(box(q, vec4(-0.0508, 0.0508, marks.y, marks.y + 0.61), e), box(q, vec4(-0.0508, 0.0508, 21.56, 22.17), e)));
  }
  return a * (0.8 + 0.2 * noise(p * 23.0)) * smoothstep(0.02, 0.4, 0.25 + noise(p * 61.0));      // worn by boots
}
vec3 grass(vec2 p) {
  float band = smoothstep(-0.03, 0.03, sin(p.x * 3.14159265 / 4.572));
  float patches = noise(p * 0.7) * 0.5 + noise(p * 3.1) * 0.5;
  return mix(vec3(0.030, 0.052, 0.027), vec3(0.044, 0.072, 0.036), band) * (0.72 + 0.56 * patches);
}
`;

/** Adds the ground function to a three.js material. `edit` changes its shader further. */
function grounded(material, offset, edit) {
  material.onBeforeCompile = (s) => {
    s.uniforms.marks = { value: new THREE.Vector2(...offset) };
    edit(s);
  };
  return material;
}

function ground(offset) {
  const m = grounded(new THREE.MeshStandardMaterial({ roughness: 0.95, envMapIntensity: 0 }), offset, (s) => {
    s.vertexShader = 'varying vec2 vSpot;\n' + s.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvSpot = vec2(transformed.x, -transformed.z);');
    s.fragmentShader = `varying vec2 vSpot;\n${GROUND}` + s.fragmentShader.replace('#include <color_fragment>', `
      float edge = max(fwidth(vSpot.x), fwidth(vSpot.y));
      float far = smoothstep(0.004, 0.03, edge);
      float grain = mix(0.55 + 0.9 * noise(vSpot * vec2(330.0, 210.0)), 1.0, far);
      diffuseColor.rgb = mix(grass(vSpot) * grain, vec3(0.56, 0.57, 0.55) * mix(grain, 1.0, 0.6), paint(vSpot, max(edge * 1.5, 0.012)));`);
  });
  const g = new THREE.PlaneGeometry(240, 170);
  g.rotateX(-Math.PI / 2);
  g.translate(50 * YD, 0, -WIDTH / 2);
  const mesh = new THREE.Mesh(g, m);
  mesh.receiveShadow = true;
  return mesh;
}

/** Blades of grass around the corner, where the cameras get close. */
function blades(offset, count) {
  const g = new THREE.InstancedBufferGeometry(), R = 8;
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, 0, 0, 1, 0, 0, 0.5, 0.6, 0.35, -0.5, 0.6, 0.35, 0, 1, 1], 3));
  g.setIndex([0, 1, 2, 0, 2, 3, 3, 2, 4]);
  g.setAttribute('normal', new THREE.Float32BufferAttribute(Array(5).fill([0, 1, 0]).flat(), 3));
  let seed = 11;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647, root = new Float32Array(4 * count);
  for (let i = 0; i < count; i++) {
    const r = R * random() ** 0.72, a = 2 * Math.PI * random();
    root.set([0.5 + r * Math.cos(a), r * Math.sin(a), 2 * Math.PI * random(), 0.016 + 0.018 * random()], 4 * i);
  }
  g.setAttribute('root', new THREE.InstancedBufferAttribute(root, 4));
  const m = grounded(new THREE.MeshStandardMaterial({ roughness: 0.8, envMapIntensity: 0, side: THREE.DoubleSide }), offset, (s) => {
    s.vertexShader = `attribute vec4 root;\nvarying vec3 vBlade;\n${GROUND}` + s.vertexShader.replace('#include <begin_vertex>', `
      float away = distance(cameraPosition, vec3(root.x, 0.0, root.y));
      float tall = root.w * smoothstep(${R.toFixed(1)}, ${(R * 0.6).toFixed(1)}, distance(root.xy, vec2(0.5, 0.0))) * smoothstep(13.0, 6.0, away);
      float wide = 0.0022 + 0.0011 * clamp(away - 1.0, 0.0, 5.0);
      float turn = root.z, lean = position.z * tall * 0.9;
      vec3 transformed = vec3(root.x + cos(turn) * position.x * wide - sin(turn) * lean, position.y * tall, root.y + sin(turn) * position.x * wide + cos(turn) * lean);
      vec2 spot = vec2(root.x, -root.y);
      vBlade = mix(grass(spot) * (0.75 + 0.8 * hash(root.zw)), vec3(0.62, 0.63, 0.61), paint(spot, 0.02)) * (0.45 + 0.75 * position.y);`);
    s.fragmentShader = 'varying vec3 vBlade;\n' + s.fragmentShader.replace('#include <color_fragment>', 'diffuseColor.rgb = vBlade;')
      .replace('#include <normal_fragment_begin>', 'vec3 normal = normalize(vNormal);\nvec3 nonPerturbedNormal = normal;');     // lit like the ground, whichever way a blade faces
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.receiveShadow = true;
  return mesh;
}

function number(text, x) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 192;
  const g = c.getContext('2d');
  g.fillStyle = '#c9ccc8'; g.font = 'bold 190px Georgia, serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text[0], 62, 102); g.fillText(text[1], 194, 102);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(10 * 12 * IN, 6 * 12 * IN),
    new THREE.MeshStandardMaterial({ map: new THREE.CanvasTexture(c), transparent: true, roughness: 0.95, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0.01, -39 * 12 * IN);
  m.receiveShadow = true;
  return m;
}

export function buildField(offset, light) {
  const field = new THREE.Group();
  field.add(ground(offset), blades(offset, light ? 50000 : 170000));
  for (let k = 10; k < 100; k += 10) field.add(number(`${Math.min(k, 100 - k)}`, k * YD + offset[0]));
  return field;
}

export function buildPylon() {
  const hinge = new THREE.Group(), m = new THREE.Mesh(new THREE.BoxGeometry(PYLON, PYLON_H, PYLON),
    new THREE.MeshStandardMaterial({ color: '#ff5a0a', roughness: 0.55, emissive: '#ff4a00', emissiveIntensity: 0.22 }));
  m.position.set(PYLON / 2, PYLON_H / 2, PYLON / 2);
  m.castShadow = m.receiveShadow = true;
  hinge.add(m);
  hinge.position.set(-PYLON, 0, 0);             // turns about the edge away from the field of play
  return hinge;
}

// Where the four light towers stand, how strong each is, and whether it throws a shadow on a small screen.
const TOWERS = [[-34, 40, 46, 3.6, true], [70, 46, 40, 0.5, true], [-40, 46, -92, 0.8, true], [128, 46, -88, 0.3, false]];

/** Four banks of floodlights. Each throws its own shadow, as in a real stadium at night. */
export function buildLights(small) {
  const lights = new THREE.Group();
  lights.add(new THREE.HemisphereLight('#c9ccd2', '#20251d', 0.22));
  const halo = document.createElement('canvas');
  halo.width = halo.height = 128;
  const g = halo.getContext('2d'), fade = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [at, a] of [[0, 1], [0.08, 0.5], [0.3, 0.13], [1, 0]]) fade.addColorStop(at, `rgba(255,248,238,${a})`);
  g.fillStyle = fade; g.fillRect(0, 0, 128, 128);
  const glare = new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(halo), blending: THREE.AdditiveBlending, depthWrite: false, fog: false, opacity: 0.55 });
  const lamps = [];
  for (const [x, y, z, power, always] of TOWERS) {
    const l = new THREE.DirectionalLight('#fff4e6', power);
    l.position.set(x, y, z); l.target.position.set(1, 0, 0);
    if (always || !small) {
      l.castShadow = true;
      l.shadow.mapSize.setScalar(small ? 1024 : 2048);
      Object.assign(l.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 20, far: 200 });
      l.shadow.bias = -0.0004; l.shadow.normalBias = 0.015; l.shadow.radius = 2.5;
    }
    lights.add(l, l.target);
    const bank = new THREE.Object3D();                   // the rows of lamps themselves
    bank.position.set(x, y, z); bank.lookAt(1, 0, 0); bank.updateMatrix();
    for (let i = 0; i < 8; i++) for (let j = 0; j < 4; j++) lamps.push(new THREE.Vector3((i - 3.5) * 1.1, (j - 1.5) * 1.1, 0).applyMatrix4(bank.matrix));
    const s = new THREE.Sprite(glare);
    s.position.copy(bank.position); s.scale.setScalar(34);
    lights.add(s);
  }
  const bulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 8, 6), new THREE.MeshBasicMaterial({ color: '#fffaf2', toneMapped: false, fog: false }), lamps.length);
  lamps.forEach((p, i) => bulbs.setMatrixAt(i, new THREE.Matrix4().setPosition(p)));
  bulbs.frustumCulled = false;
  lights.add(bulbs);
  return lights;
}

/** The stands (assets/stadium.glb) turned and scaled to surround a full-size field, with a crowd of dots. Scenery only: not this play's stadium. */
export function placeStadium(model, small) {
  const look = { '20___Default': '#1d1c1c', '14___Default': '#121212', '01___Default': '#242322', 'Material__694': '#171717' };
  const unused = ['08___Default', '04___Default'];            // the model's own grass
  const stands = new THREE.Group(), drop = [];
  model.traverse((o) => {
    if (!o.isMesh) return;
    if (unused.includes(o.material.name)) drop.push(o);
    o.material.color.set(look[o.material.name] ?? '#141312');
    o.material.roughness = 1; o.material.metalness = 0;
  });
  drop.forEach((o) => o.removeFromParent());
  model.position.set(-27, -31, 0);                            // the middle of its field to the origin
  stands.add(model);
  stands.rotation.y = Math.PI / 2;
  stands.scale.setScalar(1.15);
  stands.position.set(50 * YD, 0, -WIDTH / 2);
  stands.updateMatrixWorld(true);
  // The model is open at one end. Two plain tiers close it behind this end zone.
  const side = new THREE.Shape([[0, 0], [0, 2.6], [17, 11], [17, 15], [36, 28], [36, 0]].map(([x, y]) => new THREE.Vector2(x, y)));
  const end = new THREE.Mesh(new THREE.ExtrudeGeometry(side, { depth: 150, bevelEnabled: false }), new THREE.MeshStandardMaterial({ color: '#1d1c1c', roughness: 1 }));
  end.rotation.y = Math.PI; end.position.set(-19, 0, 50);
  const scenery = new THREE.Group();
  end.updateMatrixWorld(true);
  scenery.add(stands, end, crowd(stands, small ? 6000 : 16000), crowd(end, small ? 1800 : 4500));
  return scenery;
}

function crowd(stands, count) {
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3(), tri = [];
  let total = 0, seed = 5;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  stands.traverse((o) => {
    if (!o.isMesh) return;
    const p = o.geometry.attributes.position, idx = o.geometry.index, at = (v, i) => v.fromBufferAttribute(p, idx ? idx.getX(i) : i).applyMatrix4(o.matrixWorld);
    for (let i = 0; i < (idx ? idx.count : p.count); i += 3) {
      at(a, i); at(b, i + 1); at(c, i + 2);
      n.subVectors(b, a).cross(c.clone().sub(a));
      const area = n.length() / 2, slope = Math.abs(n.y) / (2 * area || 1);
      if (area < 1 || slope < 0.45 || slope > 0.985 || a.y < 1) continue;          // the sloping parts are seats
      total += area;
      tri.push([total, a.clone(), b.clone(), c.clone()]);
    }
  });
  const pos = [], col = [];
  for (let i = 0; i < count && tri.length; i++) {
    const r = random() * total;
    let lo = 0, hi = tri.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (tri[m][0] < r) lo = m + 1; else hi = m; }
    let u = random(), v = random(); if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const [, p, q, s] = tri[lo];
    pos.push(p.x + u * (q.x - p.x) + v * (s.x - p.x), p.y + u * (q.y - p.y) + v * (s.y - p.y) + 0.5, p.z + u * (q.z - p.z) + v * (s.z - p.z));
    const shade = 0.05 + 0.2 * random() ** 3;
    col.push(shade * 1.03, shade, shade * 0.97);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  const c2 = document.createElement('canvas');
  c2.width = c2.height = 32;
  const k = c2.getContext('2d');
  k.fillStyle = '#fff'; k.arc(16, 16, 15, 0, 7); k.fill();
  return new THREE.Points(g, new THREE.PointsMaterial({ size: 0.5, vertexColors: true, map: new THREE.CanvasTexture(c2), alphaTest: 0.5 }));
}

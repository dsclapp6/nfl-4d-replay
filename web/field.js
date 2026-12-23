// The corner of the field on a clear afternoon: turf, paint, pylon, sun, sky and stands.
// Scene space: x downfield from the goal line, y up, z = -side * (distance into the field from the sideline).
// side is 1 for the corner on the left of someone running at the end zone's far end, -1 for its mirror image.
import * as THREE from './vendor/three.module.js';

export const YD = 0.9144, IN = 0.0254, PYLON = 4 * IN, PYLON_H = 18 * IN;
const WIDTH = 160 / 3 * YD;

/** How this field is painted, in m. A play may bring its own, since schools paint what they like: `lines` are extra stripes
 *  for other sports, [x from, x to, y from, y to, [red, green, blue]]. */
const RULEBOOK = { border: 1.83, end: 1.83, goal: 0.2032, mark: 0.61, hash: 21.56, numbers: 39 * 12 * IN, bands: true, turf: [0.064, 0.130, 0.037], cloudy: false, lines: [] };

// Grass and paint as one function of the spot on the ground, so the flat turf and the blades standing on it always match.
const f4 = (v) => v.toFixed(4);
const painted = ({ border, end, goal, mark, hash, bands, turf, lines }) => `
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
vec4 paint(vec2 p, float e) {                         // color, and how much of it is left
  const float W = ${f4(WIDTH)}, YD = 0.9144, B = ${f4(border)}, E = ${f4(end)}, G = ${f4(goal)}, END = 91.44;
  vec3 color = vec3(0.72, 0.73, 0.70);
  float a = box(p, vec4(-9.144 - B, END + 9.144 + B, -B, 0), e);
  a = max(a, box(p, vec4(-9.144 - B, END + 9.144 + B, W, W + B), e));
  a = max(a, box(p, vec4(-9.144 - E, -9.144, 0, W), e));
  a = max(a, box(p, vec4(END + 9.144, END + 9.144 + E, 0, W), e));
  a = max(a, box(p, vec4(-G, 0, 0, W), e));
  a = max(a, box(p, vec4(END, END + G, 0, W), e));
  float k = floor((p.x - marks.x) / YD + 0.5), x = p.x - marks.x - k * YD;
  if (k > 0.5 && k < 99.5) {
    vec2 q = vec2(x, p.y);
    if (mod(k + 0.5, 5.0) < 1.0) a = max(a, box(q, vec4(-0.0508, 0.0508, marks.y, W), e));
    else a = max(a, max(box(q, vec4(-0.0508, 0.0508, marks.y, marks.y + ${f4(mark)}), e), box(q, vec4(-0.0508, 0.0508, ${f4(hash)}, ${f4(hash + mark)}), e)));
  }
  ${lines.map(([x0, x1, y0, y1, c]) => `{ float b = box(p, vec4(${[x0, x1, y0, y1].map(f4)}), e) * (1.0 - a); color = mix(color, vec3(${c.map(f4)}), b / max(a + b, 1e-4)); a += b; }`).join('\n  ')}
  return vec4(color, a * (0.8 + 0.2 * noise(p * 23.0)) * smoothstep(0.02, 0.4, 0.25 + noise(p * 61.0)));      // worn by boots
}
vec3 grass(vec2 p) {
  float band = ${bands ? 'smoothstep(-0.03, 0.03, sin(p.x * 3.14159265 / 4.572))' : '0.5'};
  float patches = noise(p * 0.7) * 0.5 + noise(p * 3.1) * 0.5;
  return vec3(${turf.map(f4)}) * mix(0.82, 1.18, band) * (0.78 + 0.44 * patches);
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

function ground(offset, side, glsl) {
  const m = grounded(new THREE.MeshStandardMaterial({ roughness: 0.95, envMapIntensity: 0 }), offset, (s) => {
    s.vertexShader = 'varying vec2 vSpot;\n' + s.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>\nvSpot = vec2(transformed.x, ${(-side).toFixed(1)} * transformed.z);`);
    s.fragmentShader = `varying vec2 vSpot;\n${glsl}` + s.fragmentShader.replace('#include <color_fragment>', `
      float edge = max(fwidth(vSpot.x), fwidth(vSpot.y));
      float far = smoothstep(0.004, 0.03, edge);
      float grain = mix(0.55 + 0.9 * noise(vSpot * vec2(330.0, 210.0)), 1.0, far);
      vec4 line = paint(vSpot, max(edge * 1.5, 0.012));
      diffuseColor.rgb = mix(grass(vSpot) * grain, line.rgb * mix(grain, 1.0, 0.6), line.a);`);
  });
  const g = new THREE.PlaneGeometry(240, 170);
  g.rotateX(-Math.PI / 2);
  g.translate(50 * YD, 0, -side * WIDTH / 2);
  const mesh = new THREE.Mesh(g, m);
  mesh.receiveShadow = true;
  return mesh;
}

/** Blades of grass around the corner, where the cameras get close. */
function blades(offset, side, count, glsl) {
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
    s.vertexShader = `attribute vec4 root;\nvarying vec3 vBlade;\n${glsl}` + s.vertexShader.replace('#include <begin_vertex>', `
      float away = distance(cameraPosition, vec3(root.x, 0.0, root.y));
      float tall = root.w * smoothstep(${R.toFixed(1)}, ${(R * 0.6).toFixed(1)}, distance(root.xy, vec2(0.5, 0.0))) * smoothstep(13.0, 6.0, away);
      float wide = 0.0022 + 0.0011 * clamp(away - 1.0, 0.0, 5.0);
      float turn = root.z, lean = position.z * tall * 0.9;
      vec3 transformed = vec3(root.x + cos(turn) * position.x * wide - sin(turn) * lean, position.y * tall, root.y + sin(turn) * position.x * wide + cos(turn) * lean);
      vec2 spot = vec2(root.x, ${(-side).toFixed(1)} * root.y);
      vec4 line = paint(spot, 0.02);
      vBlade = mix(grass(spot) * (0.75 + 0.8 * hash(root.zw)), line.rgb * 1.11, line.a) * (0.45 + 0.75 * position.y);`);
    s.fragmentShader = 'varying vec3 vBlade;\n' + s.fragmentShader.replace('#include <color_fragment>', 'diffuseColor.rgb = vBlade;')
      .replace('#include <normal_fragment_begin>', 'vec3 normal = normalize(vNormal);\nvec3 nonPerturbedNormal = normal;');     // lit like the ground, whichever way a blade faces
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.receiveShadow = true;
  return mesh;
}

function number(text, x, side, away) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 192;
  const g = c.getContext('2d');
  g.fillStyle = '#c9ccc8'; g.font = 'bold 190px Georgia, serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text[0], 62, 102); g.fillText(text[1], 194, 102);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(10 * 12 * IN, 6 * 12 * IN),
    new THREE.MeshStandardMaterial({ map: new THREE.CanvasTexture(c), transparent: true, roughness: 0.95, depthWrite: false }));
  m.rotation.set(-Math.PI / 2, 0, side > 0 ? 0 : Math.PI);                 // read from the nearer sideline
  m.position.set(x, 0.01, -side * away);
  m.receiveShadow = true;
  return m;
}

export function buildField(offset, side, light, own) {
  const field = new THREE.Group(), look = { ...RULEBOOK, ...own }, glsl = painted(look);
  field.add(ground(offset, side, glsl), blades(offset, side, light ? 60000 : 200000, glsl));
  for (let k = 10; k < 100; k += 10) field.add(number(`${Math.min(k, 100 - k)}`, k * YD + offset[0], side, look.numbers));
  return field;
}

/** at: [along the field, away from the sideline, height, width] in m, for a pylon that was measured a few cm off the rulebook's. */
export function buildPylon(side, [x, y, h, w] = [0, 0, PYLON_H, PYLON]) {
  const hinge = new THREE.Group(), m = new THREE.Mesh(new THREE.BoxGeometry(w, h, w), new THREE.MeshStandardMaterial({ color: '#ff5510', roughness: 0.6 }));
  m.position.set(w / 2, h / 2, -side * w / 2);
  m.castShadow = m.receiveShadow = true;
  hinge.add(m);
  hinge.position.set(x - w, 0, side * (w - y));                  // it turns about the edge away from the field of play
  return hinge;
}

/** Afternoon sun with the sky around it. The sun stands behind the main cameras' shoulder. Under cloud it is weak and the sky does the work. */
export function buildLight(small, side, cloudy) {
  const light = new THREE.Group(), sun = new THREE.DirectionalLight(cloudy ? '#f4f3ee' : '#ffeacb', cloudy ? 1.5 : 4.2);
  light.add(new THREE.HemisphereLight('#cfe2f5', '#6b7c4e', cloudy ? 2.6 : 1.6));
  sun.position.set(38, 46, side * 34); sun.target.position.set(1, 0, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(small ? 2048 : 4096);
  Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 20, far: 160 });
  sun.shadow.bias = -0.0003; sun.shadow.normalBias = 0.012; sun.shadow.radius = cloudy ? 7 : 2;
  light.add(sun, sun.target);
  const sky = new THREE.Mesh(new THREE.SphereGeometry(900, 32, 16), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false, fog: false,
    vertexShader: 'varying float up; void main() { up = normalize(position).y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `varying float up;
      void main() { gl_FragColor = vec4(mix(${cloudy ? 'vec3(0.60, 0.64, 0.68), vec3(0.38, 0.44, 0.50)' : 'vec3(0.62, 0.74, 0.86), vec3(0.13, 0.30, 0.62)'}, pow(clamp(up, 0.0, 1.0), 0.55)), 1.0);
        #include <colorspace_fragment>
      }`,
  }));
  light.add(sky);
  return light;
}

/** A low, dark bank on all four sides, soft along its top as if out of focus. Scenery only: not a real stadium. */
export function buildStands(side) {
  const HIGH = 9, AWAY = 22, stands = new THREE.Group();
  const bank = new THREE.ShaderMaterial({ side: THREE.DoubleSide, transparent: true, depthWrite: false, fog: false,
    vertexShader: 'varying float up; void main() { up = uv.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `varying float up;
      void main() { gl_FragColor = vec4(mix(vec3(0.030, 0.048, 0.046), vec3(0.090, 0.130, 0.150), up), 1.0 - smoothstep(0.35, 1.0, up));
        #include <colorspace_fragment>
      }` });
  const long = 91.44 + 2 * (9.144 + AWAY), wide = WIDTH + 2 * AWAY;
  for (const [turn, length, away] of [[0, wide, long / 2], [Math.PI / 2, long, wide / 2], [Math.PI, wide, long / 2], [-Math.PI / 2, long, wide / 2]]) {
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(length, HIGH).rotateY(-Math.PI / 2).translate(away, HIGH / 2, 0), bank);
    wall.rotation.y = turn;
    stands.add(wall);
  }
  stands.position.set(50 * YD, 0, -side * WIDTH / 2);
  return stands;
}

/** A football, 28 cm long along z, laces up. */
export function buildBall() {
  const ball = new THREE.Group(), half = 0.14, wide = 0.083;
  const leather = new THREE.MeshStandardMaterial({ color: '#6b3216', roughness: 0.62 }), white = new THREE.MeshStandardMaterial({ color: '#f1efe9', roughness: 0.75 });
  const radius = (z) => wide * Math.max(0, 1 - (z / half) ** 2) ** 0.72;
  const skin = (from, to, lift, start, sweep, material) => {
    const line = Array.from({ length: 33 }, (_, i) => { const z = from + (to - from) * i / 32; return new THREE.Vector2(radius(z) + lift, z); });
    ball.add(new THREE.Mesh(new THREE.LatheGeometry(line, 40, start, sweep).rotateX(Math.PI / 2), material));
  };
  skin(-half, half, 0, 0, 2 * Math.PI, leather);
  for (const s of [-1, 1]) skin(s * 0.088 - 0.009, s * 0.088 + 0.009, 0.0008, Math.PI / 2, Math.PI, white);      // half a band on each side of the laces
  for (const z of [-3, -2, -1, 0, 1, 2, 3]) ball.add(new THREE.Mesh(new THREE.BoxGeometry(0.026, 0.004, 0.0045), white).translateY(radius(0.013 * z) + 0.001).translateZ(0.013 * z));
  ball.add(new THREE.Mesh(new THREE.CapsuleGeometry(0.0025, 0.088, 3, 8).rotateX(Math.PI / 2), white).translateY(radius(0.03) + 0.0015));
  ball.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.material.transparent = true; } });
  return ball;
}

// A player figure that takes on 26 measured joints per moment. The mesh is only the look (assets/body.json,
// made by tools/make_body.py); every bone is placed straight from the measured joints, nothing is animated.
import * as THREE from './vendor/three.module.js';
import { mergeVertices } from './vendor/BufferGeometryUtils.js';

export const JOINTS = ('nose eye_l eye_r ear_l ear_r shoulder_l shoulder_r elbow_l elbow_r wrist_l wrist_r hip_l hip_r ' +
  'knee_l knee_r ankle_l ankle_r head_top neck pelvis toe_l toe_r small_toe_l small_toe_r heel_l heel_r').split(' ');

// bone -> the measured joints it depends on; a bone counts as guessed when its worst joint does.
const NEEDS = { pelvis: ['hip_l', 'hip_r'], belly: ['pelvis', 'neck'], chest: ['shoulder_l', 'shoulder_r'], neck: ['neck', 'head_top'], head: ['neck', 'head_top'] };
for (const s of 'lr') {
  Object.assign(NEEDS, { [`upperarm_${s}`]: [`shoulder_${s}`, `elbow_${s}`], [`forearm_${s}`]: [`elbow_${s}`, `wrist_${s}`],
    [`hand_${s}`]: [`wrist_${s}`], [`thigh_${s}`]: [`hip_${s}`, `knee_${s}`], [`shin_${s}`]: [`knee_${s}`, `ankle_${s}`],
    [`foot_${s}`]: [`ankle_${s}`, `toe_${s}`] });
}

const v = () => new THREE.Vector3();
const sub = (a, b) => v().subVectors(a, b);

/** Rotation + origin whose y axis runs along `along` and whose x axis is as close to `side` as it can be. */
function frame(origin, along, side) {
  const y = along.clone().normalize();
  const x = side.clone().addScaledVector(y, -side.dot(y)).normalize();
  return new THREE.Matrix4().makeBasis(x, y, v().crossVectors(x, y)).setPosition(origin);
}

/** Frame and length of every bone for one set of joints (a Map of Vector3). `ball` pulls the holding hand. */
function bones(j, left) {
  const out = {};
  const trunk = sub(j.neck, j.pelvis), hips = sub(j.hip_l, j.hip_r).normalize(), shoulders = sub(j.shoulder_l, j.shoulder_r).normalize();
  const middle = v().addVectors(j.neck, j.pelvis).multiplyScalar(0.5);
  out.pelvis = [frame(j.pelvis, trunk, hips), trunk.length()];
  out.belly = [frame(middle, trunk, v().addVectors(hips, shoulders)), trunk.length()];
  out.chest = [frame(j.neck, trunk, shoulders), trunk.length()];
  const up = sub(j.head_top, j.neck);
  out.neck = out.head = [frame(j.neck, up, left ?? shoulders), up.length()];
  for (const s of 'lr') {
    const limb = (names, a, b, c, pull) => {
      const p = sub(j[b], j[a]), q = sub(j[c], j[b]);
      // The elbow or knee bends around this axis; a straight limb has none, so lean on the trunk's a little.
      const hinge = v().crossVectors(p.clone().normalize(), q.clone().normalize()).addScaledVector(pull, 0.2);
      out[`${names[0]}_${s}`] = [frame(j[a], p, hinge), p.length()];
      out[`${names[1]}_${s}`] = [frame(j[b], q, hinge), q.length()];
      return hinge;
    };
    const armHinge = limb(['upperarm', 'forearm'], `shoulder_${s}`, `elbow_${s}`, `wrist_${s}`, shoulders.clone().negate());
    const legHinge = limb(['thigh', 'shin'], `hip_${s}`, `knee_${s}`, `ankle_${s}`, hips);
    const hand = j[`finger_${s}`] ? sub(j[`finger_${s}`], j[`wrist_${s}`]) : sub(j[`wrist_${s}`], j[`elbow_${s}`]);
    out[`hand_${s}`] = [frame(j[`wrist_${s}`], hand, armHinge), 0];
    const foot = sub(j[`toe_${s}`], j[`ankle_${s}`]);
    out[`foot_${s}`] = [frame(j[`ankle_${s}`], foot, legHinge), foot.length()];
  }
  return out;
}

/** The same shape with its facets smoothed over. */
function round(geometry, finer = 0) {
  const g = geometry.clone();
  for (const k of Object.keys(g.attributes)) if (k !== 'position') g.deleteAttribute(k);
  let smooth = mergeVertices(g, 1e-3);
  smooth.computeVertexNormals();
  for (; finer > 0; finer--) smooth = bulge(smooth);
  return smooth;
}

/** Cuts every triangle in four and moves the new corners out to where the curved surface would be. */
function bulge(g) {
  const p = [...g.attributes.position.array], n = g.attributes.normal.array, old = g.index.array, made = new Map(), faces = [];
  const mid = (a, b) => {
    const key = a < b ? `${a},${b}` : `${b},${a}`;
    if (!made.has(key)) {
      const m = [0, 1, 2].map((i) => (p[3 * a + i] + p[3 * b + i]) / 2), off = (c) => [0, 1, 2].reduce((s, i) => s + (m[i] - p[3 * c + i]) * n[3 * c + i], 0), [u, v] = [off(a), off(b)];
      made.set(key, p.length / 3);
      p.push(...m.map((x, i) => x - (u * n[3 * a + i] + v * n[3 * b + i]) / 2 * 0.75));
    }
    return made.get(key);
  };
  for (let i = 0; i < old.length; i += 3) {
    const [a, b, c] = old.slice(i, i + 3), [d, e, f] = [mid(a, b), mid(b, c), mid(c, a)];
    faces.push(a, d, f, d, b, e, f, e, c, d, e, f);
  }
  const out = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(p, 3)).setIndex(faces);
  out.computeVertexNormals();
  return out;
}

/** The body model is barefoot. This swaps each foot for a shoe drawn round its outline, moved by the same bone. */
export function shod(body) {
  const part = body.parts.indexOf('shoe'), from = 3 * body.groups.slice(0, part).reduce((a, b) => a + b, 0), faces = body.faces.slice(from, from + 3 * body.groups[part]);
  const out = { ...body, positions: [...body.positions], skin: [...body.skin], weights: [...body.weights], soles: 0 }, made = [], RINGS = 16, ROUND = 20;
  for (const side of 'lr') {
    const spots = [...new Set(faces)].map((i) => body.positions.slice(3 * i, 3 * i + 3)).filter((p) => (p[0] > 0) === (side === 'l'));
    const ends = [Math.min(...spots.map((p) => p[2])) - 40, Math.max(...spots.map((p) => p[2])) + 50], sole = Math.min(...spots.map((p) => p[1])) - 70;
    out.soles = sole / 1e4;
    const first = out.positions.length / 3, bone = body.bones.indexOf(`foot_${side}`);
    for (let r = 0; r < RINGS; r++) {
      const u = r / (RINGS - 1), z = ends[0] + u * (ends[1] - ends[0]), near = spots.filter((p) => Math.abs(p[2] - z) < 260);
      const x0 = Math.min(...near.map((p) => p[0])) - 15, x1 = Math.max(...near.map((p) => p[0])) + 15, top = Math.max(...near.map((p) => p[1])) + 20;
      const close = Math.sqrt(Math.max(0.02, 1 - (2 * u - 1) ** 8)), mid = (x0 + x1) / 2;                          // rounded off at heel and toe
      for (let k = 0; k < ROUND; k++) {
        const a = 2 * Math.PI * k / ROUND, c = Math.cos(a), s = Math.sin(a), square = (v, e) => Math.sign(v) * Math.abs(v) ** e;
        out.positions.push(Math.round(mid + close * (x1 - x0) / 2 * square(c, 0.75)), Math.round((sole + top) / 2 + (s < 0 ? 1 : close) * (top - sole) / 2 * square(s, s < 0 ? 0.35 : 0.85)), Math.round(z));
        out.skin.push(bone, 0, 0); out.weights.push(255, 0, 0);
        if (r) { const p = first + (r - 1) * ROUND, q = (k + 1) % ROUND; made.push(p + k, p + q, p + ROUND + k, p + q, p + ROUND + q, p + ROUND + k); }
      }
    }
    for (const r of [0, RINGS - 1]) for (let k = 1; k < ROUND - 1; k++) { const p = first + r * ROUND; made.push(p, ...(r ? [p + k, p + k + 1] : [p + k + 1, p + k])); }
  }
  out.faces = [...body.faces.slice(0, from), ...made, ...body.faces.slice(from + faces.length)];
  out.groups = body.groups.map((n, i) => (i === part ? made.length / 3 : n));
  return out;
}

/** A player's number, white on black. */
function digits(text = '27') {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d');
  g.fillRect(0, 0, 512, 512); g.fillStyle = g.strokeStyle = '#fff'; g.font = 'bold 600px Arial, Helvetica, sans-serif'; g.textAlign = 'center'; g.lineWidth = 22;
  [...text].forEach((d, i, all) => { const x = 256 + (i - (all.length - 1) / 2) * 244; g.fillText(d, x, 474, 200); g.strokeText(d, x, 474, 200); });               // heavy and square, like the numbers on a jersey
  const map = new THREE.CanvasTexture(c);
  map.generateMipmaps = false; map.minFilter = THREE.LinearFilter;      // the number is cut off sharply at its frame, which would smear smaller copies
  return map;
}

/** The model's clothes end along the edges of its triangles, in a zigzag. This ends them along a straight line on the resting
 *  body instead: shader code for each part, that picks the color by which side of the hem a spot is on. */
function hems(joints, colors, soles) {
  const plain = (part) => `vec3(${new THREE.Color(colors[part]).toArray().map((x) => x.toFixed(4))})`;
  const color = (part) => (part === 'jersey' && colors.stripe ? `mix(${plain('jersey')}, ${plain('stripe')}, smoothstep(-0.12, 0.12, sin(vCloth.x * 82.0)))` : plain(part));      // an official's shirt
  const above = (at, high, low) => `diffuseColor.rgb = mix(${color(low)}, ${color(high)}, smoothstep(-1.0, 1.0, (vCloth.y - ${at}) / max(fwidth(vCloth.y), 1e-5)));`;
  const [a, b] = [joints.shoulder_l, joints.elbow_l], arm = b.map((x, i) => x - a[i]), long = arm.reduce((s, x) => s + x * x, 0);
  const sleeve = `if (abs(vCloth.x) > 0.2 && vCloth.y > 0.24) {
    float down = dot(vec3(abs(vCloth.x), vCloth.yz) - vec3(${a.map((x) => x.toFixed(4))}), vec3(${arm.map((x) => (x / long).toFixed(4))}));
    diffuseColor.rgb = mix(${color('jersey')}, ${color('skin')}, smoothstep(-1.0, 1.0, (down - 0.6) / max(fwidth(down), 1e-5)));
  }`;
  const waist = above('0.18', 'jersey', 'pants'), knee = above('-0.357', 'pants', 'sock');
  return { skin: sleeve, jersey: `${sleeve} else { ${waist} }`, pants: `if (vCloth.y > 0.0) { ${waist} } else { ${knee} }`, sock: knee, shoe: `diffuseColor.rgb = mix(vec3(0.09), diffuseColor.rgb, smoothstep(-1.0, 1.0, (vCloth.y - ${(soles + 0.022).toFixed(4)}) / max(fwidth(vCloth.y), 1e-5)));` };
}

export class Figure {
  constructor(body, helmet, colors, number) {
    this.names = body.bones;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(body.positions.map((x) => x / 1e4), 3));
    const n = body.positions.length / 3, idx = new Uint16Array(n * 4), w = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { idx[4 * i + k] = body.skin[3 * i + k]; w[4 * i + k] = body.weights[3 * i + k] / 255; }
    g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idx, 4));
    g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(w, 4));
    g.setIndex(body.faces);
    g.computeVertexNormals();
    let at = 0;
    body.groups.forEach((count, i) => { g.addGroup(at, count * 3, i); at += count * 3; });

    this.guess = { value: new Float32Array(this.names.length) };
    const seams = hems(body.joints, colors, body.soles);
    this.materials = body.parts.map((part) => this.material(colors[part], part === 'shoe' ? 0.8 : part === 'skin' ? 0.6 : 0.85, part === 'jersey' ? 0.011 : part === 'pants' ? 0.006 : 0, part === 'jersey' && digits(number), colors.number, seams[part] ?? ''));
    this.mesh = new THREE.SkinnedMesh(g, this.materials);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = true;
    this.bones = this.names.map(() => { const b = new THREE.Bone(); b.matrixAutoUpdate = false; this.mesh.add(b); return b; });
    this.mesh.bind(new THREE.Skeleton(this.bones, this.names.map(() => new THREE.Matrix4())), new THREE.Matrix4());

    const rest = Object.fromEntries(Object.entries(body.joints).map(([k, p]) => [k, new THREE.Vector3(...p)]));
    this.rest = bones(rest, new THREE.Vector3(1, 0, 0));
    this.unrest = Object.fromEntries(this.names.map((b) => [b, this.rest[b][0].clone().invert()]));

    // Helmet: scaled to the figure's head, opaque over the skin, colored like the jersey.
    this.helmet = new THREE.Group();
    this.helmetMaterials = [];
    const shell = helmet.clone(true);
    shell.traverse((o) => {
      if (!o.isMesh) return;
      const dark = o.material.color.getHSL({}).l < 0.05;
      o.material = new THREE.MeshStandardMaterial({ color: dark ? '#161616' : colors.helmet, roughness: 0.35, transparent: true });
      o.geometry = round(o.geometry, dark ? 0 : 2);
      o.geometry.computeBoundingBox();
      if (colors.helmetStripe && o.geometry.boundingBox.max.x < 0.1) o.material.color.set(colors.helmetStripe);      // the band over the top
      o.castShadow = o.receiveShadow = true;
      this.helmetMaterials.push(o.material);
    });
    if (colors.cap) {                               // officials wear one instead of a helmet
      const m = new THREE.MeshStandardMaterial({ color: colors.cap, roughness: 0.9, transparent: true, side: THREE.DoubleSide });
      const crown = new THREE.Mesh(new THREE.SphereGeometry(0.112, 24, 12, 0, 2 * Math.PI, 0, Math.PI / 2).scale(0.92, 0.95, 1.08), m), brim = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.085, 0.006, 24).scale(1, 1, 1.15), m);
      crown.position.set(0, 0.86, 0.045); brim.position.set(0, 0.865, 0.135);
      crown.castShadow = brim.castShadow = true;
      shell.visible = false;
      this.helmetMaterials.push(m);
      this.helmet.add(crown, brim);
    }
    shell.scale.setScalar(0.24);
    shell.position.set(0, 0.845, 0.062);
    this.helmet.add(shell);
    this.helmet.matrixAutoUpdate = false;
    this.mesh.add(this.helmet);
    this.joints = Object.fromEntries(JOINTS.map((k) => [k, v()]));
  }

  material(color, roughness, folds, digits, ink, hem) {
    const m = new THREE.MeshStandardMaterial({ color, roughness, transparent: true });
    m.onBeforeCompile = (s) => {                    // guessed body parts fade to grey
      s.uniforms.guess = this.guess;
      if (digits) s.uniforms.digits = { value: digits };
      s.vertexShader = `uniform float guess[${this.names.length}];\nvarying float vGuess;\nvarying vec3 vCloth;\nvarying float vFlat;\n` + s.vertexShader.replace('#include <skinning_vertex>',
        '#include <skinning_vertex>\nvCloth = position;\nvFlat = abs(normal.z);\nvGuess = skinWeight.x * guess[int(skinIndex.x)] + skinWeight.y * guess[int(skinIndex.y)] + skinWeight.z * guess[int(skinIndex.z)];');
      s.fragmentShader = `varying float vGuess;
        ${digits ? `uniform sampler2D digits;\nconst vec3 inkColor = vec3(${new THREE.Color(ink).toArray().map((x) => x.toFixed(4))});` : ''}
        varying vec3 vCloth;
        varying float vFlat;
        float h3(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
        float n3(vec3 p) {
          vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          vec2 o = vec2(0, 1);
          return mix(mix(mix(h3(i), h3(i + o.yxx), f.x), mix(h3(i + o.xyx), h3(i + o.yyx), f.x), f.y),
                     mix(mix(h3(i + o.xxy), h3(i + o.yxy), f.x), mix(h3(i + o.xyy), h3(i + o.yyy), f.x), f.y), f.z);
        }
        float cloth(vec3 p) { p += 0.06 * n3(p * 9.0); return abs(n3(p * vec3(11, 19, 11)) - 0.5) + 0.35 * abs(n3(p * vec3(31, 43, 31)) - 0.5); }
      ` + s.fragmentShader.replace('#include <normal_fragment_maps>', !folds ? '#include <normal_fragment_maps>' : `#include <normal_fragment_maps>
        {                                           // folds in the cloth: shading only, the shape is untouched
          float high = cloth(vCloth) * ${folds.toFixed(4)};
          vec3 sx = dFdx(-vViewPosition), sy = dFdy(-vViewPosition), r1 = cross(sy, normal), r2 = cross(normal, sx);
          float det = dot(sx, r1);
          normal = normalize(abs(det) * normal - sign(det) * (dFdx(high) * r1 + dFdy(high) * r2));
        }`).replace('#include <color_fragment>',
        `#include <color_fragment>
        ${hem}
        ${digits ? `{                               // the number, printed through the resting body from the front and from the back
          vec2 q = vec2((vCloth.z > 0.0 ? 1.0 : -1.0) * vCloth.x, vCloth.y - 0.39) / vec2(0.23, 0.25) + 0.5;
          if (min(q.x, q.y) > 0.0 && max(q.x, q.y) < 1.0) { diffuseColor.rgb = mix(diffuseColor.rgb, inkColor, smoothstep(0.25, 0.75, texture2D(digits, q).r) * smoothstep(0.35, 0.5, vFlat)); }
        }` : ''}
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.30, 0.31, 0.32), 0.85 * vGuess);`);
    };
    m.customProgramCacheKey = () => `folds ${folds} ${digits ? ink : ''} ${hem}`;
    return m;
  }

  /** points: 26 x [x, y, z] in scene space; guess: 0 to 1 per joint, how much of it is a guess; ball: where the holding hand reaches, or null. */
  pose(points, guess, ball) {
    const j = this.joints;
    JOINTS.forEach((k, i) => j[k].fromArray(points, 3 * i));
    delete j.finger_l; delete j.finger_r;
    if (ball) {
      const side = j.wrist_l.distanceTo(ball) < j.wrist_r.distanceTo(ball) ? 'l' : 'r';
      j[`finger_${side}`] = ball;
    }
    const left = sub(j.ear_l, j.ear_r).normalize().addScaledVector(sub(j.shoulder_l, j.shoulder_r).normalize(), 0.5);
    const now = bones(j, left);
    const size = (now.pelvis[1] / this.rest.pelvis[1] + now.thigh_l[1] / this.rest.thigh_l[1] + now.thigh_r[1] / this.rest.thigh_r[1]) / 3;
    this.names.forEach((b, i) => {
      const stretch = now[b][1] ? now[b][1] / this.rest[b][1] : size;
      const thick = b === 'head' || b === 'neck' ? 1.05 : size;
      this.bones[i].matrix.copy(now[b][0]).scale(new THREE.Vector3(thick, b === 'head' ? 1.05 : stretch, thick)).multiply(this.unrest[b]);
      this.guess.value[i] = Math.max(...NEEDS[b].map((k) => guess[JOINTS.indexOf(k)]));
    });
    this.helmet.matrix.copy(this.bones[this.names.indexOf('head')].matrix);
    this.mesh.updateMatrixWorld(true);
  }

  fade(opacity) {
    this.mesh.visible = opacity > 0.01;
    for (const m of [...this.materials, ...this.helmetMaterials]) { m.opacity = opacity; m.depthWrite = opacity > 0.6; }
    this.mesh.castShadow = opacity > 0.6;
  }
}

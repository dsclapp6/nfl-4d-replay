// A player figure that takes on 26 measured joints per moment. The mesh is only the look (assets/body.json,
// made by tools/make_body.py); every bone is placed straight from the measured joints, nothing is animated.
import * as THREE from './vendor/three.module.js';

export const JOINTS = ('nose eye_l eye_r ear_l ear_r shoulder_l shoulder_r elbow_l elbow_r wrist_l wrist_r hip_l hip_r ' +
  'knee_l knee_r ankle_l ankle_r head_top neck pelvis toe_l toe_r small_toe_l small_toe_r heel_l heel_r').split(' ');
const GUESS = new THREE.Color('#f2a900');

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

export class Figure {
  constructor(body, helmet, colors, need) {
    this.need = need;                                  // cameras that must see a joint for it to count as measured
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
    this.materials = body.parts.map((part) => this.material(colors[part], part === 'shoe' ? 0.4 : 0.85));
    this.mesh = new THREE.SkinnedMesh(g, this.materials);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = true;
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
      o.material = new THREE.MeshStandardMaterial({ color: dark ? '#22262b' : colors.helmet, roughness: 0.35, transparent: true });
      o.castShadow = true;
      this.helmetMaterials.push(o.material);
    });
    shell.scale.setScalar(0.275);
    shell.position.set(0, 0.845, 0.062);
    this.helmet.add(shell);
    this.helmet.matrixAutoUpdate = false;
    this.mesh.add(this.helmet);
    this.joints = Object.fromEntries(JOINTS.map((k) => [k, v()]));
  }

  material(color, roughness) {
    const m = new THREE.MeshStandardMaterial({ color, roughness, transparent: true });
    m.onBeforeCompile = (s) => {                    // guessed body parts get amber stripes
      s.uniforms.guess = this.guess;
      s.vertexShader = `uniform float guess[${this.names.length}];\nvarying float vGuess;\n` + s.vertexShader.replace('#include <skinning_vertex>',
        '#include <skinning_vertex>\nvGuess = skinWeight.x * guess[int(skinIndex.x)] + skinWeight.y * guess[int(skinIndex.y)] + skinWeight.z * guess[int(skinIndex.z)];');
      s.fragmentShader = 'varying float vGuess;\n' + s.fragmentShader.replace('#include <color_fragment>',
        `#include <color_fragment>\nfloat stripe = step(0.5, fract((gl_FragCoord.x + gl_FragCoord.y) / 9.0));
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(${GUESS.r.toFixed(3)}, ${GUESS.g.toFixed(3)}, ${GUESS.b.toFixed(3)}), step(0.5, vGuess) * stripe);`);
    };
    return m;
  }

  /** points: 26 x [x, y, z] in scene space; seen: cameras per joint; ball: where the holding hand reaches, or null. */
  pose(points, seen, ball) {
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
      this.guess.value[i] = Math.min(...NEEDS[b].map((k) => seen[JOINTS.indexOf(k)])) < this.need ? 1 : 0;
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

// What the program found, drawn onto the real picture: the field lines, the joints, the ball's outline and where it falls on the grass.
// Everything is a place on the field put through the solved camera, so if a line is off its paint, the camera is wrong.
import * as THREE from './vendor/three.module.js';
import { JOINTS } from './figure.js';
import { HALF, WIDE, widen } from './beam.js';

const BONES = `head_top neck,neck shoulder_l,neck shoulder_r,shoulder_l elbow_l,elbow_l wrist_l,shoulder_r elbow_r,elbow_r wrist_r,neck pelvis,pelvis hip_l,
  pelvis hip_r,hip_l knee_l,knee_l ankle_l,hip_r knee_r,knee_r ankle_r,ankle_l toe_l,ankle_r toe_r`.split(',').map((b) => b.trim().split(' ').map((n) => JOINTS.indexOf(n)));
const BALL = '#ffd23e', PAINT = 'rgb(255 255 255 / .8)', LIMB = '#fff';
const steps = (n, f) => Array.from({ length: n + 1 }, (_, i) => f(i / n));

/** g: a 2D canvas, w by h. The camera must be locked to the picture. sees: per person, one bit for each joint this camera saw; the others are not drawn. */
export function trace(g, w, h, replay, play, sample, sees, scale) {
  const { camera, people, beam, pylon } = replay, near = Math.round(sample), s = play.side;
  const at = (p) => { const q = p.clone().project(camera); return [(q.x + 1) / 2 * w, (1 - q.y) / 2 * h]; };
  const line = (points, color, thick, { closed = false, fill } = {}) => {
    g.beginPath();
    points.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...at(p)));
    if (closed) g.closePath();
    if (fill) { g.fillStyle = fill; g.fill(); }
    if (thick) { g.strokeStyle = color; g.lineWidth = thick * scale; g.stroke(); }
  };
  g.lineCap = g.lineJoin = 'round';
  line(steps(40, (u) => new THREE.Vector3(-9 + 24 * u, 0, 0)), PAINT, 1.5);                      // sideline and goal line
  line(steps(40, (u) => new THREE.Vector3(0, 0, -s * 14 * u)), PAINT, 1.5);
  const box = pylon.children[0], half = box.geometry.parameters, corner = (i) => box.localToWorld(new THREE.Vector3((i & 1 ? 1 : -1) * half.width / 2, (i & 2 ? 1 : -1) * half.height / 2, (i & 4 ? 1 : -1) * half.depth / 2));
  if (pylon.rotation.z === 0) for (let i = 0; i < 8; i++) for (const b of [1, 2, 4]) if (!(i & b)) line([corner(i), corner(i | b)], PAINT, 1);       // its fall is drawn, not measured
  people.forEach((p, who) => {
    if (!p.figure.mesh.visible || sample < p.from || sample > p.to) return;
    const joint = (i) => new THREE.Vector3().fromArray(p.points, 3 * i), saw = (i) => !sees || sees[who] >> i & 1, bones = BONES.filter((b) => b.every(saw));
    for (const [a, b] of bones) line([joint(a), joint(b)], LIMB, 1.6);
    g.fillStyle = LIMB;
    for (const i of new Set(bones.flat())) { g.beginPath(); g.arc(...at(joint(i)), 2.4 * scale, 0, 7); g.fill(); }
  });
  if (!beam.visible) return;
  const floor = beam.points.map((p) => p.clone().setY(0)), range = play.ballRange?.[near];
  if (range) line(widen(floor, range, floor.map((p) => p.clone())), BALL, 1, { closed: true, fill: 'rgb(255 210 62 / .16)' });
  for (let k = 0; k < floor.length; k += 6) line([beam.points[k], floor[k]], 'rgb(255 210 62 / .28)', 1);
  line(floor, BALL, 1.6, { closed: true, fill: 'rgb(255 210 62 / .4)' });
  line(outline(replay.ball, camera), BALL, 2, { closed: true });
}

/** The edge of the ball as this camera sees it. */
function outline(ball, camera) {
  const a = new THREE.Vector3(0, 0, 1).applyQuaternion(ball.quaternion), look = ball.position.clone().sub(camera.position).normalize();
  const x = new THREE.Vector3(0, 1, 0).cross(look).normalize(), y = look.clone().cross(x);
  return steps(47, (u) => {
    const n = x.clone().multiplyScalar(Math.cos(2 * Math.PI * u)).addScaledVector(y, Math.sin(2 * Math.PI * u)), along = n.dot(a), across = Math.sqrt(Math.max(1e-9, 1 - along * along));
    let best = -1, z = 0, r = 0;
    for (let i = 0; i <= 40; i++) {
      const v = Math.sin((i / 40 - 0.5) * Math.PI), radius = WIDE * Math.max(0, 1 - v * v) ** 0.6;
      if (HALF * v * along + radius * across > best) { best = HALF * v * along + radius * across; z = HALF * v; r = radius; }
    }
    return ball.position.clone().addScaledVector(a, z - r * along / across).addScaledVector(n, r / across);
  });
}

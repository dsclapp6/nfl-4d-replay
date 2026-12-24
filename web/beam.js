// The ball's outline, sent straight down to the grass as a thin sheet of light, and a line from it to what it has to reach.
import * as THREE from './vendor/three.module.js';

export const HALF = 0.1415, WIDE = 0.0855;                      // m: half length and half width, the same shape replay4d/outline.py fits
const N = 72, SLICES = 48, FLOOR = 0.034, LINE = 0.006;         // FLOOR: just above the grass blades. LINE: half the width of the outline
const slices = Array.from({ length: SLICES + 1 }, (_, i) => { const u = Math.sin((i / SLICES - 0.5) * Math.PI); return [HALF * u, WIDE * Math.max(0, 1 - u * u) ** 0.6]; });

/** The rim of the ball as seen from straight above: N points on its surface. center, axis: Vector3, axis of length 1. */
export function rim(center, axis, out = Array.from({ length: N }, () => new THREE.Vector3())) {
  const n = new THREE.Vector3();
  for (let k = 0; k < N; k++) {
    n.set(Math.cos(2 * Math.PI * k / N), 0, Math.sin(2 * Math.PI * k / N));
    const along = n.dot(axis), across = Math.sqrt(Math.max(1e-9, 1 - along * along));
    let best = -1, z = 0, r = 0;
    for (const [a, b] of slices) if (a * along + b * across > best) { best = a * along + b * across; z = a; r = b; }
    out[k].copy(center).addScaledVector(axis, z - r * along / across).addScaledVector(n, r / across);
  }
  return out;
}

/** Pushes the outline out by how far the ball may be off along the ground: its rim swept over the ellipse of `range`,
 *  [xx, xy, yy] in m^2 in field axes, already scaled to the share of the time it should hold. */
export function widen(points, [xx, xy, yy], out) {
  points.forEach((p, k) => {
    const a = Math.cos(2 * Math.PI * k / N), b = -Math.sin(2 * Math.PI * k / N), x = xx * a + xy * b, y = xy * a + yy * b, size = Math.sqrt(Math.max(1e-12, a * x + b * y));
    out[k].set(p.x + x / size, p.y, p.z - y / size);
  });
  return out;
}

/** An upright sheet of light on the front edge of the goal line, from the pylon into the field. */
export function buildSheet(side) {
  const g = new THREE.PlaneGeometry(2.4, 0.9, 12, 1).rotateY(Math.PI / 2).translate(0, 0.45 + FLOOR, -side * 1.11), at = g.attributes.position;
  g.setAttribute('color', new THREE.Float32BufferAttribute([...Array(at.count).keys()].flatMap((i) => [1, 1, 1, at.getY(i) > 0.5 ? 0 : Math.min(1, (1.2 - Math.abs(at.getZ(i) + side * 1.11)) / 0.6 + 0.001)]), 4));
  const sheet = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false }));
  sheet.lit = (past) => { sheet.material.color.set(past ? '#ffd23e' : '#ffffff'); sheet.material.opacity = past ? 0.4 : 0.25; };
  sheet.lit(false);
  return sheet;
}

export function buildBeam(color = '#ffd23e') {
  const beam = new THREE.Group(), points = rim(new THREE.Vector3(), new THREE.Vector3(1, 0, 0));
  const strip = (material) => {
    const g = new THREE.BufferGeometry(), index = [];
    for (let k = 0; k < N; k++) { const q = (k + 1) % N; index.push(2 * k, 2 * q, 2 * k + 1, 2 * q, 2 * q + 1, 2 * k + 1); }
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6 * N), 3));
    g.setIndex(index);
    const mesh = new THREE.Mesh(g, material);
    mesh.frustumCulled = false;
    beam.add(mesh);
    return mesh;
  };
  const glow = { color: new THREE.Color(color), transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false };
  const wall = strip(new THREE.MeshBasicMaterial({ ...glow, opacity: 0.13 })), line = strip(new THREE.MeshBasicMaterial(glow));
  const spot = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ ...glow, opacity: 0.3 }));
  spot.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * N), 3));
  spot.geometry.setIndex(Array.from({ length: N - 2 }, (_, k) => [0, k + 2, k + 1]).flat());
  spot.frustumCulled = false;
  beam.add(spot);
  const far = strip(new THREE.MeshBasicMaterial({ ...glow, opacity: 0.55 })), wide = spot.clone();
  wide.geometry = spot.geometry.clone();
  wide.material = new THREE.MeshBasicMaterial({ ...glow, opacity: 0.16 });
  beam.add(wide);
  const pushed = points.map((p) => p.clone());
  beam.points = points;
  /** aside: how far the ball is drawn from where it was measured. The area it could be in stays put. */
  beam.place = (center, axis, range, aside = { x: 0, z: 0 }) => {
    rim(center, axis, points);
    far.visible = wide.visible = Boolean(range);
    if (range) {
      const e = far.geometry.attributes.position, h = wide.geometry.attributes.position;
      widen(points, range, pushed).forEach((p, k) => {
        const x = Math.cos(2 * Math.PI * k / N) * LINE / 2, z = Math.sin(2 * Math.PI * k / N) * LINE / 2;
        p.x -= aside.x; p.z -= aside.z;
        e.setXYZ(2 * k, p.x - x, FLOOR, p.z - z); e.setXYZ(2 * k + 1, p.x + x, FLOOR, p.z + z); h.setXYZ(k, p.x, FLOOR - 0.002, p.z);
      });
      e.needsUpdate = h.needsUpdate = true;
    }
    const w = wall.geometry.attributes.position, l = line.geometry.attributes.position, s = spot.geometry.attributes.position;
    points.forEach((p, k) => {
      const x = Math.cos(2 * Math.PI * k / N) * LINE, z = Math.sin(2 * Math.PI * k / N) * LINE;
      w.setXYZ(2 * k, p.x, p.y, p.z); w.setXYZ(2 * k + 1, p.x, FLOOR, p.z);
      l.setXYZ(2 * k, p.x - x, FLOOR, p.z - z); l.setXYZ(2 * k + 1, p.x + x, FLOOR, p.z + z);
      s.setXYZ(k, p.x, FLOOR - 0.001, p.z);
    });
    for (const a of [w, l, s]) a.needsUpdate = true;
  };
  return beam;
}

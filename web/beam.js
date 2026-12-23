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
  beam.points = points;
  beam.place = (center, axis) => {
    rim(center, axis, points);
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

// The corner of the field: turf, paint, pylon, the two planes that decide the call, and the stands.
// Scene space: x downfield from the goal line, y up, z = -(distance into the field from the sideline).
import * as THREE from './vendor/three.module.js';

export const YD = 0.9144, IN = 0.0254, PYLON = 4 * IN, PYLON_H = 18 * IN;
const WIDTH = 160 / 3 * YD;

function rect(x0, x1, y0, y1) { return [x0, x1, y0, y1]; }

/** Painted marks as flat rectangles merged in one mesh. y runs from the sideline into the field. */
function paint(rects, color, height) {
  const pos = [];
  for (const [x0, x1, y0, y1] of rects) pos.push(x0, 0, -y0, x1, 0, -y0, x1, 0, -y1, x0, 0, -y0, x1, 0, -y1, x0, 0, -y1);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.95 }));
  m.position.y = height;
  m.receiveShadow = true;
  return m;
}

function turf() {
  const size = 256, c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d'), img = g.createImageData(size, size);
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let i = 0; i < size * size; i++) {
    const shade = 0.82 + 0.3 * random();
    img.data.set([52 * shade, 92 * shade, 48 * shade, 255], 4 * i);
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  return t;
}

function number(text, x) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 192;
  const g = c.getContext('2d');
  g.fillStyle = '#e9ece8'; g.font = 'bold 190px Georgia, serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text[0], 62, 102); g.fillText(text[1], 194, 102);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(10 * 12 * IN, 6 * 12 * IN),
    new THREE.MeshStandardMaterial({ map: new THREE.CanvasTexture(c), transparent: true, roughness: 0.95, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(x, 0.006, -39 * 12 * IN);
  return m;
}

export function buildField(offset) {
  const field = new THREE.Group(), [shift, gap] = offset;
  const map = turf();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(150, 95), new THREE.MeshStandardMaterial({ map, roughness: 1 }));
  map.repeat.set(150, 95);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(50 * YD, 0, -WIDTH / 2);
  ground.receiveShadow = true;
  field.add(ground);
  const bands = [];
  for (let k = 0; k < 20; k++) if (k % 2) bands.push(rect(5 * YD * k, 5 * YD * (k + 1), 0, WIDTH));
  const dark = paint(bands, '#24451f', 0.002);
  Object.assign(dark.material, { transparent: true, opacity: 0.35, depthWrite: false });
  field.add(dark);

  const white = [rect(-10 * YD - 1.83, 110 * YD + 1.83, -6 * 12 * IN, 0), rect(-10 * YD - 1.83, 110 * YD + 1.83, WIDTH, WIDTH + 1.83), rect(110 * YD, 110 * YD + 1.83, 0, WIDTH), rect(100 * YD, 100 * YD + 8 * IN, 0, WIDTH), rect(-10 * YD - 1.83, -10 * YD, 0, WIDTH), rect(-8 * IN, 0, 0, WIDTH)];
  for (let k = 1; k < 100; k++) {
    const x = k * YD + shift;
    white.push(k % 5 ? rect(x - 2 * IN, x + 2 * IN, gap, gap + 24 * IN) : rect(x - 2 * IN, x + 2 * IN, gap, WIDTH));
    if (k % 5) white.push(rect(x - 2 * IN, x + 2 * IN, 21.56, 22.17));
  }
  field.add(paint(white, '#dfe4df', 0.004));
  for (let k = 10; k < 100; k += 10) field.add(number(`${Math.min(k, 100 - k)}`, k * YD + shift));
  return field;
}

export function buildPylon() {
  const hinge = new THREE.Group(), m = new THREE.Mesh(new THREE.BoxGeometry(PYLON, PYLON_H, PYLON),
    new THREE.MeshStandardMaterial({ color: '#ff6a1a', roughness: 0.6 }));
  m.position.set(PYLON / 2, PYLON_H / 2, PYLON / 2);
  m.castShadow = true;
  hinge.add(m);
  hinge.position.set(-PYLON, 0, 0);             // turns about the edge away from the field of play
  return hinge;
}

export function buildPlane(kind) {
  const color = kind === 'goal' ? '#3fb950' : '#4ea3ff', w = kind === 'goal' ? 8 : 9, h = 2.6;
  const g = new THREE.PlaneGeometry(w, h), group = new THREE.Group();
  group.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })));
  group.add(new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.8 })));
  group.position.y = h / 2;
  if (kind === 'goal') { group.rotation.y = Math.PI / 2; group.position.z = -w / 2 + PYLON; }
  else group.position.x = w / 2 - 3;
  return group;
}

/** The stands (assets/stadium.glb) turned and scaled to surround a full-size field. Scenery only: not this play's stadium. */
export function placeStadium(model) {
  const look = { '20___Default': '#4d5a62', '14___Default': '#2b363d', '01___Default': '#59646b', 'Material__694': '#3b464c' };
  const unused = ['08___Default', '04___Default'];            // the model's own grass
  const stands = new THREE.Group(), drop = [];
  model.traverse((o) => {
    if (!o.isMesh) return;
    if (unused.includes(o.material.name)) drop.push(o);
    if (look[o.material.name]) o.material.color.set(look[o.material.name]);
    o.material.roughness = 1; o.material.metalness = 0;
  });
  drop.forEach((o) => o.removeFromParent());
  model.position.set(-27, -31, 0);                            // the middle of its field to the origin
  stands.add(model);
  stands.rotation.y = Math.PI / 2;
  stands.scale.setScalar(1.15);
  stands.position.set(50 * YD, 0, -WIDTH / 2);
  return stands;
}

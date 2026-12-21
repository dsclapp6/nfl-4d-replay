// The page: read a clip, let the visitor line up the field and mark the ball, then have the engine rebuild the play.
import * as replay from './replay.js';

const FPS = 30, LONG_SIDE = 640, MOST_SECONDS = 40, DOWNLOAD = 88e6;      // FPS and size match replay4d/browser.py
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

class Refusal extends Error {}                       // the method says, in words, why it cannot go on
class Stopped extends Error {}                       // the visitor pressed cancel

// ---- the engine: Python in one worker, the networks in another ----
let generation = 0, starting = null, workers = [], nextId = 1;
const waiting = new Map();

function engine() {
  starting ??= new Promise((ready, failed) => {
    generation++;
    let up = 0, loaded = 0;
    const python = new Worker('engine.js', { type: 'module' }), nets = new Worker('net.js', { type: 'module' });
    workers = [python, nets];
    const hear = ({ data }) => {
      if (data.bytes) { loaded += data.bytes; onLoad(loaded); }
      else if (data.net) nets.postMessage(data.net, [data.net.port]);
      else if (data.ready) { if (++up === 2) ready(python); }
      else if (data.id == null) failed(new Error(data.failed));
      else {
        const w = waiting.get(data.id);
        if (data.say) w?.say?.(data.say);
        else if (data.report) w?.report?.(data.report);
        else if (w) {
          waiting.delete(data.id);
          if (data.refused) w.no(new Refusal(data.refused)); else if (data.failed) w.no(new Error(data.failed)); else w.ok(data.value);
        }
      }
    };
    for (const w of workers) { w.onmessage = hear; w.onerror = (e) => failed(new Error(e.message || 'The engine could not start.')); }
  });
  starting.catch(stopEngine);
  return starting;
}
let onLoad = () => {};

function stopEngine(why = new Stopped()) {
  workers.forEach((w) => w.terminate());
  workers = []; starting = null;
  for (const w of waiting.values()) w.no(why);
  waiting.clear();
}

async function ask(fn, args = [], { films, say, report } = {}) {
  const python = await engine(), id = nextId++;
  return new Promise((ok, no) => {
    waiting.set(id, { ok, no, say, report });
    python.postMessage({ id, fn, args, films });
  });
}

// ---- one camera angle and what is known about it ----
let angles = [], now = null, clip = null, count = 0;
const bytes = (blobs) => Promise.all(blobs.map(async (b) => new Uint8Array(await b.arrayBuffer())));
const WORK = {
  add: async (a) => { await ask('drop_shot', [a.name]); await ask('add_shot', [a.name, a.rate], { films: await bytes(a.frames) }); },
  field: async (a) => { a.fit = await ask('fit_field', [a.name, a.fieldFrame, a.marks]); },
  follow: async (a) => { doing('Following the camera'); a.follow = await ask('follow_field', [a.name]); },
  ball: async (a) => { a.path = await ask('ball_path', [a.name, a.ball]); },
  carrier: async (a) => {
    doing('Finding the runner', angles.length > 1 ? `Angle ${angles.indexOf(a) + 1} of ${angles.length}` : '');
    a.carrier = await ask('find_carrier', [a.name], { report: (r) => watch(a, r, .5) });
  },
};
const STAGES = Object.keys(WORK);

/** Do every step up to `last` that this engine has not done for this angle yet. A cancelled engine forgets; the marks stay here. */
async function ensure(a, last) {
  await engine();
  for (const s of STAGES.slice(0, STAGES.indexOf(last) + 1)) {
    if (a.done[s] === generation) continue;
    await WORK[s](a);
    a.done[s] = generation;
  }
}
const changed = (a, from) => STAGES.slice(STAGES.indexOf(from)).forEach((s) => delete a.done[s]);

// ---- what is on screen ----
let step = 'clip';                                   // clip: nothing of the visitor's is being worked on, and the page shows the replay

function go(name) {
  step = name;
  const busy = name !== 'clip';
  document.body.classList.toggle('busy', busy);
  $('tool').hidden = !busy;
  for (const d of document.querySelectorAll('[data-step]')) d.hidden = d.dataset.step !== name;
  const film = ['long', 'moment', 'field', 'ball'].includes(name) || (name === 'work' && (now?.frames.length || now?.live));
  $('tool').classList.toggle('bare', !film && name !== 'shots');
  $('shots').hidden = name !== 'shots';
  $('film').hidden = !film;
  $('scrubber').hidden = !film || name === 'work';
  if (!['field', 'ball'].includes(name)) setHandles([]);
  $('zoom').hidden = !['field', 'ball'].includes(name);
  if ($('zoom').hidden) zoom(false);
  paint();
}

function doing(what, detail = '', share = null) {
  if (step !== 'work' || ($('film').hidden && (now?.frames.length || now?.live))) go('work');
  if ($('doing').textContent !== what) $('doing').textContent = what;
  $('detail').textContent = detail;
  const bar = $('bar');
  bar.hidden = share === null;
  if (share !== null) { bar.firstElementChild.style.width = `${100 * share}%`; bar.setAttribute('aria-valuenow', Math.round(100 * share)); }
}

function loading(what) {
  doing(what);
  onLoad = (n) => { if (step === 'work') doing(what, 'Fetching the program, the first time only.', clamp(n / DOWNLOAD, 0, 1)); };
}

/** Run something that takes a while. Whatever goes wrong ends in a sentence on screen. */
async function attempt(job, after) {
  try { await job(); after?.(); }
  catch (e) {
    if (e instanceof Stopped) return;
    if (!(e instanceof Refusal)) { console.error(e); stopEngine(); }
    const known = e instanceof Refusal, text = e.message.trim();
    $('stopTitle').textContent = known ? "Can't rebuild this one" : 'Fumble';
    $('why').textContent = known ? `${text[0].toUpperCase()}${text.slice(1)}${/[.?!]$/.test(text) ? '' : '.'}`
      : /memory|allocation/i.test(text) ? 'The browser ran out of memory. Try a shorter shot.' : 'Something broke on our side. Your marks are kept.';
    $('fix').hidden = !now?.marks; $('another').hidden = !!now?.marks;
    go('stopped');
  }
}

// ---- the picture: frame, drawn field, ball path, skeleton ----
const view = { zoom: 1, at: [.5, .5] }, cache = new Map();
let frame = 0, bones = null, shown = 0, handles = [];
const PAIRS = '17 18 18 19 18 5 18 6 5 7 7 9 6 8 8 10 19 11 19 12 11 13 13 15 12 14 14 16 15 20 16 21 15 24 16 25'.split(' ').map(Number);

async function picture(blob) {
  if (!cache.has(blob)) {
    cache.set(blob, await createImageBitmap(blob));
    if (cache.size > 24) { const [k, v] = cache.entries().next().value; v.close(); cache.delete(k); }
  }
  return cache.get(blob);
}

function layout() {
  const { clientWidth: W, clientHeight: H } = $('film'), [w, h] = now?.size ?? [16, 9];
  const k = Math.min(W / w, H / h) * view.zoom;
  const mid = (room, size, at) => (size * k <= room ? (room - size * k) / 2 : clamp(room / 2 - at * size * k, room - size * k, 0));
  return { k, x: mid(W, w, view.at[0]), y: mid(H, h, view.at[1]), W, H };
}

async function paint() {
  const c = $('frame'), turn = ++shown, blob = now?.frames?.[frame] ?? now?.live;
  if ($('film').hidden || !blob) return;
  const img = await picture(blob);
  if (turn !== shown) return;                          // a newer frame is on its way
  const dpr = devicePixelRatio, { k, x, y, W, H } = layout(), g = c.getContext('2d');
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, c.width, c.height);
  g.setTransform(k * dpr, 0, 0, k * dpr, x * dpr, y * dpr);
  g.drawImage(img, 0, 0, ...now.size);
  overlay(g, 1 / k);
  for (const h of handles) Object.assign(h.el.style, { left: `${x + h.at[0] * k}px`, top: `${y + h.at[1] * k}px` });
  for (const h of handles) h.el.classList.toggle('flip', x + h.at[0] * k > W - 110);
}

function overlay(g, px) {
  const line = (pts, color, width) => {
    g.beginPath(); pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
    g.lineWidth = width * px; g.strokeStyle = color; g.lineJoin = g.lineCap = 'round'; g.stroke();
  };
  const field = step === 'field' ? (now.done.field && frame === now.fieldFrame ? now.fit?.lines : null) : step === 'ball' ? now.follow?.lines[frame - now.follow.first] : null;
  for (const l of field ?? []) { line(l, '#000a', 3); line(l, '#f4f0ea', 1.4); }
  if (step === 'ball' && now.path) {
    const near = now.path.path.map((p, i) => [p, i + now.path.first]).filter(([, f]) => Math.abs(f - frame) < 20).map(([p]) => p);
    if (near.length > 1) line(near, '#ff6a1a99', 1.5);
  }
  if (bones?.frame === frame && step === 'work') for (let i = 0; i < PAIRS.length; i += 2) {
    const [a, b] = [PAIRS[i], PAIRS[i + 1]], ok = Math.min(bones.score[a], bones.score[b]) > .3;
    line([bones.kp.slice(2 * a, 2 * a + 2), bones.kp.slice(2 * b, 2 * b + 2)], ok ? '#f4f0ea' : '#5c5751', 2.5);
  }
}

function watch(a, report, every) {
  now = a; frame = report.frame; bones = report;
  doing($('doing').textContent, $('detail').textContent, report.share);
  paint();
}

new ResizeObserver(() => paint()).observe($('film'));

// ---- handles: draggable dots, also moved with the arrow keys ----
function setHandles(list) {
  const same = list.length === handles.length && list.every((h, i) => h.key === handles[i].key);
  if (!same) {
    $('handles').replaceChildren();
    handles = list.map((h) => {
      const el = document.createElement('button');
      el.type = 'button'; el.className = 'handle'; el.append(document.createElement('span'));
      if (h.tone) el.style.setProperty('--tone', h.tone);
      $('handles').append(el);
      return { el };
    });
    handles.forEach((h) => grab(h));
  }
  list.forEach((h, i) => {
    const { el } = Object.assign(handles[i], h);
    el.classList.toggle('ghost', !!h.ghost);
    el.firstChild.textContent = h.label;
    el.setAttribute('aria-label', `${h.label}. Drag, or move with the arrow keys.`);
  });
  paint();
}

const toPicture = (e, off = [0, 0]) => {
  const r = $('film').getBoundingClientRect(), { k, x, y } = layout();
  return [clamp((e.clientX - r.left + off[0] - x) / k, 0, now.size[0] - 1), clamp((e.clientY - r.top + off[1] - y) / k, 0, now.size[1] - 1)];
};

function grab(h) {
  let held = null, off;
  h.el.onpointerdown = (e) => {                        // dots can overlap: the nearest one takes the press, not the one on top
    const far = (d) => { const r = d.el.getBoundingClientRect(); return [r.left + r.width / 2 - e.clientX, r.top + r.height / 2 - e.clientY]; };
    held = handles.reduce((a, b) => (Math.hypot(...far(b)) < Math.hypot(...far(a)) ? b : a), h);
    off = far(held);
    h.el.setPointerCapture(e.pointerId);
    held.el.classList.add('held'); held.el.focus();
    magnify(held.at);
  };
  h.el.onmousedown = (e) => e.preventDefault();        // or the browser would give the arrow keys to the dot on top
  h.el.onpointermove = (e) => { if (held) { held.at = toPicture(e, off); view.last = held.at; paint(); magnify(held.at); } };
  h.el.onpointerup = h.el.onpointercancel = () => {
    if (!held) return;
    const d = held;
    held = null; d.el.classList.remove('held'); $('loupe').hidden = true; d.moved(d.at);
  };
  h.el.onkeydown = (e) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d) return;
    e.preventDefault(); e.stopPropagation();
    const s = e.shiftKey ? 8 : .5;
    h.at = [clamp(h.at[0] + d[0] * s, 0, now.size[0] - 1), clamp(h.at[1] + d[1] * s, 0, now.size[1] - 1)];
    view.last = h.at;
    paint();
    clearTimeout(h.later); h.later = setTimeout(() => h.moved(h.at), 350);
  };
}

async function magnify([u, v]) {
  const c = $('loupe'), g = c.getContext('2d'), s = 300, k = 9, img = await picture(now.frames[frame]);
  const { x, k: scale } = layout();
  c.classList.toggle('right', x + u * scale < 230);
  c.hidden = false;
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#000'; g.fillRect(0, 0, s, s);
  g.imageSmoothingEnabled = false;
  g.setTransform(k, 0, 0, k, s / 2 - u * k, s / 2 - v * k); g.drawImage(img, 0, 0, ...now.size);
  g.setTransform(1, 0, 0, 1, 0, 0); g.strokeStyle = '#ff6a1a'; g.lineWidth = 2;
  g.beginPath(); g.moveTo(s / 2, 0); g.lineTo(s / 2, s / 2 - 12); g.moveTo(s / 2, s / 2 + 12); g.lineTo(s / 2, s);
  g.moveTo(0, s / 2); g.lineTo(s / 2 - 12, s / 2); g.moveTo(s / 2 + 12, s / 2); g.lineTo(s, s / 2); g.stroke();
}

function zoom(on) {
  view.zoom = on ? 3 : 1;
  const at = view.last ?? handles[0]?.at;
  if (on && at && now) view.at = [at[0] / now.size[0], at[1] / now.size[1]];
  $('zoom').setAttribute('aria-pressed', on); $('zoom').textContent = on ? 'Zoom out' : 'Zoom in';
  paint();
}
$('zoom').onclick = () => zoom(view.zoom === 1);

// ---- moving through frames ----
let moved = () => {};
function scrubTo(f, first, last, then) {
  if (then) moved = then;
  if (first !== undefined) { $('scrub').min = first; $('scrub').max = last; }
  frame = clamp(Math.round(f), +$('scrub').min, +$('scrub').max);
  $('scrub').value = frame;
  $('scrub').setAttribute('aria-valuetext', step === 'long' ? `${frame} seconds` : `Frame ${frame - $('scrub').min + 1}`);
  moved(frame);
  paint();
}
$('scrub').oninput = () => scrubTo(+$('scrub').value);
$('back').onclick = () => scrubTo(frame - 1);
$('ahead').onclick = () => scrubTo(frame + 1);

// ---- reading a clip ----
async function seek(video, t) {
  await new Promise((ok, no) => {
    const late = setTimeout(() => no(new Refusal('The browser stopped reading this clip. Try saving it again as an MP4')), 20000);
    video.onseeked = () => { clearTimeout(late); ok(); };
    video.currentTime = t;
  });
}

async function open(file) {
  const video = document.createElement('video');
  Object.assign(video, { muted: true, playsInline: true, preload: 'auto' });
  await new Promise((ok, no) => {
    const bad = () => no(new Refusal('This browser can\'t open that file. An MP4 with H.264 video works everywhere'));
    video.onloadeddata = ok; video.onerror = bad; setTimeout(bad, 20000);
    video.src = URL.createObjectURL(file);
  });
  if (!video.videoWidth) throw new Refusal('There is no picture in that file');
  if (!Number.isFinite(video.duration)) { await seek(video, 1e7); await seek(video, 0); }      // some recordings don't say how long they are
  return video;
}

/** Frames between two times as JPEGs, showing each one as it comes. */
async function* frames(video, from, to) {
  const k = Math.min(1, LONG_SIDE / Math.max(video.videoWidth, video.videoHeight));
  const size = [video.videoWidth, video.videoHeight].map((v) => Math.round(v * k / 2) * 2);
  const encoder = new Worker('jpeg.js');
  const n = Math.max(1, Math.floor((to - from) * FPS));
  try {
    for (let i = 0; i < n; i++) {
      const t = Math.min(from + (i + .5) / FPS, video.duration - .001);
      await seek(video, t);
      if (Math.abs(video.currentTime - t) > .1) throw new Refusal('This browser can\'t step through that clip. Try saving it again as an MP4');
      const img = await createImageBitmap(video);
      const blob = await new Promise((ok, no) => { encoder.onmessage = (e) => ok(e.data); encoder.onerror = no; encoder.postMessage({ img, size }, [img]); });
      yield { blob, share: (i + 1) / n, size };
    }
  } finally { encoder.terminate(); }
}

let reading = 0;
async function read(video, from, to, name) {
  const mine = ++reading, out = { name, frames: [], size: null, from };
  now = { frames: [], done: {}, size: [16, 9] };
  doing('Reading the clip', '', 0);
  for await (const f of frames(video, from, to)) {
    if (mine !== reading) throw new Stopped();
    out.frames.push(f.blob); out.size = now.size = f.size;
    if (out.frames.length % 3 === 1) { now.live = f.blob; doing('Reading the clip', '', f.share); paint(); }
  }
  return out;
}

const supported = () => {
  if (!self.crossOriginIsolated || !self.OffscreenCanvas) throw new Refusal('This browser is missing something the engine needs (shared memory). A current Chrome, Edge, Firefox or Safari works');
};

function choose(file) {
  if (!file) return;
  attempt(async () => {
    supported();
    if (file.type && !file.type.startsWith('video/')) throw new Refusal('That is not a video');
    now = null;
    doing('Opening the clip');
    const video = await open(file);
    engine().catch(() => {});                         // fetch the engine while the clip is being read
    if (video.duration <= MOST_SECONDS + 1) return cut(await read(video, 0, video.duration, file.name));
    now = { frames: [], done: {}, size: [video.videoWidth, video.videoHeight] };
    go('long');
    let busy = false, want;
    scrubTo(0, 0, Math.floor(video.duration - 2), async (s) => {
      want = s;
      if (busy) return;
      busy = true;
      while (want !== undefined) {
        const t = want; want = undefined;
        for await (const f of frames(video, t, t + 1 / FPS)) { if (step === 'long') { now.live = f.blob; now.size = f.size; paint(); } }
      }
      busy = false;
    });
    $('read').onclick = () => attempt(async () => cut(await read(video, frame, Math.min(frame + MOST_SECONDS, video.duration), file.name)));
  });
}

async function cut(c) {
  clip = c;
  loading('Looking for camera cuts');
  clip.cuts = await ask('cuts', [], { films: await bytes(clip.frames) });
  if (!clip.cuts.length) throw new Refusal('No steady shot of half a second or more was found in this clip');
  if (clip.cuts.length === 1) moment(clip.cuts[0]); else pickShot();
}

function pickShot() {
  $('shots').replaceChildren(...clip.cuts.map(([a, b], i) => {
    const el = document.createElement('button'), img = document.createElement('img');
    el.type = 'button';
    img.src = URL.createObjectURL(clip.frames[(a + b) >> 1]); img.alt = `Shot ${i + 1}, ${((b - a + 1) / FPS).toFixed(1)} seconds`; img.onload = () => URL.revokeObjectURL(img.src);
    el.classList.toggle('used', angles.some((q) => q.clip === clip && q.cut === a));
    el.append(img);
    el.onclick = () => moment([a, b]);
    return el;
  }));
  go('shots');
}

function moment([a, b]) {
  now = { name: `a${++count}`, clip, cut: a, frames: clip.frames.slice(a, b + 1), size: clip.size, done: {}, ball: {} };
  $('rate').value = angles.length ? '4' : '1';
  go('moment');
  scrubTo((b - a) / 2, 0, b - a, () => {});
}

$('moment').onclick = () => {
  const rate = +$('rate').value, key = frame;
  const a = Math.max(0, key - Math.min(45 * rate, 150)), b = Math.min(now.frames.length, key + Math.min(25 * rate, 90) + 1);
  now = { ...now, rate, frames: now.frames.slice(a, b), key: key - a, fieldFrame: key - a };
  attempt(async () => {
    loading('Looking for the pylon');
    await ensure(now, 'add');
    const found = await ask('propose_field', [now.name, now.fieldFrame]);
    const [w, h] = now.size;
    now.marks = found ?? { top: [w * .45, h * .5], bottom: [w * .45, h * .6], goal: [w * .6, h * .4], side: [w * .65, h * .65] };
    now.guessed = true;
    field();
  });
};

// ---- lining up the field ----
$('yards').append(...Array.from({ length: 10 }, (_, i) => new Option(`${i + 1}-yard line`, i + 1)));
const NAMES = { top: 'Pylon top', bottom: 'Pylon base', goal: 'Goal line', side: 'Sideline', yard: 'Yard line' };
const TONES = { goal: '#f4f0ea', side: '#f4f0ea', yard: '#f4f0ea' };

function field() {
  go('field');
  $('yards').value = now.marks.yards ?? '';
  const place = () => setHandles(frame === now.fieldFrame ? Object.keys(NAMES).filter((k) => now.marks[k]).map((k) => ({
    key: k, label: k === 'yard' ? `${now.marks.yards}-yard line` : NAMES[k], tone: TONES[k], at: now.marks[k], moved: (at) => { now.marks[k] = at; now.guessed = false; refit(); } })) : []);
  scrubTo(now.fieldFrame, 0, now.frames.length - 1, (f) => { if (f !== now.fieldFrame) { now.fieldFrame = f; refit(); } place(); });
  now.place = place;
  refit();
}

let fitting = null, again = false;
async function refit() {
  changed(now, 'field');
  $('fieldDone').disabled = true;
  if (fitting) { again = true; return; }
  const a = now;
  $('fit').textContent = 'Fitting';
  try { fitting = ensure(a, 'field'); await fitting; }
  catch (e) { fitting = null; if (!(e instanceof Stopped)) attempt(() => { throw e; }); return; }
  fitting = null;
  if (again) { again = false; changed(a, 'field'); return refit(); }
  if (step !== 'field' || now !== a) return;
  const f = a.fit, off = !f || f.misfit > 4;
  $('fit').textContent = off ? 'Those dots disagree. Put the goal line and sideline dots on their lines.'
    : f.weak ? 'Pick a yard line and drag its dot onto that line.'
    : a.guessed ? 'Drag the dots until the lines sit on the paint.' : 'The dots agree. Check the lines against the paint.';
  $('fieldDone').disabled = off || f.weak;
  paint();
}

$('yards').onchange = () => {
  const k = +$('yards').value, { bottom, side } = now.marks;
  if (k) { now.marks.yards = k; now.marks.yard ??= bottom.map((v, i) => v + .6 * (side[i] - v)); }
  else { delete now.marks.yards; delete now.marks.yard; }
  now.place(); refit();
};

$('fieldDone').onclick = () => attempt(async () => {
  now.guessed = false;
  loading('Following the camera');
  await ensure(now, 'follow');
  ball();
});

// ---- marking the ball ----
function ball() {
  const { first, last } = now.follow;
  go('ball');
  for (const f of Object.keys(now.ball)) if (f < first || f > last) delete now.ball[f];
  scrubTo(now.key, first, last, ring);
  if (Object.keys(now.ball).length) trace(); else tell();
}

function ring() {
  const mark = now.ball[frame], i = frame - (now.path?.first ?? 1e9), ghost = now.path?.path[i];
  const keys = Object.keys(now.ball).map(Number), near = keys.sort((a, b) => Math.abs(a - frame) - Math.abs(b - frame))[0];
  const at = mark ?? ghost ?? now.ball[near] ?? [now.size[0] / 2, now.size[1] / 2];
  setHandles([{ key: 'ball', label: 'Ball', at, ghost: !mark, moved: markBall }]);
}

function markBall(at) { now.ball[frame] = at; changed(now, 'ball'); ring(); tell(); trace(); }
$('frame').onpointerdown = (e) => { if (step === 'ball') markBall(toPicture(e)); };

let tracing = null;
async function trace() {
  if (tracing) { tracing = 'again'; return; }
  const a = now;
  do {
    tracing = 'busy';
    try { await ensure(a, 'ball'); } catch (e) { tracing = null; if (!(e instanceof Stopped)) attempt(() => { throw e; }); return; }
    if (tracing === 'again') changed(a, 'ball');
  } while (tracing === 'again');
  tracing = null;
  if (step === 'ball' && now === a) { ring(); tell(); }
}

function tell() {
  const keys = Object.keys(now.ball).map(Number).sort((a, b) => a - b);
  $('marks').replaceChildren(...keys.map((f) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = `${f - now.follow.first + 1}`; b.setAttribute('aria-label', `Marked frame ${b.textContent}`); b.onclick = () => scrubTo(f);
    return b;
  }));
  const span = keys.length > 1 ? keys.at(-1) - keys[0] : 0, short = span < 8;
  $('ballNote').textContent = !keys.length ? 'Put the ring on the ball in three spread-out frames.' : keys.length < 3 ? `${3 - keys.length} more.` : short ? 'Spread the marks further apart.' : 'Slide through and check that the ring stays on the ball.';
  $('ballDone').disabled = keys.length < 3 || short;
}

$('ballDone').onclick = () => { if (!angles.includes(now)) angles.push(now); ready(); };

// ---- one or more angles are marked ----
function ready() {
  now = angles.at(-1); frame = now.key;
  $('readyTitle').textContent = angles.length === 1 ? 'One angle ready' : `${angles.length} angles ready`;
  $('readyNote').textContent = angles.length === 1 ? 'A second angle of the same dive adds depth and a call.' : '';
  $('angles').replaceChildren(...angles.map((a, i) => {
    const li = document.createElement('li'), edit = document.createElement('button'), drop = document.createElement('button'), act = document.createElement('div');
    edit.type = drop.type = 'button'; edit.textContent = 'Edit'; drop.textContent = 'Remove';
    edit.onclick = () => { now = a; field(); };
    drop.onclick = () => { angles.splice(i, 1); ask('drop_shot', [a.name]).catch(() => {}); if (angles.length) ready(); else restart(); };
    act.append(edit, ' ', drop); li.append(angles.length > 1 ? `Angle ${i + 1}` : '', act);
    return li;
  }));
  $('moreShot').hidden = !(clip?.cuts?.length > 1);
  go('ready');
}
$('moreShot').onclick = pickShot;

$('rebuild').onclick = () => attempt(async () => {
  loading('Starting');
  for (const a of angles) await ensure(a, 'carrier');
  doing('Rebuilding');
  const say = (text) => {
    const n = /^disturbed (\d+)/.exec(text);
    if (n) doing('Testing the call', `Rebuild ${n[1]} of 60.`, n[1] / 60);
    else if (/^[A-Z]/.test(text) && !text.includes(':')) doing(text);
  };
  const play = await ask('rebuild', [angles.map((a) => a.name)], { say, report: (r) => watch(angles[0], r) });
  finished(play);
});

function finished(play) {
  go('clip');
  replay.present(play, true);
}
$('improve').onclick = ready;
$('fix').onclick = () => { if (now.follow) ready(); else field(); };

function restart() {
  reading++; angles = []; now = clip = null;
  go('clip');
  if (document.body.classList.contains('own')) replay.present(story);
}
for (const b of document.querySelectorAll('.again')) b.onclick = restart;

$('cancel').onclick = () => {
  reading++;
  stopEngine();
  if (now?.marks && angles.includes(now)) ready(); else if (now?.marks) field(); else if (angles.length) ready(); else if (clip?.cuts) pickShot(); else restart();
};

// ---- ways in ----
for (const id of ['pick', 'moreFile', 'otherFile']) $(id).onchange = (e) => { const [file] = e.target.files; e.target.value = ''; choose(file); };
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('over'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('over'); });
addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('over'); if (['clip', 'ready', 'stopped'].includes(step)) choose(e.dataTransfer.files[0]); });

$('sample').onclick = () => attempt(async () => {
  supported();
  engine().catch(() => {});
  const made = await (await fetch('sample/sample.json')).json();
  angles = [];
  for (const [i, s] of made.entries()) {
    const video = await open(await (await fetch(`sample/${s.file}`)).blob()), c = await read(video, 0, video.duration, s.file);
    angles.push({ name: `a${++count}`, clip: c, cut: 0, size: c.size, done: {}, ...s, frames: c.frames });
    clip = { ...c, cuts: [[0, c.frames.length - 1]] };
    now = angles[i]; frame = now.key;
  }
  $('rebuild').click();
});

// ---- the replay behind it all ----
let story, share = 0;
const risen = setInterval(() => { share += (0.94 - share) * .08; $('loading').style.setProperty('--share', share); }, 100);
replay.start().then((play) => {
  story = play;
  $('loading').style.setProperty('--share', 1);
  setTimeout(() => { replay.open(); for (const s of document.querySelectorAll('.screen')) screens.observe(s); }, matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 350);
}).catch((e) => {
  console.error(e);
  $('loading').className = 'failed';
  $('loading').firstElementChild.textContent = /webgl/i.test(e.message) ? 'This browser has 3D graphics switched off.' : /play/.test(e.message) ? e.message : 'The replay did not load. Try again.';
}).finally(() => clearInterval(risen));
const screens = new IntersectionObserver((seen) => { for (const s of seen) if (s.isIntersecting) replay.chapter([...document.querySelectorAll('.screen')].indexOf(s.target)); }, { threshold: .55 });

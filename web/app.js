// The page: play the real dive, and let the visitor have the engine rebuild the sample play from its three clips.
const FPS = 30, LONG_SIDE = 640, DOWNLOAD = 88e6;      // FPS and size match replay4d/browser.py
const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

class Plain extends Error {}                         // its message is a sentence for the visitor
class Stopped extends Error {}                       // the visitor pressed cancel

// ---- the engine: Python in one worker, the networks in another ----
let starting = null, workers = [], nextId = 1, onLoad = () => {};
const waiting = new Map();

function engine() {
  starting ??= new Promise((ready, failed) => {
    let up = 0, loaded = 0;
    const python = new Worker('engine.js', { type: 'module' }), nets = new Worker('net.js', { type: 'module' });
    workers = [python, nets];
    const broke = (why) => { const e = new Error(why || 'The engine could not start.'); failed(e); if (workers[0] === python) stopEngine(e); };      // also ends whatever was waiting on it
    const hear = ({ data }) => {
      if (data.bytes) { loaded += data.bytes; onLoad(loaded); }
      else if (data.net) nets.postMessage(data.net, [data.net.port]);
      else if (data.ready) { if (++up === 2) ready(python); }
      else if (data.id == null) broke(data.failed);
      else {
        const w = waiting.get(data.id);
        if (data.say) w?.say?.(data.say);
        else if (data.report) w?.report?.(data.report);
        else if (w) {
          waiting.delete(data.id);
          if (data.refused || data.failed) w.no(new Error(data.refused || data.failed)); else w.ok(data.value);
        }
      }
    };
    for (const w of workers) { w.onmessage = hear; w.onerror = (e) => broke(e.message); }
  });
  return starting;
}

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

// ---- what is on screen ----
let step = 'clip', picture = null, shown = 0;        // clip: the page shows the replay. picture: the frame being worked on
const PAIRS = '17 18 18 19 18 5 18 6 5 7 7 9 6 8 8 10 19 11 19 12 11 13 13 15 12 14 14 16 15 20 16 21 15 24 16 25'.split(' ').map(Number);

function go(name) {
  step = name;
  document.body.classList.toggle('busy', name !== 'clip');
  $('tool').hidden = name === 'clip';
  for (const d of document.querySelectorAll('[data-step]')) d.hidden = d.dataset.step !== name;
  $('film').hidden = name !== 'work' || !picture;
  $('tool').classList.toggle('bare', $('film').hidden);
  paint();
}

function doing(what, detail = '', share = null) {
  if (step !== 'work' || $('film').hidden === !!picture) go('work');
  if ($('doing').textContent !== what) $('doing').textContent = what;
  $('detail').textContent = detail;
  const bar = $('bar');
  bar.hidden = share === null;
  if (share !== null) { bar.firstElementChild.style.width = `${100 * share}%`; bar.setAttribute('aria-valuenow', Math.round(100 * share)); }
}

/** One frame, filling the space it has, with the joints found so far. */
async function paint() {
  const c = $('frame'), turn = ++shown, now = picture;
  if (!now || $('film').hidden) return;
  const img = await createImageBitmap(now.blob);
  if (turn !== shown) return img.close();              // a newer frame is on its way
  const { clientWidth: W, clientHeight: H } = $('film'), [w, h] = now.size, k = Math.min(W / w, H / h), dpr = devicePixelRatio, g = c.getContext('2d');
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
  g.setTransform(k * dpr, 0, 0, k * dpr, (W - w * k) / 2 * dpr, (H - h * k) / 2 * dpr);
  g.drawImage(img, 0, 0, w, h);
  img.close();
  g.lineWidth = 2.5 / k; g.lineCap = 'round';
  for (let i = 0; now.bones && i < PAIRS.length; i += 2) {
    const { kp, score } = now.bones, [a, b] = [PAIRS[i], PAIRS[i + 1]];
    g.strokeStyle = Math.min(score[a], score[b]) > .3 ? '#f4f0ea' : '#5c5751';
    g.beginPath(); g.moveTo(kp[2 * a], kp[2 * a + 1]); g.lineTo(kp[2 * b], kp[2 * b + 1]); g.stroke();
  }
}
new ResizeObserver(() => paint()).observe($('film'));

// ---- reading a clip ----
async function seek(video, t) {
  await new Promise((ok, no) => {
    const late = setTimeout(() => no(new Error('The browser stopped reading the clip.')), 20000);
    video.onseeked = () => { clearTimeout(late); ok(); };
    video.currentTime = t;
  });
}

async function fetched(path) {
  const r = await fetch(path).catch(() => null);
  if (!r?.ok) throw new Plain('The sample did not load. Check your connection.');
  return r;
}

async function open(path) {
  const video = document.createElement('video'), blob = await (await fetched(path)).blob();
  Object.assign(video, { muted: true, playsInline: true, preload: 'auto' });
  await new Promise((ok, no) => {
    const bad = () => no(new Plain('This browser can\'t play the sample. A current Chrome, Edge, Firefox or Safari can.'));
    video.onloadeddata = ok; video.onerror = bad; setTimeout(bad, 20000);
    video.src = URL.createObjectURL(blob);
  });
  return video;
}

/** The clip's frames as JPEGs, showing each one as it comes. */
async function read(video, alive) {
  const k = Math.min(1, LONG_SIDE / Math.max(video.videoWidth, video.videoHeight));
  const size = [video.videoWidth, video.videoHeight].map((v) => Math.round(v * k / 2) * 2);
  const encoder = new Worker('jpeg.js'), n = Math.max(1, Math.floor(video.duration * FPS)), blobs = [];
  try {
    for (let i = 0; i < n; i++) {
      const t = Math.min((i + .5) / FPS, video.duration - .001);
      await seek(video, t);
      alive();
      if (Math.abs(video.currentTime - t) > .1) throw new Error('The browser jumped to the wrong frame.');
      const img = await createImageBitmap(video);
      blobs.push(await new Promise((ok, no) => { encoder.onmessage = (e) => ok(e.data); encoder.onerror = no; encoder.postMessage({ img, size }, [img]); }));
      alive();
      if (i % 3 === 0) { picture = { blob: blobs[i], size }; doing('Reading the clips', '', (i + 1) / n); paint(); }
    }
  } finally { encoder.terminate(); URL.revokeObjectURL(video.src); }
  return { blobs, size };
}

// ---- rebuilding the sample ----
let run = 0;                                         // which press of the button this is: cancelling leaves the old one behind

async function sample() {
  const mine = ++run, alive = () => { if (mine !== run) throw new Stopped(); };
  const loading = (what) => {
    doing(what);
    onLoad = (n) => { if (step === 'work') doing(what, 'Fetching the program, the first time only.', clamp(n / DOWNLOAD, 0, 1)); };
  };
  const call = async (...a) => { alive(); const v = await ask(...a); alive(); return v; };
  try {
    picture = null;
    loading('Starting');
    if (!self.crossOriginIsolated || !self.OffscreenCanvas) throw new Plain('This browser can\'t run the sample. A current Chrome, Edge, Firefox or Safari can.');
    engine().catch(() => {});                          // fetch it while the clips are being read
    const angles = await (await fetched('sample/sample.json')).json();
    onLoad = () => {};
    for (const [i, a] of angles.entries()) {
      const video = await open(`sample/${a.file}`);
      alive();
      Object.assign(a, await read(video, alive), { name: `a${i}` });
    }
    loading('Finding the field');
    const watch = (a) => (r) => { picture = { blob: a.blobs[r.frame], size: a.size, bones: r }; doing($('doing').textContent, $('detail').textContent, r.share); paint(); };
    for (const [i, a] of angles.entries()) {
      await call('drop_shot', [a.name]);
      await call('add_shot', [a.name, a.rate], { films: await Promise.all(a.blobs.map(async (b) => new Uint8Array(await b.arrayBuffer()))) });
      picture = { blob: a.blobs[a.key], size: a.size };
      doing('Finding the field', `Angle ${i + 1} of ${angles.length}.`);
      paint();
      await call('fit_field', [a.name, a.fieldFrame, a.marks]);
      doing('Following the camera', `Angle ${i + 1} of ${angles.length}.`);
      await call('follow_field', [a.name]);
      await call('ball_path', [a.name, a.ball]);
      doing('Finding the runner', `Angle ${i + 1} of ${angles.length}.`);
      await call('find_carrier', [a.name], { report: watch(a) });
    }
    doing('Rebuilding');
    const say = (text) => {
      const n = /^disturbed (\d+)/.exec(text);
      if (n) doing('Testing the call', `Rebuild ${n[1]} of 60.`, n[1] / 60);
      else if (/^[A-Z]/.test(text) && !text.includes(':')) doing(text);
    };
    const play = await call('rebuild', [angles.map((a) => a.name)], { say, report: watch(angles[0]) });
    go('clip');
    replay.present(play, true);
  } catch (e) {
    if (mine !== run) return;                          // cancelled: the page has moved on
    console.error(e);
    stopEngine();
    $('why').textContent = e instanceof Plain ? e.message : /memory|allocation/i.test(e?.message) ? 'The browser ran out of memory. Close some tabs.' : 'Something broke on our side.';
    go('stopped');
  }
}

function close() {
  run++;
  stopEngine();
  picture = null;
  go('clip');
}
$('sample').onclick = $('retry').onclick = sample;
$('cancel').onclick = $('close').onclick = close;
$('again').onclick = () => replay.present(story);

// ---- the replay behind it all ----
let replay, story, share = 0;
const risen = setInterval(() => { share += (0.94 - share) * .08; $('loading').style.setProperty('--share', share); }, 100);
import('./replay.js').then((m) => (replay = m).start()).then((play) => {
  story = play;
  $('loading').style.setProperty('--share', 1);
  setTimeout(() => { replay.open(); for (const s of document.querySelectorAll('.screen')) screens.observe(s); }, matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 350);
}).catch((e) => {
  console.error(e);
  $('loading').className = 'failed';
  $('loading').firstElementChild.textContent = /webgl/i.test(e.message) ? 'This browser has 3D graphics switched off.' : /^There is no such play/.test(e.message) ? 'There is no such play.' : 'The replay did not load.';
  $('reload').hidden = false;
}).finally(() => clearInterval(risen));
const screens = new IntersectionObserver((seen) => { for (const s of seen) if (s.isIntersecting) replay.chapter([...document.querySelectorAll('.screen')].indexOf(s.target)); }, { threshold: .55 });

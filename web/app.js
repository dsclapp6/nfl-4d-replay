// The page: the real clip and the 3D replay on top of each other, wiped with a handle. Dragging the replay lets go of the camera.
import { makePlayer } from './player.js';
import { makeReplay } from './replay.js';
import { trace } from './trace.js';

const $ = (id) => document.getElementById(id), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const stage = $('stage'), video = $('video'), real = $('real'), g = real.getContext('2d'), canvas = $('replay'), handle = $('handle');
const NAME = new URLSearchParams(location.search).get('play')?.replace(/[^a-z0-9-]/g, '') || 'pylon-dive';
const WIDEST = 11;                                               // m: a shot that shows more than this is enlarged around the runner
const CROSS = [[0, 1], [0.3, 1], [2.3, 0], [2.7, 0]];
const GLIDE = 1700;                                              // ms the 3D play takes from the pylon to the moment that decides
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let play, replay, clip, camera = 0, wipe = 1;
let tour = still ? null : 'film';                                // the opening: the film runs to the marked moment, and waits for the visitor's call. The handle then crosses that still picture
let said = null;                                                 // the visitor's own call
let glide = null;                                                // the 3D play running on its own from one moment to another
let frame = 0, since = 0, drawn = '', views = [];

const cm = (m) => Math.round(Math.abs(m) * 100);
/** A range in words. lo, hi: m before the line; below 0 it is past it. */
const words = ([lo, hi], before, after) => lo >= 0 ? `${cm(lo)} to ${cm(hi)} cm ${before} of` : hi <= 0 ? `${cm(hi)} to ${cm(lo)} cm ${after}` : `${cm(hi)} cm ${before} to ${cm(lo)} cm ${after}`;
const sampleAt = (live) => (live - play.t[0]) / (play.t[1] - play.t[0]);

// ---- time. The film's own frame while the two are lined up, and a gliding clock once the camera is loose.
const player = makePlayer({ video, controls: $('controls'), draw });
const bar = $('controls').querySelector('input');
const film = (_, meta) => { if (clip) frame = clamp(Math.round(meta.mediaTime * clip.fps), 0, clip.live.length - 1); since = performance.now(); video.requestVideoFrameCallback(film); };
video.addEventListener('pause', () => { if (clip && !video.seeking) player.seek((frame + 0.5) / clip.fps); });       // stop on the picture that was shown last
video.addEventListener('seeked', () => { drawn = ''; });
function live() {
  if (glide?.over && !video.seeking) glide = null;
  if (!video.requestVideoFrameCallback || video.paused && !video.seeking) frame = clamp(Math.floor(video.currentTime * clip.fps + 0.01), 0, clip.live.length - 1);
  if (glide) {
    const u = glide.over ? 1 : clamp((performance.now() - glide.from) / GLIDE, 0, 1);
    if (u === 1) land();
    return glide.a + (glide.b - glide.a) * u;
  }
  const next = Math.min(frame + 1, clip.live.length - 1), on = replay.loose && !video.paused ? clamp((performance.now() - since) / 1000 * video.playbackRate * clip.fps, 0, 1) : 0;
  return clip.live[frame] + on * (clip.live[next] - clip.live[frame]);
}

/** Ends a glide where it was going, with the film on the same picture. */
function land() { if (glide && !glide.over) { glide.over = true; seek(glide.b); } }
video.addEventListener('play', () => { glide = null; if (replay?.pinned) { look(); replay.chase(); } });      // a chosen view stands still, so the runner would leave the picture

// ---- the picture
/** The piece of the film that fills the stage. It follows the runner where it cannot show everything. */
function piece() {
  const [w, h] = clip.size, a = stage.clientWidth / stage.clientHeight, [x, y, scale] = views[frame];
  const pw = Math.min(w, h * a, WIDEST * scale), ph = pw / a;
  return [clamp(x - pw / 2, 0, w - pw), ph < h * 0.8 ? clamp(y - ph / 2, 0, h - ph) : (h - ph) * 0.3, pw, ph];
}

function draw() {
  if (!replay || !clip) return;
  const at = sampleAt(live()), [x, y, w, h] = piece();
  if (tour === 'film' && clip.live[frame] >= play.zero) stop();
  if (tour > 0) {                                                // a start time: seconds and where the handle is then, eased in between
    const s = (performance.now() - tour) / 1000, i = CROSS.findLastIndex(([t]) => t <= s), [[t0, a], [t1, b]] = [CROSS[i], CROSS[i + 1] ?? CROSS[i]], u = t1 > t0 ? (s - t0) / (t1 - t0) : 1;
    wipe = a + (b - a) * u * u * (3 - 2 * u);
    if (i === CROSS.length - 1) judge('nfl');
  } else if (tour === 'settle') { wipe += (0.5 - wipe) * 0.08; if (Math.abs(wipe - 0.5) < 0.004) { wipe = 0.5; tour = null; } }
  const key = `${at.toFixed(3)}|${frame}|${camera}|${stage.clientWidth}x${stage.clientHeight}`;
  if (key !== drawn) {
    if (drawn.split('|')[0] !== at.toFixed(3)) replay.show(at);
    replay.through(clip.P[frame].map((r, i) => i === 2 ? r : r.map((v, j) => v - (i ? y : x) * clip.P[frame][2][j])), w, h);
  }
  const turned = replay.draw(), split = wipe * (1 - replay.loose);
  if ((turned || key !== drawn) && replay.loose < 1) {
    g.drawImage(video, x, y, w, h, 0, 0, real.width, real.height);
    if ($('lines').checked && !replay.loose) trace(g, real.width, real.height, replay, play, at, clip.sees?.map((s) => s[frame]), real.width / Math.max(700, stage.clientWidth) * (stage.clientWidth < 700 ? 1.3 : 1));
  }
  drawn = key;
  if (replay.loose === 1 && wipe === 0) wipe = 0.5;               // the way back to the clip shows both
  const cut = `inset(0 0 0 ${(100 * split).toFixed(2)}%)`;
  if (canvas.style.clipPath !== cut) { canvas.style.clipPath = cut; handle.style.left = `${100 * split}%`; handle.setAttribute('aria-valuenow', Math.round(100 * wipe)); }
  $('read').classList.toggle('running', !video.paused);
  read(Math.round(glide ? sampleAt(glide.b) : at));
}

/** The front of the ball: the range that holds it 9 times out of 10, or the one place it was moved to. */
function read(k) {
  if (k === read.last) return;
  read.last = k;
  const away = play.ballAway?.[k], t = play.t[0] + k * (play.t[1] - play.t[0]);
  $('slip').value = replay.slip = 0; drawn = '';
  $('slip').disabled = !away;
  $('goal').textContent = away ? `${words(away, 'short', 'past')} the goal line` : 'Not measured yet';
  $('unseen').hidden = !play.ballHidden?.some(([a, b]) => t > a && t < b);
}
/** Moves the ball through that range: -1 is its short end, 1 its far end. */
function move(v) {
  const away = play.ballAway[read.last], edge = (slip) => { replay.slip = slip; return replay.edge(); }, here = edge(0), far = here + ((v > 0 ? away[0] : away[1]) - here) * Math.abs(v);
  replay.slip = (far - here) / (edge(1) - here); drawn = '';
  $('goal').textContent = `${cm(far)} cm ${far < 0 ? 'past' : 'short of'} the goal line`;
}

// ---- wiping, and letting go of the camera
/** Stands still on the marked moment. */
function stop() { video.pause(); tour = null; seek(play.zero); }
/** Wipes the still picture over to the 3D replay, then the answer comes. */
function reveal(call) {
  said = call; $('ask').hidden = true; video.pause(); seek(play.zero);
  if (still) judge('nfl'); else { replay.back(); tour = performance.now(); }
}
const SAYS = {
  nfl: (n) => [n > 0.9 ? 'Touchdown' : 'Too close to call', `Hitting the pylon doesn't put an NFL runner out, and he was still in the air. The ball crossed over or inside the pylon before his hand came down in ${Math.round(100 * n)} of 100 rebuilds.`],
  college: (n, low) => [low > 0.9 ? 'Touchdown' : 'Too close to call', `A college runner is out as soon as he touches the pylon. His arm got there between two pictures: the ball had broken the goal line in ${Math.round(100 * low)} of 100 rebuilds in the first one, and ${Math.round(100 * n)} in the next.`],
};
/** Runs on to the moment that decides under these rules, seen along the goal line. */
function judge(which) {
  tour = null;
  const { t, odds, low } = play.rules[which], [call, why] = SAYS[which](odds, low);
  video.pause();
  if (still) { wipe = 0.5; seek(t); } else glide = { a: live(), b: t, from: performance.now() };
  look('goal');
  $('verdict').textContent = call; $('why').textContent = why;
  $('yours').textContent = `You said ${said}.`;
  $('ask').hidden = true;
  document.querySelectorAll('[data-rule]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.rule === which));
  if ($('answer').hidden) { $('answer').hidden = false; $('verdict').focus({ preventScroll: true }); }
}
function look(name) {
  if (name) replay?.view(name);
  document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.view === name));
}
const settle = () => { if (glide) { land(); draw(); } if (tour > 0) judge('nfl'); else if (tour) tour = 'settle'; };      // whoever takes over ends the opening, and still gets the answer
$('demo').addEventListener('pointerdown', settle, true);
addEventListener('keydown', settle, true);
const dragTo = (e) => { const r = stage.getBoundingClientRect(); tour = null; wipe = clamp((e.clientX - r.left) / r.width, 0, 1); };
for (const part of [handle, real]) {
  part.addEventListener('pointerdown', (e) => {
    if (e.button || replay?.loose) return;
    part.setPointerCapture(e.pointerId); part.onpointermove = dragTo; dragTo(e);
  });
  for (const over of ['pointerup', 'pointercancel']) part.addEventListener(over, () => { part.onpointermove = null; });
}
handle.addEventListener('keydown', (e) => {
  const to = { ArrowLeft: wipe - 0.05, ArrowRight: wipe + 0.05, Home: 0, End: 1 }[e.key];
  if (to !== undefined) { e.preventDefault(); e.stopPropagation(); tour = null; wipe = clamp(to, 0, 1); }
});
canvas.addEventListener('pointerdown', () => look());
canvas.addEventListener('keydown', (e) => {
  const turn = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 6], ArrowDown: [0, -6], '+': [0, 0, 1.15], '=': [0, 0, 1.15], '-': [0, 0, 1 / 1.15] }[e.key];
  if (turn && replay && !e.metaKey && !e.ctrlKey) { e.preventDefault(); e.stopPropagation(); look(); replay.turn(...turn); }
});
$('slip').oninput = (e) => { video.pause(); move(+e.target.value); };
$('slip').addEventListener('keydown', (e) => { if (e.key.startsWith('Arrow')) e.stopPropagation(); });
document.querySelectorAll('[data-said]').forEach((b) => { b.onclick = () => reveal(b.dataset.said); });
document.querySelectorAll('[data-rule]').forEach((b) => { b.onclick = () => judge(b.dataset.rule); });
document.querySelectorAll('[data-view]').forEach((b) => { b.onclick = () => look(b.dataset.view); });
$('look').onclick = () => { if (replay) replay.wantsLoose ? replay.back() : replay.leave(); };
$('solid').oninput = (e) => { replay.solid = 1 - e.target.value; };
$('solid').addEventListener('keydown', (e) => { if (e.key.startsWith('Arrow')) e.stopPropagation(); });      // the player's arrow keys step the film
$('lines').onchange = () => { drawn = ''; };

function resize() {
  const ratio = Math.min(devicePixelRatio, 2);
  real.width = Math.round(stage.clientWidth * ratio); real.height = Math.round(stage.clientHeight * ratio);
  replay?.resize(stage.clientWidth, stage.clientHeight);
  drawn = '';
}
new ResizeObserver(resize).observe(stage);

// ---- clips
async function open(which, from = null) {
  const said = $('wait');
  said.hidden = false; said.textContent = 'Loading';
  document.querySelectorAll('[data-camera]').forEach((b) => b.setAttribute('aria-pressed', Number(b.dataset.camera) === which));
  const next = play.clips[which], run = from === null || !video.paused;
  try {
    if (!await player.load(`clips/${NAME}-${next.name}.mp4`, { fps: next.fps, play: false })) return;
  } catch { said.textContent = 'This clip did not load. Pick it again to retry.'; return; }
  clip = next; camera = which; frame = 0;
  // Where the runner is in each picture and how many pixels a meter takes there, averaged over most of a second.
  const hip = clip.P.map((P, i) => {
    const p = play.people[0], k = 78 * clamp(Math.round(sampleAt(clip.live[i])), p.from, p.to) + 57, v = [0, 1, 2].map((n) => p.joints[k + n] / 1000), [a, b, c] = P.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3]);
    return [a / c, b / c, Math.hypot(...P[0].slice(0, 3)) / c];
  });
  views = hip.map((_, i) => { const near = hip.slice(Math.max(0, i - 12), i + 13); return [0, 1, 2].map((n) => near.reduce((sum, p) => sum + p[n], 0) / near.length); });
  const first = clip.live[0], last = clip.live.at(-1), place = (el, a, b = a) => { el.style.left = `${100 * clamp((a - first) / (last - first), 0, 1)}%`; if (b !== a) el.style.width = `${100 * (clamp(b, first, last) - clamp(a, first, last)) / (last - first)}%`; };
  if (play.events.length) place($('moment'), play.zero);
  if (play.ballHidden?.length) place($('gap'), ...play.ballHidden[0]);
  if (from !== null) seek(from);
  drawn = ''; said.hidden = true;
  if (run && !still) video.play().catch(() => { if (tour === 'film') stop(); });
}
/** Goes to the picture nearest a live moment. */
function seek(t) { const i = clip.live.reduce((best, v, k) => Math.abs(v - t) < Math.abs(clip.live[best] - t) ? k : best, 0); player.seek((i + 0.5) / clip.fps); }

async function start() {
  try {
    const got = await fetch(`plays/${NAME}.json`);
    if (!got.ok) throw Error(got.status);
    [play, replay] = await Promise.all([got.json(), makeReplay(canvas, { small: innerWidth < 700 })]);
  } catch (e) { console.warn(e); $('wait').textContent = 'The 3D replay did not start. It needs a browser with WebGL.'; return; }
  replay.load(play);
  replay.onmove = (loose) => {
    stage.classList.toggle('loose', loose);
    $('look').textContent = loose ? 'Back to the clip' : 'Move the camera';
    drawn = '';
  };
  resize();
  // The sharpest camera comes first.
  play.clips.map((c, i) => i).reverse().forEach((i) => {
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: play.clips.length === 2 ? ['Wide shot', 'Close shot'][i] : `Camera ${i + 1}` });
    b.dataset.camera = i; b.onclick = () => open(i, clip ? live() : null);
    $('cameras').append(b);
  });
  if (play.events.length) { $('moment').hidden = false; $('moment').textContent = play.events[0].label; $('moment').onclick = stop; }
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(film);
  player.speed?.(0.5);
  await open(play.clips.length - 1);
  if (still) stop();
  $('ask').hidden = false;
}
bar.before($('track')); $('track').prepend(bar);                 // the marks lie along the player's own bar
$('controls').append($('clear'));
start();

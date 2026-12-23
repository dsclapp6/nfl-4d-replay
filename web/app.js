// The demo: a film on the left, the 3D replay on the right, both showing the same instant.
// ?play=<name> opens a play of your own, rebuilt with python -m replay4d.build.
import { makePlayer } from './player.js';
import { makeReplay } from './replay.js';

const own = new URLSearchParams(location.search).get('play'), FIRST = 3;                              // the slow-motion camera a play opens with, or its last one
const PLAYS = own && /^[a-z0-9-]+$/.test(own) ? [[own, own]] : [['real-dive', 'Real broadcast play'], ['staged-close', 'Reach close to the pylon'], ['staged-inbounds', 'Reach well inside the pylon'], ['staged-stepped-out', 'Foot down near the sideline']];
const CALLS = { touchdown: 'Touchdown', 'no touchdown': 'No touchdown', undetermined: 'Undetermined' };
const WHY = {
  touchdown: 'Here the ball gets there with every step before it inside the sideline.',
  'no touchdown': 'Here a shoe comes down on the sideline while the ball is still short, and that ends the play.',
};
// What the left picture is, in a tag on it and a sentence beside it.
const SOURCE = {
  real: ['Line drawing of a real broadcast', 'Only what the program measured. <a href="https://www.atlantafalcons.com/video/can-t-miss-play-julio-s-diving-touchdown-19842623">Watch the broadcast clip</a>'],
  staged: ['Computer-drawn footage', 'Staged, so the true distances are known and the answer can be checked.'],
};
const $ = (id) => document.getElementById(id), press = (group, on) => group.querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-pressed', on(b, i)));
const plays = new Map(), stage = $('replay').parentElement;
let play, id, camera = FIRST, replay, player, held = null, asked = 0, coming = null;   // coming: the pick that is still loading

/* ---- one clock for both sides: film frames to live frames, along a line that may bend ---- */
function along(v, x, y) {
  let i = 0;
  while (i < x.length - 2 && v > x[i + 1]) i++;
  return y[i] + (v - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
}
const liveOf = (frame) => along(frame, ...play.clips[camera].clock);
const frameOf = (live) => along(live, ...[...play.clips[camera].clock].reverse());
const secondsOf = (live) => (Math.round(frameOf(live)) + 0.5) / fps();
const fps = () => play.clips[camera].fps;
/** Did this camera film the deciding moment? A replay can start after it. */
function filmed(i) {
  const c = play.clips[i], at = (play.deciding.t - play.t[0]) / (play.t[1] - play.t[0]);
  return at >= c.first && at <= c.first + c.eye.length - 1;
}
// A paused film shows a whole frame; a running one glides between two.
const now = () => liveOf($('video').paused ? Math.floor(player.time * fps() + 0.01) : player.time * fps());

/* ---- distances in words ---- */
const size = (m) => (Math.abs(m) < 0.995 ? `${Math.round(100 * Math.abs(m))} cm` : `${Math.abs(m).toFixed(2)} m`);
const about = ([a, b]) => {                             // the middle of all the rebuilds, and how far they reach either way
  const m = Math.abs(a + b) / 2, off = (b - a) / 2;
  return m < 0.995 ? `${Math.round(100 * m)} ± ${Math.ceil(100 * off)} cm` : `${m.toFixed(2)} ± ${off.toFixed(2)} m`;
};
function facts() {
  const d = play.deciding, t = play.truth, real = id === 'real-dive';              // the truth is known only for the staged plays
  const rows = [['The call', CALLS[play.verdict], t ? `True answer: ${CALLS[t.verdict].toLowerCase()}` : real && 'The officials ruled it a touchdown']];
  let why = WHY[play.verdict] ?? 'Here the repeated rebuilds do not agree.';
  $('moment').disabled = !d;
  if (d) {
    const over = (m) => (m > 0 ? 'inside' : 'over'), agree = { touchdown: d.yes, 'no touchdown': d.no }[play.verdict] ?? Math.max(d.yes, d.no);
    if (d.foot) rows.push(['Nearest shoe to the sideline', `${about(d.foot)} ${over(d.foot[0] + d.foot[1])}`, t ? `True distance: ${size(t.foot)} ${over(t.foot)}` : real && 'Nobody measured the true distance']);
    rows.push(d.short ? ['Ball to goal line, as the shoe lands', about(d.short), t && `True distance: ${size(t.short)}`]
      : ['Ball to pylon, at the goal line', about(d.wide), t && `True distance: ${size(t.wide)}`]);
    rows.push([d.shoe ? 'Rebuilds with that shoe inside' : 'Repeated rebuilds that agree', `${d.shoe ? d.inside : agree} of ${d.runs}`, `A call needs ${d.need}. ± spans them all`]);
    if (d.shoe) why = `Here ${d.inside} of ${d.runs} rebuilds put the nearest shoe inside the sideline, and a call needs ${d.need}.${d.doubt ? ` In ${d.doubt}, a foot near the line was also out of sight long enough to have touched down.` : ''}`;
    $('ruler').textContent = `${CALLS[play.verdict]}, ${d.shoe ? `shoe ${about(d.foot)} ${over(d.foot[0] + d.foot[1])}` : d.short ? `${about(d.short)} to the goal line` : `${about(d.wide)} to the pylon`}`;
  }
  $('why').innerHTML = `<b>The rule:</b> it is a touchdown if the ball reaches the goal line, between the pylons, before the runner touches out of bounds. ${why}`;
  const source = SOURCE[real ? 'real' : id.startsWith('staged-') ? 'staged' : ''];
  $('tag').hidden = !source;
  [$('tag').textContent, $('source').innerHTML] = source ?? ['', ''];
  $('facts').innerHTML = rows.map(([a, b, c]) => `<div><dt>${a}</dt><dd>${b}<span>${c ?? ''}</span></dd></div>`).join('');
}

/* ---- both pictures ---- */
function hold(on) {
  held = on ? play.deciding.t : null;
  if (replay) replay.measuring = on;
}
function draw() {
  if (!play) return;
  const live = held ?? now(), called = !!play.deciding && live >= play.deciding.t - 0.01;
  $('ruler').hidden = !called;                          // the call shows from the moment that decides it
  $('hint').hidden = called;
  if (!replay) return;
  const sample = (live - play.t[0]) / (play.t[1] - play.t[0]);
  if (sample !== draw.shown) replay.show(draw.shown = sample);
  replay.draw();
}
function look(name) {
  replay.look(name);
  press($('views'), (b) => b.dataset.view === name);
}
function resize() { if (replay) replay.resize(stage.clientWidth, stage.clientHeight); }

function say(words) { $('wait').textContent = words; $('wait').hidden = !words; }

/** Shows one film of one play, at the live moment given or from its start. */
async function open(which, cam, { live = null, run = true } = {}) {
  const mine = ++asked;
  coming = { which, live, run };
  try {
    if (!plays.has(which)) {
      const got = await fetch(`plays/${which}.json`);
      if (!got.ok) throw Error(`plays/${which}.json: ${got.status}`);
      plays.set(which, await got.json());
    }
    if (mine !== asked) return;
    const next = plays.get(which);
    press($('clips'), (_, i) => PLAYS[i][0] === which);
    cam = Math.min(cam, next.clips.length - 1);
    if (id !== which) $('cameras').innerHTML = next.clips.map((_, i) => `<button type="button" data-camera="${i}">Camera ${i + 1}, ${i ? 'slow' : 'live'}</button>`).join('');
    press($('cameras'), (_, i) => i === cam);
    player.video.pause();
    if (!await player.load(`clips/${which}-${next.clips[cam].name}.mp4`, { fps: next.clips[cam].fps, play: false }) || mine !== asked) return;
    camera = cam;
    if (id !== which) { play = next; id = which; replay?.load(play); facts(); hold(false); }
    if (replay) replay.footage = cam;
    $('mark').hidden = !play.deciding || !filmed(cam);
    if (play.deciding) $('mark').style.left = `calc(.5rem + (100% - 1rem) * ${secondsOf(play.deciding.t) / $('video').duration})`;
    draw.shown = null;
    if (live !== null) player.seek(Math.max(0, secondsOf(live)));
    if (run && !matchMedia('(prefers-reduced-motion: reduce)').matches) player.toggle();
    say('');
    coming = null;
  } catch (e) {
    console.warn(e);
    if (mine === asked) say('This clip did not load. Check your connection and pick it again.');
  }
}

player = makePlayer({ video: $('video'), controls: $('controls'), draw });
$('controls').insertAdjacentHTML('beforeend', '<button class="btn" type="button" id="moment">Jump to the deciding moment</button>');
const line = document.createElement('div');
line.className = 'line';
const bar = $('controls').querySelector('input');
bar.replaceWith(line);
line.append(bar, Object.assign(document.createElement('span'), { id: 'mark', className: 'mark', textContent: 'Deciding moment' }));
$('clips').innerHTML = PLAYS.map(([name, title]) => `<li><button type="button">${own ? '' : `<img src="pictures/${name}.webp" alt="" width="320" height="180">`}${title}</button></li>`).join('');
$('clips').querySelectorAll('button').forEach((b, i) => { b.onclick = () => open(PLAYS[i][0], camera); });
$('cameras').onclick = (e) => {
  const i = e.target.dataset.camera;
  if (!i || !play) return;
  const { which, live, run } = coming ?? { which: id, live: held ?? now(), run: !$('video').paused };
  open(which, +i, { live, run });
};
$('views').querySelectorAll('button').forEach((b) => { b.onclick = () => replay && look(b.dataset.view); });
$('moment').onclick = async () => {
  if (!play) return;
  if (!filmed(camera)) {
    const other = play.clips.findLastIndex((_, i) => filmed(i)), mine = asked + 1;
    if (other >= 0) await open(id, other, { live: play.deciding.t, run: false });
    if (other >= 0 && (mine !== asked || coming)) return;                     // something else was picked meanwhile, or it did not load
  }
  player.video.pause();
  player.seek(secondsOf(play.deciding.t));
  hold(true);
  if (replay) { replay.look('moment'); press($('views'), () => false); }
  if (stage.getBoundingClientRect().top < 0) stage.scrollIntoView({ block: 'center' });      // on a phone the button sits a screen below the picture
};
// Any other way of moving through the film lets go of the deciding moment.
$('video').addEventListener('play', () => held !== null && hold(false));
bar.addEventListener('input', () => hold(false));
addEventListener('keydown', (e) => { if (/^Arrow(Left|Right)$/.test(e.key) && held !== null) hold(false); });
$('replay').addEventListener('keydown', (e) => {
  const turn = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key];
  if (turn && replay) { e.preventDefault(); e.stopPropagation(); replay.turn(...turn); }
});

open(PLAYS[0][0], FIRST);
makeReplay($('replay'), { small: matchMedia('(max-width: 40rem)').matches }).then((made) => {
  replay = made;
  replay.onview = () => press($('views'), () => false);
  new ResizeObserver(resize).observe(stage);
  resize();
  if (play) { replay.load(play); replay.footage = camera; draw.shown = null; }
  replay.look('ball', 0);
  press($('views'), (b) => b.dataset.view === 'ball');
}, (e) => {
  console.warn(e);
  $('replay').hidden = true;
  stage.insertAdjacentHTML('beforeend', '<p class="wait">The 3D replay needs WebGL, which this browser has turned off. The footage and the results still work.</p>');
});

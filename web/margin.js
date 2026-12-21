// The few words beside the big call: how close it was. Read from the call's own sentences (replay4d/export.py
// writes them), so the page needs no new field from the engine.
// shortcut: parses export.py's wording; if those sentences change, change these patterns with them.
const num = (m, i) => Number(m[i]);
export function margin(call) {
  const r = (call.reasons ?? []).join(' ');
  const inside = r.match(/outer edge is (-?\d+) to -?\d+ cm inside/);
  const out = r.match(/: (\d+) to \d+ cm out of bounds/);
  const across = r.match(/: between (\d+) cm out and (\d+) cm in/);
  const after = r.match(/The ([a-z ]+?) is the first thing to land out of bounds, (-?\d+) to (-?\d+) ms after/);
  const around = r.match(/The ([a-z ]+?) is the first thing to land out of bounds, between (-?\d+) ms before and (-?\d+) ms after/);
  const t = around ? [-num(around, 2), num(around, 3)] : after && [num(after, 2), num(after, 3)];
  const who = (around ?? after)?.[1].replace(/^./, (c) => c.toUpperCase());
  if (call.title === 'Touchdown') return inside ? `Foot at least ${num(inside, 1)} cm inside` : '';
  if (out) return `Foot at least ${num(out, 1)} cm out`;
  if (call.title === 'No touchdown') return t && t[1] < 0 ? `${who} down ${-t[1]} ms before the ball` : '';
  if (across) return `Foot between ${num(across, 1)} cm out and ${num(across, 2)} cm in`;
  if (t && t[0] <= 0 && t[1] >= 0) return `${who} between ${-t[0]} ms before and ${t[1]} ms after the ball`;
  return /could not be judged/.test(r) ? 'A step was hidden' : '';
}

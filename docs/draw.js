// Isometric drawing: time runs up to the right, pitch up to the left, strength straight up.
const COS = Math.cos(Math.PI / 6), SIN = 0.5;
export const INK = "#0B0D0F", GREY = [132, 149, 159], BLUE = [38, 86, 116], RED = [232, 80, 44], GOLD = [246, 186, 48];
const GREY_LIT = [214, 226, 232], BLUE_LIT = [52, 168, 236], RED_LIT = [255, 104, 52], GOLD_LIT = [255, 214, 74], BOARD = [203, 213, 219], LINE = "#A5B6BF";

export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a, b, k) => a + (b - a) * k, tint = (a, b, k) => a.map((v, i) => mix(v, b[i], k));
export const rgb = (colour, light = 1, alpha = 1) => `rgba(${colour.map(v => Math.round(clamp(light > 1 ? mix(v, 255, light - 1) : v * light, 0, 255))).join()},${alpha})`;

let c;  // the context being drawn on; every picture is drawn whole before the next one starts
const view = { x: 0, y: 0 };
export function drawOn(context, x, y) { c = context; view.x = x; view.y = y; }
const iso = (x, y, z = 0) => [view.x + (x - y) * COS, view.y - (x + y) * SIN - z];
const trace = points => { c.beginPath(); points.forEach((p, i) => i ? c.lineTo(...p) : c.moveTo(...p)); };
function face(points, fill) { trace(points); c.closePath(); c.fillStyle = fill; c.fill(); }
function stroke(points, colour, width = 2) { trace(points); c.strokeStyle = colour; c.lineWidth = width; c.stroke(); }
function block(x, y, z, dx, dy, dz, colour, lit = 0) {
  face([iso(x, y, z), iso(x + dx, y, z), iso(x + dx, y, z + dz), iso(x, y, z + dz)], rgb(colour, 0.78 + lit * 0.2));
  face([iso(x, y, z), iso(x, y + dy, z), iso(x, y + dy, z + dz), iso(x, y, z + dz)], rgb(colour, 0.58 + lit * 0.2));
  face([iso(x, y, z + dz), iso(x + dx, y, z + dz), iso(x + dx, y + dy, z + dz), iso(x, y + dy, z + dz)], rgb(colour, 1.12 + lit * 0.5));
}
function ring(x, y, wide, deep) { const points = []; for (let a = 0; a < 6.3; a += 0.35) points.push(iso(x + Math.cos(a) * wide, y + Math.sin(a) * deep)); return points; }
function between(times, values, t) {
  const i = times.findIndex(v => v > t); if (i < 0) return values.at(-1); if (i === 0) return values[0];
  return mix(values[i - 1], values[i], (t - times[i - 1]) / (times[i] - times[i - 1]));
}

export const blend = (a, b, k) => k >= 1 ? b : k <= 0 ? a : a.map((note, i) => note.map((v, j) => mix(v, b[i][j], k)));

/** The piano roll, its playhead in the middle of a picture of w by h. Notes are blocks as tall as they are strong.
    look: how much of each layer shows, 0 to 1. */
export function roll(context, w, h, music, notes, now, look, { speed = 165, room = 540, rise = 0.8 } = {}) {
  drawOn(context, w * 0.46 + room / 2 * COS, h * 0.56 + room / 2 * SIN);
  const reach = Math.max(w / COS, h / SIN) / 2 + room, x0 = -reach, x1 = reach, where = t => (t - now) * speed;
  const pitches = notes.map(n => n[0]), low = Math.min(...pitches) - 2, step = Math.min(15, room / (Math.max(...pitches) + 2 - low)), wide = (Math.max(...pitches) + 2 - low) * step;
  block(x0, 0, -16, x1 - x0, wide, 16, BOARD);
  if (look.pedal > 0) {
    c.globalAlpha = look.pedal; block(x0, -72, -16, x1 - x0, 46, 8, BOARD);
    music.pedal.forEach(([t, v], i) => {
      const until = music.pedal[i + 1]?.[0] ?? music.end, a = Math.max(where(t), x0), b = Math.min(where(until), x1), down = now >= t && now < until;
      if (v > 63 && b - a > 1) block(a, -72, -8, b - a, 46, 16 * look.pedal, down ? GOLD_LIT : GOLD, down ? 1 : 0);
    });
    c.globalAlpha = 1;
  }
  music.linesFlat.forEach((flat, i) => { const x = where(mix(flat, music.lines[i], look.phrase)); if (x > x0 && x < x1) stroke([iso(x, 0), iso(x, wide)], LINE, 2.5); });
  if (look.phrase > 0) {
    const { t, v } = music.wave, least = Math.min(...v), top = [], foot = [];
    for (let x = x0; x <= x1; x += 12) { const time = x / speed + now; if (time < 0 || time > music.end) continue; top.push(iso(x, wide + 14, (18 + (between(t, v, time) - least) * 3.6 * rise) * look.phrase)); foot.push(iso(x, wide + 14)); }
    if (top.length > 1) { face([...top, ...foot.reverse()], rgb(BLUE, 1.45, 0.42 * look.phrase)); stroke(top, rgb(BLUE, 1, look.phrase), 5); }
  }
  stroke([iso(0, -18), iso(0, wide + 12)], INK, 5);
  const next = {}, off = notes.map(n => n[2]);  // a key struck again ends the note before
  for (const i of notes.map((_, i) => i).sort((a, b) => notes[b][1] - notes[a][1])) { off[i] = Math.min(off[i], next[notes[i][0]] ?? Infinity); next[notes[i][0]] = notes[i][1]; }
  // each pitch is a row of its own: what lies in a higher row, or later in the same one, can never hide the rest
  const order = notes.map((_, i) => i).filter(i => where(off[i]) > x0 && where(notes[i][1]) < x1).sort((a, b) => notes[b][0] - notes[a][0] || notes[b][1] - notes[a][1]);
  for (const i of order) {
    const [pitch, on, , strength] = notes[i], a = Math.max(where(on), x0), b = Math.min(where(off[i]), x1), struck = now >= on ? clamp(1 - (now - on) / 0.35) : 0;
    const sings = music.top[i] ? look.melody : 0, colour = tint(tint(GREY, BLUE, look.phrase), RED, sings), bright = tint(tint(GREY_LIT, BLUE_LIT, look.phrase), RED_LIT, sings);
    const lit = now >= on ? clamp((off[i] + 0.18 - now) / 0.18) * (0.72 + 0.28 * struck) : 0;
    block(a, (pitch - low) * step, 0, Math.max(b - a - 3, 4), step * 0.86, Math.max(8, (strength - 22) * 2.5) * rise + struck * 14, tint(colour, bright, lit), lit);
  }
}

const TUNE = [2, 3, 5, 4, 5, 3, 2], swell = (a, b, t) => 0.5 + 0.5 * Math.sin(a * 0.9 + t * 1.6 + b * 0.25);
function staff(from, to, base) { for (let k = 0; k < 5; k++) stroke([iso(from, base + k * 25), iso(to, base + k * 25)], INK, 2.5); }
/** One floor of the model, 200 wide, around the origin. */
function floor(i, t) {
  const size = 200, m = size / 2, cell = size / 7;
  block(-m, -m, -14, size, size, 14, i ? BOARD : [246, 249, 250]);
  if (i === 0) { staff(-m + 20, m - 20, -50); for (let k = 0; k < 4; k++) face(ring(-m + 36 + k * 41, -45 + TUNE[k] * 14, 14, 10), INK); }
  if (i === 1) for (let b = 2; b >= 0; b--) { const top = [], foot = [], y = -m + 40 + b * 66; for (let x = -m + 12; x <= m - 12; x += 8) { top.push(iso(x, y, 12 + 58 * swell(x / 46, b * 3, t))); foot.push(iso(x, y)); } face([...top, ...foot.reverse()], rgb(BLUE, 1.5, 0.6)); stroke(top, rgb(BLUE), 4); }
  if (i === 2 || i === 3) for (let a = 6; a >= 0; a--) for (let b = 6; b >= 0; b--) {
    const sings = TUNE[a] === b; if (!sings && (a * 3 + b * 5) % 4) continue;
    block(-m + a * cell + 4, -m + b * cell + 4, 0, cell - 8, cell - 8, i === 2 ? 12 + 34 * swell(a * 1.7, b * 5, t) : sings ? 62 : 9, i === 3 && sings ? RED : BLUE);
  }
  if (i === 4) pedals(t, -m + 16, -m + 20, 61, 48, size - 40);
}
function pedals(t, x, y, step, wide, long) { for (let a = 2; a >= 0; a--) { const down = (t * 0.7 + a * 0.37) % 1 < 0.76; block(x + a * step, y, 0, wide, long, down ? 12 : 34, down ? GOLD : [236, 214, 158]); } }

/** Pictures by name: (context, w, h, seconds). */
export const PICTURES = {
  floors(context, w, h, t) {
    const by = Math.min(w / 380, h / 990);
    for (let i = 0; i < 5; i++) { context.save(); context.translate(w / 2, h / 2 + (2 - i) * h / 5); context.scale(by, by); drawOn(context, 0, 6); floor(i, t); context.restore(); }
  },
  hill(context, w, h, t) {
    const step = Math.min(48, w / 11.6), tune = [1, 2, 3, 2, 4, 3, 5]; drawOn(context, w / 2, h - step * 0.4);
    for (let a = 6; a >= 0; a--) for (let b = 6; b >= 0; b--) { const sings = tune[a] === b; block(a * step, b * step, 0, step * 0.86, step * 0.86, ((sings ? 78 : 13) + 9 * Math.sin(t * 2.6 + a * 0.8 + b)) * step / 48, sings ? RED : BLUE); }
  },
  pedals(context, w, h, t) { context.save(); context.translate(w / 2, h / 2); context.scale(w / 430, w / 430); drawOn(context, 0, 0); pedals(t, -150, -140, 100, 80, 280); context.restore(); },
  staff(context, w, h, t) {
    context.save(); context.translate(w / 2, h / 2); context.scale(w / 330, w / 330); drawOn(context, 0, 0); staff(-420, 420, -50);
    const gone = t * 30 / 74; for (let n = -5; n < 6; n++) { const x = (n - gone % 1) * 74, y = -36 + [0, 25, 50, 37, 62, 25, 50, 12][(n + 5 + Math.floor(gone)) % 8]; face(ring(x, y, 17, 13), INK); stroke([iso(x + 16, y), iso(x + 16, y + 72)], INK, 3); }
    context.restore();
  },
  square(context, w, h, t) { context.save(); context.translate(w / 2, h / 2 + 10); context.scale(w / 380, w / 380); drawOn(context, 0, 0); for (let a = 3; a >= 0; a--) for (let b = 3; b >= 0; b--) { const sings = a + b === 3; block(a * 62 - 124, b * 62 - 124, 0, 54, 54, sings ? 84 + 22 * Math.sin(t * 2.4 + a) : 14, sings ? RED : BLUE); } context.restore(); },
  takes(context, w, h, t) {
    c = context;
    for (let n = 0; n < 5; n++) { const points = []; for (let x = 0; x <= w + 10; x += 10) points.push([x, h * 0.66 + n * 15 + Math.sin(x / 70 + n * 0.8 + t * 1.3) * 26 * Math.sin(x / 190 + n * 0.5 + t * 0.4)]); stroke(points, rgb(n === 2 ? RED : [150, 184, 204]), n === 2 ? 6 : 3); }
  },
  breath(context, w, h, t) {
    drawOn(context, w / 2, h - 6); const half = Math.ceil(w / 136) + 2;
    for (let a = half; a >= -half; a--) for (let b = 2; b >= 0; b--) block(a * 40, b * 40 - a * 39.2, 0, 32, 32, 14 + 74 * (0.5 + 0.5 * Math.sin(a * 0.42 - t * 1.5)) * (1 - b * 0.18), b === 1 ? RED : BLUE);
  },
};

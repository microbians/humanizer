import { PICTURES, blend, clamp, roll } from "./draw.js";

const LEAD = 0.3;  // seconds of silence before the first note of every recording
const LOOKS = {
  flat: { phrase: 0, melody: 0, pedal: 0 }, phrase: { phrase: 1, melody: 0, pedal: 0 },
  melody: { phrase: 1, melody: 1, pedal: 0 }, full: { phrase: 1, melody: 1, pedal: 1 },
};
const still = matchMedia("(prefers-reduced-motion: reduce)");

/** A canvas that keeps the size of its box and knows whether it is on screen. draw(context, w, h) gets CSS pixels. */
class Picture {
  constructor(canvas, draw) {
    this.canvas = canvas; this.context = canvas.getContext("2d"); this.draw = draw; this.seen = false; this.onSeen = () => {};
    new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect, dots = Math.min(devicePixelRatio, 2); if (!width) return;
      this.w = width; this.h = height; canvas.width = Math.round(width * dots); canvas.height = Math.round(height * dots); this.dots = dots; this.paint();
    }).observe(canvas);
    new IntersectionObserver(([entry]) => { this.seen = entry.isIntersecting; if (this.seen) this.onSeen(); }).observe(canvas);
  }
  paint() {
    if (!this.w) return;
    this.context.setTransform(this.dots, 0, 0, this.dots, 0, 0); this.context.clearRect(0, 0, this.w, this.h); this.draw(this.context, this.w, this.h);
  }
}

/** A passage with a recording per layer. Changing layer keeps the place in the music. */
class Player {
  static playing = null;
  constructor(root, music) {
    this.root = root; this.music = music; this.from = this.to = "flat"; this.changed = -Infinity; this.idle = Math.min(3.1, music.end / 2);
    this.audio = Object.fromEntries([...root.querySelectorAll("[data-layer]")].map(button => {
      const audio = new Audio(); audio.preload = "none"; audio.src = `audio/${root.dataset.music}-${button.dataset.layer}.m4a`;
      audio.addEventListener("ended", () => { if (audio === this.current) this.stop(); });
      button.addEventListener("click", () => this.choose(button.dataset.layer));
      return [button.dataset.layer, audio];
    }));
    this.button = root.querySelector("[data-play]"); this.button.addEventListener("click", () => this.running ? this.stop() : this.play());
    this.words = root.querySelectorAll("[data-for]"); this.bar = root.querySelector("[data-bar]");
    this.picture = new Picture(root.querySelector("canvas"), (context, w, h) => {
      const k = still.matches ? 1 : 1 - (1 - clamp((performance.now() - this.changed) / 600)) ** 3, a = LOOKS[this.from], b = LOOKS[this.to], big = clamp(w / 1010, 0.5, 1.15);
      const look = Object.fromEntries(Object.keys(a).map(name => [name, a[name] + (b[name] - a[name]) * k]));
      context.save(); context.scale(big, big);
      roll(context, w / big, h / big, music, blend(music.layers[this.from], music.layers[this.to], k), this.now, look); context.restore();
    });
    this.show();
  }
  get current() { return this.audio[this.to]; }
  get now() { return this.started ? Math.min(this.current.currentTime - LEAD, this.music.end + 0.5) : this.idle; }
  async play() {
    if (Player.playing !== this) Player.playing?.stop();
    Player.playing = this; this.running = this.started = true; this.show();
    try { await this.current.play(); } catch (error) { if (error.name !== "AbortError") { this.stop(); throw error; } }
    this.tick();
  }
  stop() { this.running = false; this.current.pause(); if (this.current.ended) { this.current.currentTime = 0; this.started = false; } if (Player.playing === this) Player.playing = null; this.show(); this.tick(); }
  choose(layer) {
    if (layer === this.to) { if (!this.running) this.play(); return; }
    const place = this.started ? this.current.currentTime : 0; this.current.pause();
    this.from = this.to; this.to = layer; this.changed = performance.now(); this.current.currentTime = place; this.play();
  }
  show() {
    this.button.setAttribute("aria-label", this.running ? "Pause" : "Play"); this.button.classList.toggle("running", !!this.running);
    for (const button of this.root.querySelectorAll("[data-layer]")) button.setAttribute("aria-pressed", button.dataset.layer === this.to);
    for (const words of this.words) words.hidden = words.dataset.for !== this.to;
  }
  tick() {
    cancelAnimationFrame(this.frame);
    const step = () => {
      if (this.picture.seen) this.picture.paint();
      this.bar.style.transform = `scaleX(${this.started ? clamp(this.now / this.music.end) : 0})`;
      if (this.running || performance.now() - this.changed < 700) this.frame = requestAnimationFrame(step);
    };
    this.frame = requestAnimationFrame(step);
  }
}

// small pictures share one clock, and only those on screen are painted
const small = [...document.querySelectorAll("canvas[data-picture]")].map(canvas => new Picture(canvas, (context, w, h) => PICTURES[canvas.dataset.picture](context, w, h, still.matches ? 1.2 : performance.now() / 1000)));
let clock = 0;
function animate() { const seen = small.filter(picture => picture.seen); seen.forEach(picture => picture.paint()); clock = seen.length && !still.matches ? requestAnimationFrame(animate) : 0; }
for (const picture of small) picture.onSeen = () => { clock ||= requestAnimationFrame(animate); };

const music = await (await fetch("music.json")).json();
for (const root of document.querySelectorAll("[data-music]")) new Player(root, music[root.dataset.music]);

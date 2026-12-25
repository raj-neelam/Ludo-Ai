// Draws the board and plays animations. It knows nothing about the rules or the API.

import { COLORS, HOME_COLUMN, SAFE, START, TRACK, YARD, arrange, nest, yardCenter } from "./layout.js";

const HOP = 0.17, HOP_HEIGHT = 0.38, CAPTURE = 0.55, ROLL = 0.5;
const PAD = 0.3; // cells of plate around the board
const SPAN = 15 + 2 * PAD;
const BACKGROUND = "#171717", PLATE = "#242425";
const PIPS = [[], [4], [0, 8], [0, 4, 8], [0, 2, 6, 8], [0, 2, 4, 6, 8], [0, 2, 3, 5, 6, 8]];

const smooth = (t) => t * t * (3 - 2 * t);
const easeOut = (t) => 1 - (1 - t) ** 3;

function mix(a, b, t) {
  const parse = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [parse(a), parse(b)];
  return "#" + x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, "0")).join("");
}

export class Board {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.art = document.createElement("canvas");
    this.speed = 1;
    this.reset([], [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    let last = performance.now();
    const frame = (now) => {
      this.tick(Math.min(Math.max(now - last, 0) / 1000, 0.05) * this.speed); // the first frame can start before `last`
      last = now;
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  reset(seats, tokens) {
    this.jobs?.forEach((job) => job.cancel());
    this.jobs = new Set();
    this.seats = seats;
    this.tokens = tokens.map((row) => [...row]);
    this.spots = arrange(this.tokens, seats);
    this.lift = {};
    this.particles = [];
    this.active = null;
    this.dice = null;
    this.choices = {}; // key -> advice from 0 to 1, or null
    this.time = 0;
  }

  // -- animations: each returns a promise -------------------------------

  // Calls step(t) with t from 0 to 1. Rejects if a new game starts meanwhile.
  animate(seconds, step) {
    return new Promise((resolve, reject) => {
      const job = { elapsed: 0, seconds, step, resolve, cancel: () => reject(new Cancelled()) };
      this.jobs.add(job);
    });
  }

  wait(seconds) {
    return this.animate(seconds, () => {});
  }

  async roll(seat, value) {
    const spin = (300 + Math.random() * 120) * (Math.random() < 0.5 ? -1 : 1);
    let face = 1 + Math.floor(Math.random() * 6), shown = 0;
    await this.animate(ROLL, (t) => {
      if (t > 0.7) face = value;
      else if (t - shown > 0.14) [face, shown] = [1 + ((face + Math.floor(Math.random() * 5)) % 6), t];
      this.dice = { seat, face, angle: spin * (1 - easeOut(t)), scale: Math.min(1, t * 5) * (1 + 0.28 * Math.sin(Math.PI * t)) };
    });
    this.dice = { seat, face: value, angle: 0, scale: 1 };
  }

  async move({ seat, token, start, end, captured }) {
    const mover = `${seat}-${token}`;
    const steps = start === 0 ? [end] : Array.from({ length: end - start }, (_, i) => start + 1 + i);
    for (const progress of steps) {
      this.tokens[seat][token] = progress;
      const victims = progress === end ? captured.map(([s, t]) => `${s}-${t}`) : [];
      if (progress === end) for (const [s, t] of captured) this.tokens[s][t] = 0;
      // Neighbours make room, or grow back, while the token is in the air.
      const targets = arrange(this.tokens, this.seats);
      const hop = HOP * (start === 0 ? 2 : 1);
      const from = { ...this.spots };
      const total = victims.length ? hop * 0.55 + CAPTURE : hop;
      let burst = !victims.length;
      await this.animate(total, (t) => {
        const now = t * total;
        for (const [key, target] of Object.entries(targets)) {
          const out = victims.includes(key);
          const raw = Math.min(1, Math.max(0, out ? (now - hop * 0.55) / CAPTURE : now / hop));
          this.spots[key] = from[key].map((v, i) => v + (target[i] - v) * smooth(raw));
          this.lift[key] = (out ? 1.6 : key === mover ? HOP_HEIGHT : 0) * Math.sin(Math.PI * raw);
        }
        if (!burst && now >= hop * 0.8) {
          burst = true;
          this.burst(targets[mover], COLORS[captured[0][0]], 26);
        }
      });
      this.spots = targets;
      this.lift = {};
    }
    if (end === 57) {
      this.burst(this.spots[mover], COLORS[seat], 30);
      await this.wait(0.3);
    }
    await this.wait(0.1);
  }

  async celebrate(seat) {
    for (let i = 0; i < 6; i++) {
      this.burst([3 + Math.random() * 9, 3 + Math.random() * 9], COLORS[seat], 40);
      await this.wait(0.35);
    }
  }

  burst([x, y], color, count) {
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * 2 * Math.PI, force = 1 + Math.random() * 4;
      this.particles.push({
        x, y, vx: Math.cos(angle) * force, vy: Math.sin(angle) * force, age: 0,
        life: 0.35 + Math.random() * 0.4, size: 0.05 + Math.random() * 0.07,
        color: mix(color, "#ffffff", Math.random() / 2),
      });
    }
  }

  // -- input -------------------------------------------------------------

  toCell(event) {
    const box = this.canvas.getBoundingClientRect();
    return [((event.clientX - box.left) / box.width) * SPAN - PAD, ((event.clientY - box.top) / box.height) * SPAN - PAD];
  }

  // The selectable token under a click, with some slack for fingers.
  tokenAt([x, y]) {
    let best = null, nearest = Infinity;
    for (const key of Object.keys(this.choices)) {
      const [tx, ty, r] = this.spots[key];
      const d = Math.hypot(x - tx, y - ty);
      if (d < Math.max(r, 0.45) && d < nearest) [best, nearest] = [key, d];
    }
    return best;
  }

  // -- drawing -----------------------------------------------------------

  resize() {
    const size = Math.round(this.canvas.clientWidth * (window.devicePixelRatio || 1));
    if (!size || size === this.canvas.width) return;
    this.canvas.width = this.canvas.height = this.art.width = this.art.height = size;
    this.unit = size / SPAN;
    this.paint();
    this.draw();
  }

  scale(ctx) {
    ctx.setTransform(this.unit, 0, 0, this.unit, PAD * this.unit, PAD * this.unit);
  }

  // Everything that never moves, drawn once per size.
  paint() {
    const c = this.art.getContext("2d");
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.art.width, this.art.height);
    this.scale(c);
    const box = (x, y, w, h, r, color, inset = 0) => {
      c.fillStyle = color;
      c.beginPath();
      c.roundRect(x + inset, y + inset, w - 2 * inset, h - 2 * inset, r);
      c.fill();
    };
    const dot = (x, y, r, color) => {
      c.fillStyle = color;
      c.beginPath();
      c.arc(x, y, r, 0, 2 * Math.PI);
      c.fill();
    };
    box(-PAD, -PAD, SPAN, SPAN, 0.5, PLATE);
    YARD.forEach(([x, y], seat) => {
      box(x, y, 6, 6, 0.45, COLORS[seat], 0.06);
      box(x + 0.6, y + 0.6, 4.8, 4.8, 0.38, mix(COLORS[seat], BACKGROUND, 0.74));
      for (let t = 0; t < 4; t++) {
        dot(...nest(seat, t), 0.56, mix(COLORS[seat], BACKGROUND, 0.42));
        dot(...nest(seat, t), 0.48, mix(COLORS[seat], BACKGROUND, 0.6));
      }
    });
    TRACK.forEach(([x, y], i) => {
      const seat = START.indexOf(i);
      box(x, y, 1, 1, 0.17, seat < 0 ? "#EEEDE9" : COLORS[seat], 0.03);
      if (!SAFE.has(i)) return;
      c.fillStyle = seat < 0 ? "#B0AFAA" : mix(COLORS[seat], "#ffffff", 0.55);
      c.beginPath();
      for (let k = 0; k < 10; k++) {
        const r = k % 2 ? 0.15 : 0.33, a = -Math.PI / 2 + (k * Math.PI) / 5;
        c.lineTo(x + 0.5 + r * Math.cos(a), y + 0.5 + r * Math.sin(a));
      }
      c.fill();
    });
    HOME_COLUMN.forEach((cells, seat) => cells.forEach(([x, y]) => box(x, y, 1, 1, 0.17, COLORS[seat], 0.03)));
    c.save();
    c.beginPath();
    c.roundRect(6.03, 6.03, 2.94, 2.94, 0.17);
    c.clip();
    const corners = [[6, 6], [9, 6], [9, 9], [6, 9]];
    [[3, 0], [0, 1], [1, 2], [2, 3]].forEach(([a, b], seat) => {
      c.fillStyle = COLORS[seat];
      c.beginPath();
      c.moveTo(...corners[a]);
      c.lineTo(...corners[b]);
      c.lineTo(7.5, 7.5);
      c.fill();
    });
    c.strokeStyle = PLATE;
    c.lineWidth = 0.08;
    c.beginPath();
    c.moveTo(6, 6); c.lineTo(9, 9); c.moveTo(9, 6); c.lineTo(6, 9);
    c.stroke();
    c.restore();
  }

  tick(dt) {
    this.time += dt;
    for (const job of [...this.jobs]) {
      job.elapsed += dt;
      const t = Math.min(1, job.elapsed / job.seconds);
      job.step(t);
      if (t === 1) {
        this.jobs.delete(job);
        job.resolve();
      }
    }
    for (const p of this.particles) {
      p.age += dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vx *= Math.max(0, 1 - 3 * dt);
      p.vy *= Math.max(0, 1 - 3 * dt);
    }
    this.particles = this.particles.filter((p) => p.age < p.life);
    this.draw();
  }

  draw() {
    const c = this.ctx;
    if (!this.unit) return;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    c.drawImage(this.art, 0, 0);
    this.scale(c);
    if (this.active !== null) {
      const [x, y] = YARD[this.active];
      c.strokeStyle = `rgba(255,255,255,${0.6 + 0.25 * Math.sin(this.time * 5)})`;
      c.lineWidth = 0.08;
      c.beginPath();
      c.roundRect(x + 0.1, y + 0.1, 5.8, 5.8, 0.42);
      c.stroke();
    }
    this.drawDice(c);
    this.drawTokens(c);
    for (const p of this.particles) {
      c.fillStyle = p.color;
      c.beginPath();
      c.arc(p.x, p.y, p.size * (1 - p.age / p.life), 0, 2 * Math.PI);
      c.fill();
    }
  }

  drawDice(c) {
    if (!this.dice) return;
    const { seat, face, angle, scale, invite } = this.dice;
    const [x, y] = yardCenter(seat);
    const s = scale * (invite ? 1.06 + 0.06 * Math.sin(this.time * 6) : 1);
    c.save();
    c.translate(x, y);
    c.fillStyle = "rgba(0,0,0,.35)";
    c.beginPath();
    c.ellipse(0.04, 0.12, 0.54 * s, 0.54 * s, 0, 0, 2 * Math.PI);
    c.fill();
    c.rotate((angle * Math.PI) / 180);
    c.scale(s, s);
    c.fillStyle = "#fff";
    c.beginPath();
    c.roundRect(-0.52, -0.52, 1.04, 1.04, 0.24);
    c.fill();
    c.fillStyle = mix(COLORS[seat], "#000000", 0.25);
    if (invite) {
      c.font = "800 0.27px Montserrat, sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText("ROLL", 0, 0.02);
    } else {
      for (const p of PIPS[face]) {
        c.beginPath();
        c.arc(((p % 3) - 1) * 0.26, (Math.floor(p / 3) - 1) * 0.26, 0.1, 0, 2 * Math.PI);
        c.fill();
      }
    }
    c.restore();
  }

  drawTokens(c) {
    const lift = (k) => this.lift[k] || 0;
    const keys = Object.keys(this.spots).sort(
      (a, b) => (lift(a) > 0) - (lift(b) > 0) || this.spots[a][1] - this.spots[b][1]);
    const circle = (x, y, r, color) => {
      c.fillStyle = color;
      c.beginPath();
      c.arc(x, y, Math.max(r, 0), 0, 2 * Math.PI);
      c.fill();
    };
    for (const key of keys) {
      const [x, y, r] = this.spots[key], h = lift(key);
      circle(x + 0.02 + h * 0.1, y + 0.07 + h * 0.15, r * 1.04, `rgba(0,0,0,${0.32 / (1 + h)})`);
    }
    const pulse = 0.5 + 0.5 * Math.sin(this.time * 7);
    for (const key of keys) {
      const h = lift(key), color = COLORS[key[0]];
      const [x, y0, r0] = this.spots[key];
      const r = r0 * (1 + 0.12 * Math.min(h / HOP_HEIGHT, 1.5)), y = y0 - h;
      circle(x, y, r, "#fff");
      circle(x, y, r * 0.86, mix(color, "#000000", 0.22));
      circle(x, y - r * 0.05, r * 0.8, color);
      circle(x, y - r * 0.05, r * 0.42, mix(color, "#ffffff", 0.38));
      if (!(key in this.choices)) continue;
      c.strokeStyle = BACKGROUND;
      c.lineWidth = r * 0.2;
      c.beginPath();
      c.arc(x, y, r * (1.02 + 0.1 * pulse), 0, 2 * Math.PI);
      c.stroke();
    }
    for (const [key, advice] of Object.entries(this.choices)) {
      if (advice === null) continue;
      const [x, y, r] = this.spots[key];
      const best = advice === Math.max(...Object.values(this.choices));
      const top = y - r - 0.32;
      c.fillStyle = best ? "#fff" : "#3e3e40";
      c.beginPath();
      c.roundRect(x - 0.42, top - 0.19, 0.84, 0.38, 0.19);
      c.fill();
      c.fillStyle = best ? BACKGROUND : "#fff";
      c.font = "700 0.25px Montserrat, sans-serif";
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.fillText(`${Math.round(advice * 100)}%`, x, top + 0.02);
    }
  }
}

export class Cancelled extends Error {}

// Draws the village: land, buildings, people walking between ticks, speech bubbles, day and night. The scene is
// painted at its native 640 x 416 and scaled up; names and bubbles are written on top at screen resolution.

import { CHIMNEYS, PERSON, STANCE, TILE, TREE, WINDOWS, buildPeople, canvas, drawLand, drawSails, drawStall, icon } from "./art.js";
import { GROUND, H, STALLS, TREES, W } from "./engine/map.js";
import { DAY } from "./engine/world.js";

const lerp = (a, b, t) => a + (b - a) * t;
export const hourOf = (t) => 6 + ((t % DAY) / DAY) * 18;

export class Renderer {
  constructor(cv) {
    buildPeople();
    this.cv = cv;
    this.g = cv.getContext("2d");
    this.scene = canvas(W * TILE, H * TILE);
    this.s = this.scene.getContext("2d");
    this.land = drawLand();
    this.water = [];
    GROUND.forEach((k, i) => { if (k === "water") this.water.push([(i % W) * TILE, Math.floor(i / W) * TILE, (i * 37) % 100]); });
    this.vis = {}; // id -> {x, y, fx, fy, tx, ty, dir, inside, moving}
    this.bubbles = []; // {id, text, icon, color, until}
    this.selected = null;
    this.hover = null;
    this.views = null; // id -> stance of the selected villager toward them
    this.dim = 0; // 0..1, the night between two days
    this.dimText = "";
  }

  // Where everybody stands after a tick; they walk there from wherever they were last drawn.
  frame(world, now, ms) {
    this.t = world.t;
    this.start = now;
    this.ms = ms;
    for (const p of world.people) {
      const v = (this.vis[p.id] ??= { x: p.x, y: p.y });
      const jump = v.inside; // out of a door: start there
      Object.assign(v, { fx: jump ? p.x : v.x, fy: jump ? p.y : v.y, tx: p.x, ty: p.y, dir: p.dir, inside: p.inside, moving: p.x !== p.px || p.y !== p.py, busy: p.busy });
    }
  }

  say(id, text, now, ms, name = null) {
    this.bubbles = this.bubbles.filter((b) => b.id !== id);
    this.bubbles.push({ id, text, icon: name, until: now + ms });
  }

  resize() {
    const w = Math.round(this.cv.clientWidth * devicePixelRatio), h = Math.round((w * H) / W);
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
    return w / (W * TILE);
  }

  // The villager under a point of the canvas (CSS pixels).
  at(px, py) {
    const k = this.cv.clientWidth / (W * TILE), x = px / k / TILE, y = py / k / TILE;
    let best = null, bd = 1.1;
    for (const [id, v] of Object.entries(this.vis)) {
      const d = v.inside ? 9 : Math.hypot(v.x + 0.5 - x, v.y + 0.3 - y);
      if (d < bd) { bd = d; best = id; }
    }
    return best;
  }

  draw(now) {
    const s = this.s, hour = hourOf(this.t ?? 0), k = this.resize();
    s.drawImage(this.land, 0, 0);
    for (const [x, y, ph] of this.water) { // ripples drift downstream
      const o = (now / 90 + ph) % 32;
      if (o < 16) { s.fillStyle = "rgba(190,226,240,.55)"; s.fillRect(x + ((ph * 7) % 10) + 1, y + Math.floor(o), 4, 1); }
    }
    const a = Math.max(0, Math.min(1, (now - this.start) / this.ms)), sprites = []; // a frame can carry a time before `start`
    for (const [id, v] of Object.entries(this.vis)) {
      v.x = lerp(v.fx, v.tx, a); v.y = lerp(v.fy, v.ty, a);
      if (v.inside) continue;
      sprites.push([v.y * TILE + 14, () => this.person(id, v, now, a)]);
    }
    for (const [i, [x, y]] of TREES.entries()) sprites.push([y * TILE + 14, () => s.drawImage(TREE[(i * 7) % 3 === 0 ? 1 : 0], x * TILE - 4, y * TILE - 16)]);
    STALLS.forEach((st, i) => sprites.push([st.y * TILE + 14, () => drawStall(s, i)]));
    sprites.sort((p, q) => p[0] - q[0]).forEach(([, f]) => f());
    drawSails(s, now);
    if (hour < 9 || hour > 16) for (const [i, [x, y]] of CHIMNEYS.entries()) for (let j = 0; j < 4; j++) { // smoke
      const o = ((now / 60 + i * 13 + j * 12) % 48) / 48;
      s.fillStyle = `rgba(235,235,230,${0.5 * (1 - o)})`; s.fillRect(Math.round(x + Math.sin(o * 6 + i) * 2 + o * 5), Math.round(y - o * 22), 2 + Math.floor(o * 3), 2 + Math.floor(o * 3));
    }
    this.light(hour);
    const g = this.g;
    g.imageSmoothingEnabled = false;
    g.drawImage(this.scene, 0, 0, this.cv.width, this.cv.height);
    this.text(g, k, now);
  }

  person(id, v, now, a) {
    const s = this.s, x = Math.round(v.x * TILE), y = Math.round(v.y * TILE) - 2, walking = v.moving && a < 1;
    s.fillStyle = "rgba(30,40,30,.32)"; s.fillRect(x + 3, y + 14, 10, 2);
    if (id === this.selected || id === this.hover) { s.fillStyle = id === this.selected ? "#f2c14e" : "rgba(255,255,255,.7)"; for (const r of [[1, 15, 4, 1], [11, 15, 4, 1], [1, 12, 1, 3], [14, 12, 1, 3]]) s.fillRect(x + r[0], y + r[1], r[2], r[3]); }
    const legs = walking ? 1 + (Math.floor(now / (v.busy === "flee" ? 70 : 130)) % 2) : 0;
    const bob = !walking && Math.floor(now / 520 + x) % 5 === 0 ? 1 : 0;
    s.drawImage(PERSON[id][v.dir][legs], x, y + bob);
  }

  light(hour) {
    const s = this.s, w = this.scene.width, h = this.scene.height;
    const tint = (color, al) => { s.save(); s.globalCompositeOperation = "multiply"; s.globalAlpha = al; s.fillStyle = color; s.fillRect(0, 0, w, h); s.restore(); };
    if (hour < 8) tint("#ffc9a0", (8 - hour) / 2 * 0.55);
    if (hour > 16.5) tint("#ffb27a", Math.min(1, (hour - 16.5) / 2) * 0.6 * Math.max(0, Math.min(1, (21 - hour) / 2)));
    const night = Math.max(0, Math.min(1, (hour - 18.5) / 3));
    if (!night) return;
    tint("#4a5a9c", night * 0.85);
    s.save();
    s.globalCompositeOperation = "lighter";
    for (const [x, y, ww, hh] of WINDOWS) { s.fillStyle = `rgba(255,190,90,${0.75 * night})`; s.fillRect(x, y, ww, hh); s.fillStyle = `rgba(255,170,70,${0.12 * night})`; s.fillRect(x - 5, y - 3, ww + 10, hh + 12); }
    for (const [cx, cy, r] of [[432, 176, 62], [312, 190, 40]]) for (let q = 0; q < 4; q++) { // tavern yard and well lamps
      const rr = r - q * (r / 4.5); s.fillStyle = `rgba(255,170,80,${0.09 * night})`;
      for (let yy = -rr; yy < rr; yy += 2) { const ww = Math.round(Math.sqrt(rr * rr - yy * yy) / 2) * 2; s.fillRect(cx - ww, Math.round(cy + yy * 0.7), 2 * ww, 2); }
    }
    s.restore();
  }

  text(g, k, now) {
    const dpr = devicePixelRatio, u = dpr * Math.max(1, Math.min(1.25, k / dpr / 1.35)), font = '"PingFang SC","Noto Sans SC","Microsoft YaHei",sans-serif';
    const top = (v) => [(v.x + 0.5) * TILE * k, (v.y * TILE - 4) * k];
    g.textBaseline = "middle"; g.textAlign = "center";
    const boxes = [];
    const place = (x, y, w, h) => { // lift a label until it covers no other one
      x = Math.max(w / 2 + 2, Math.min(this.cv.width - w / 2 - 2, x));
      for (let n = 0; n < 9 && boxes.some((b) => Math.abs(b[0] - x) < (b[2] + w) / 2 && Math.abs(b[1] - y) < (b[3] + h) / 2); n++) y -= 5 * u;
      y = Math.max(h / 2 + 2, y);
      boxes.push([x, y, w, h]);
      return [x, y];
    };
    const tags = [], shown = Object.entries(this.vis).filter(([, v]) => !v.inside);
    g.font = `600 ${11 * u}px ui-monospace, Menlo, Consolas, monospace`;
    for (const [id, v] of shown.sort((p, q) => q[1].y - p[1].y)) { // names under the feet, so heads stay clear
      const [cx, cy] = top(v), sel = id === this.selected, w = g.measureText(id).width;
      let y = cy + 23 * k;
      for (let n = 0; n < 3 && tags.some((b) => Math.abs(b[0] - cx) < (b[2] + w) / 2 && Math.abs(b[1] - y) < 11 * u); n++) y += 11 * u;
      tags.push([cx, y, w]);
      g.lineWidth = 3 * u; g.lineJoin = "round"; g.strokeStyle = "rgba(24,30,26,.85)"; g.fillStyle = sel ? "#f2c14e" : "#f4f2e4";
      g.strokeText(id, cx, y); g.fillText(id, cx, y);
      const stance = this.views?.[id];
      if (stance) { // what the selected villager makes of this one
        const w = 15 * u, [bx, by] = place(cx, cy - 4 * u, w, w);
        g.fillStyle = "#1c2722"; g.fillRect(bx - w / 2 - u, by - w / 2 - u, w + 2 * u, w + 2 * u);
        g.fillStyle = STANCE[stance]; g.fillRect(bx - w / 2, by - w / 2, w, w);
        g.drawImage(icon(stance), bx - 5.5 * u, by - 5.5 * u, 11 * u, 11 * u);
      }
    }
    this.bubbles = this.bubbles.filter((b) => b.until > now);
    g.font = `600 ${12.5 * u}px ${font}`;
    for (const b of this.bubbles) {
      const v = this.vis[b.id];
      if (!v || v.inside) continue;
      const pad = 6 * u, iw = b.icon ? 14 * u : 0, w = g.measureText(b.text).width + 2 * pad + iw, h = 20 * u, [cx, cy] = top(v), [x, y] = place(cx, cy - 11 * u, w, h);
      g.fillStyle = "#2a2230"; g.fillRect(x - w / 2 - u, y - h / 2, w + 2 * u, h); g.fillRect(x - w / 2, y - h / 2 - u, w, h + 2 * u);
      g.fillStyle = "#fbf6e6"; g.fillRect(x - w / 2, y - h / 2, w, h);
      if (Math.abs(y - cy + 11 * u) < 2 * u) { g.fillStyle = "#2a2230"; g.fillRect(cx - 3 * u, y + h / 2 + u, 6 * u, 2 * u); g.fillStyle = "#fbf6e6"; g.fillRect(cx - 2 * u, y + h / 2, 4 * u, 2 * u); }
      if (b.icon) g.drawImage(icon(b.icon, "#8a3b2a"), x - w / 2 + pad - u, y - 5.5 * u, 11 * u, 11 * u);
      g.fillStyle = "#2a2230"; g.fillText(b.text, x + iw / 2, y + 0.5 * u);
    }
    if (this.dim > 0) {
      g.fillStyle = `rgba(12,16,24,${this.dim})`; g.fillRect(0, 0, this.cv.width, this.cv.height);
      g.fillStyle = `rgba(244,242,228,${this.dim})`; g.font = `700 ${26 * u}px ${font}`; g.fillText(this.dimText, this.cv.width / 2, this.cv.height / 2);
    }
  }
}

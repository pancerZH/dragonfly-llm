// Pixel renderer: the aquarium (frame, lamp, glass, gravel, plants, air stone), creatures tweened
// between ticks, effects, thought bubbles, and the "fish-eye" overlay of the 9x9 window the model sees.

import { CELL, NATIVE_FACE, PALETTE, rockCanvas, spriteCanvas } from "./sprites.js";
import { HALF, NOVEL_KEY, VIEW, keySpecies } from "./engine/world.js";
import { SPECIES, TOK } from "./engine/species.js";

const lerp = (a, b, t) => a + (b - a) * t;
const FRAME = { side: 10, top: 18, bottom: 20 };
// Filled pixel disc in 2-px steps, brightening what is under it.
function glow(g, cx, cy, r, color, alpha) {
  g.save();
  g.globalCompositeOperation = "lighter";
  g.globalAlpha = alpha;
  g.fillStyle = color;
  for (let dy = -r; dy < r; dy += 2) {
    const w = Math.round(Math.sqrt(r * r - (dy + 1) ** 2) / 2) * 2;
    g.fillRect(Math.round(cx) - w, Math.round(cy) + dy, 2 * w, 2);
  }
  g.restore();
} // aquarium frame around the water, in canvas pixels
const ease = (t) => t * t * (3 - 2 * t);

export class Renderer {
  constructor(canvas, tank) {
    this.cv = canvas;
    this.g = canvas.getContext("2d");
    this.effects = [];
    this.vis = new Map(); // entity id or "fish" -> tween state, see place()
    this.thoughts = []; // queued thought bubbles {sp, mark}, shown one at a time
    this.bubbles = [];
    this.facing = 1;
    this.setTank(tank);
  }

  setTank(tank) {
    this.tank = tank;
    this.W = tank.w * CELL;
    this.H = tank.h * CELL;
    this.ox = FRAME.side;
    this.oy = FRAME.top;
    this.cv.width = this.W + 2 * FRAME.side;
    this.cv.height = this.H + FRAME.top + FRAME.bottom;
    this.g.imageSmoothingEnabled = false;
    // Decor is drawn only: the sensor layer never sees it.
    let s = 12345;
    const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 4294967296);
    this.weeds = Array.from({ length: Math.floor(tank.w / 1.5) }, () => ({
      x: rnd() * this.W, h: 14 + rnd() * 30, ph: rnd() * 6, hue: rnd() < 0.5 ? PALETTE.G : PALETTE.T,
    }));
    this.stone = { x: Math.floor(this.W * 0.86), y: this.H - 10 };
    this.air = [];
    this.gravel = makeGravel(this.W, rnd);
    this.frame = makeFrame(this.W, this.H);
  }

  // Canvas pixel -> tank cell (or null outside the water).
  cellAt(px, py) {
    const c = Math.floor((px - this.ox) / CELL), r = Math.floor((py - this.oy) / CELL);
    return r >= 0 && r < this.tank.h && c >= 0 && c < this.tank.w ? [r, c] : null;
  }

  // Where to draw something this frame. Each move tweens from where the sprite was last drawn, not
  // from its previous cell, so a move that starts before the last one finished never jumps back;
  // jumps of more than one cell (respawn, relocation) snap.
  place(key, pr, pc, r, c, a) {
    let v = this.vis.get(key);
    if (!v || ((v.r !== r || v.c !== c) && Math.abs(r - pr) + Math.abs(c - pc) > 1)) {
      const far = Math.abs(r - pr) + Math.abs(c - pc) > 1;
      v = { sy: far ? r : pr, sx: far ? c : pc };
      this.vis.set(key, v);
    }
    v.r = r;
    v.c = c;
    v.y = lerp(v.sy, r, a);
    v.x = lerp(v.sx, c, a);
    v.seen = this.frameNo;
    return v;
  }

  // Show a thought bubble over the fish: a creature's icon and a mark (heart, danger or alert).
  think(sp, mark) {
    if (!this.thoughts.some((t) => t.sp === sp && t.mark === mark)) this.thoughts.push({ sp, mark });
  }

  drawThought(fx, fy, now) {
    const t = this.thoughts[0];
    if (!t) return;
    t.t0 ??= now;
    const life = 2400, k = (now - t.t0) / life;
    if (k >= 1) {
      this.thoughts.shift();
      return;
    }
    const g = this.g, W = this.W;
    const bw = 30, bh = 18;
    const s = Math.min(1, 0.6 + k * 8); // pop in
    const bx = Math.round(Math.min(W - bw - 1, Math.max(1, fx + 8 - bw / 2))), by = Math.round(Math.max(-FRAME.top + 1, fy - bh - 5));
    g.save();
    g.globalAlpha = k > 0.85 ? (1 - k) / 0.15 : 1;
    g.translate(bx + bw / 2, by + bh);
    g.scale(s, s);
    g.translate(-bw / 2, -bh);
    g.fillStyle = "#e8f6ff";
    g.strokeStyle = PALETTE.k;
    g.fillRect(1, 0, bw - 2, bh);
    g.fillRect(0, 1, bw, bh - 2);
    g.fillRect(bw / 2 - 2, bh, 4, 2); // tail
    g.fillRect(bw / 2 - 1, bh + 2, 2, 2);
    const icon = spriteCanvas(t.sp);
    const sc = 14 / Math.max(icon.width, icon.height);
    g.imageSmoothingEnabled = false;
    g.drawImage(icon, 2, 2 + (14 - icon.height * sc) / 2, icon.width * sc, icon.height * sc);
    g.drawImage(spriteCanvas(t.mark), 18, 4 + (t.mark === "alert" && Math.floor(now / 200) % 2 ? -1 : 0));
    g.restore();
  }

  addEffect(e) {
    this.effects.push({ ...e, t0: performance.now() });
  }

  draw(now, alpha, { fishEye = false, view = null, octoFriendly = true } = {}) {
    const g = this.g, tank = this.tank, W = this.W, H = this.H;
    const a = ease(Math.min(1, Math.max(0, alpha)));
    g.clearRect(0, 0, this.cv.width, this.cv.height);
    g.save();
    g.translate(this.ox, this.oy);
    g.beginPath();
    g.rect(0, 0, W, H);
    g.clip();
    this.frameNo = (this.frameNo || 0) + 1;
    if (tank.t !== this.lastT) {
      // a new tick: every tween restarts from the position drawn last frame
      this.lastT = tank.t;
      for (const [k, v] of this.vis) {
        if (v.seen < this.frameNo - 1) this.vis.delete(k);
        else { v.sy = v.y; v.sx = v.x; }
      }
    }

    // water, with the lamp's glow from above and slow light shafts
    const grd = g.createLinearGradient(0, 0, 0, H);
    grd.addColorStop(0, "#14607e");
    grd.addColorStop(0.5, "#0b3a56");
    grd.addColorStop(1, "#06223a");
    g.fillStyle = grd;
    g.fillRect(0, 0, W, H);
    g.fillStyle = "#fff2c0";
    for (let i = 0; i < 6; i++) {
      g.globalAlpha = 0.035 + 0.015 * Math.sin(now * 0.0007 + i * 1.7);
      const x = ((i * 131 + now * 0.006) % (W + 160)) - 40;
      g.beginPath();
      g.moveTo(x, 0); g.lineTo(x + 28, 0); g.lineTo(x - 30, H); g.lineTo(x - 70, H);
      g.fill();
    }
    g.globalAlpha = 0.12;
    g.fillRect(0, 0, W, 2); // surface line
    g.globalAlpha = 0.06;
    for (let x = 0; x < W; x += 8) g.fillRect(x + Math.round(Math.sin(now * 0.003 + x) * 2), 3, 4, 1);
    g.globalAlpha = 1;
    // gravel, plants, air stone
    g.drawImage(this.gravel, 0, H - this.gravel.height);
    for (const wd of this.weeds) {
      for (let y = 0; y < wd.h; y += 2) {
        const sway = Math.sin(now * 0.002 + wd.ph + y * 0.15) * (y / wd.h) * 4;
        g.fillStyle = wd.hue;
        g.fillRect(Math.round(wd.x + sway), H - 5 - y, 2, 2);
      }
    }

    g.fillStyle = "#5b6275";
    g.fillRect(this.stone.x - 4, this.stone.y, 10, 5);
    g.fillStyle = "#7d859a";
    g.fillRect(this.stone.x - 3, this.stone.y, 8, 1);
    if (Math.random() < 0.35) this.air.push({ x: this.stone.x + (Math.random() * 4 - 2), y: this.stone.y, v: 0.5 + Math.random() * 0.4, s: Math.random() < 0.3 ? 3 : 2 });
    this.air = this.air.filter((b) => (b.y -= b.v) > 2);
    g.fillStyle = "rgba(200,240,255,0.55)";
    for (const b of this.air) g.fillRect(Math.round(b.x + Math.sin(b.y * 0.15) * 2), Math.round(b.y), b.s, b.s);

    // entities
    for (const e of tank.ents.values()) {
      const p = this.place(e.id, e.pr ?? e.r, e.pc ?? e.c, e.r, e.c, a);
      const x = Math.round(p.x * CELL), y = Math.round(p.y * CELL);
      if (e.sp === "rock") {
        g.drawImage(rockCanvas(e.w, e.h, e.id + 1), x, y);
        continue;
      }
      let name = e.sp;
      if (e.sp === "octopus" && !octoFriendly) name = "octopusAngry";
      if (e.face === undefined) e.face = e.id % 2 ? 1 : -1;
      if (e.c !== e.pc) e.face = e.c > e.pc ? 1 : -1;
      const flip = NATIVE_FACE[e.sp] !== undefined && e.face !== NATIVE_FACE[e.sp];
      const bob = SPECIES[e.sp].roam ? Math.round(Math.sin(now * 0.004 + e.id) * 1) : 0;
      g.drawImage(spriteCanvas(name, 0, flip), x, y + bob);
    }
    if (tank.ents.size) {
      for (const e of tank.ents.values()) {
        if (e.sp !== "lantern") continue;
        // centred on the lure tip, which sits near the sprite's top front corner
        const p = this.vis.get(e.id), sw = spriteCanvas("lantern").width;
        const flip = e.face !== NATIVE_FACE.lantern;
        const x = p.x * CELL + (flip ? sw - 3 : 3), y = p.y * CELL + 2 + Math.round(Math.sin(now * 0.004 + e.id));
        const a = 0.2 + 0.08 * Math.sin(now * 0.005 + e.id);
        glow(g, x, y, 6, PALETTE.l, a);
        glow(g, x, y, 2, PALETTE.l, a);
      }
    }

    // the fish
    const f = tank.fish;
    if (f.c !== f.pc) this.facing = f.c > f.pc ? 1 : -1;
    const fp = this.place("fish", f.pr, f.pc, f.r, f.c, a);
    const fx = fp.x * CELL, fy = fp.y * CELL + Math.round(Math.sin(now * 0.006));
    if (f.alive) {
      glow(g, fx + 8, fy + 8, 10, PALETTE.C, 0.22);
      g.drawImage(spriteCanvas("fish", Math.floor(now / 220), this.facing !== NATIVE_FACE.fish), Math.round(fx), Math.round(fy));
    }

    // bubbles from the fish
    if (Math.random() < 0.04) this.bubbles.push({ x: fx + 8 + this.facing * 6, y: fy + 4, v: 0.3 + Math.random() * 0.3 });
    g.fillStyle = "rgba(160,240,255,0.55)";
    this.bubbles = this.bubbles.filter((b) => (b.y -= b.v) > 0);
    for (const b of this.bubbles) g.fillRect(Math.round(b.x + Math.sin(b.y * 0.2)), Math.round(b.y), 2, 2);

    if (fishEye && view) this.drawFishEye(fx, fy, view, now);

    // effects
    this.effects = this.effects.filter((e) => now - e.t0 < (e.life || 1200));
    g.textAlign = "center";
    g.font = "bold 10px monospace";
    for (const e of this.effects) {
      const k = (now - e.t0) / (e.life || 1200);
      const x = e.c * CELL + 8, y = e.r * CELL - k * 18;
      g.globalAlpha = 1 - k;
      if (e.kind === "text") {
        g.fillStyle = "#000";
        g.fillText(e.text, x + 1, y + 1);
        g.fillStyle = e.color;
        g.fillText(e.text, x, y);
      } else if (e.kind === "burst") {
        g.fillStyle = e.color;
        for (let i = 0; i < 10; i++) {
          const ang = (i / 10) * Math.PI * 2, rad = 3 + k * 14;
          g.fillRect(Math.round(x + Math.cos(ang) * rad), Math.round(e.r * CELL + 8 + Math.sin(ang) * rad), 2, 2);
        }
      } else if (e.kind === "drop") {
        const yy = lerp(-CELL, e.r * CELL, Math.min(1, k * 2.5));
        g.globalAlpha = 1;
        g.drawImage(spriteCanvas("pellet"), e.c * CELL, Math.round(yy));
      }
      g.globalAlpha = 1;
    }
    g.restore();

    // frame and glass on top, then the thought bubble (may overlap the lid)
    g.drawImage(this.frame, 0, 0);
    if (f.alive) {
      g.save();
      g.translate(this.ox, this.oy);
      this.drawThought(fx, fy, now);
      g.restore();
    }
  }

  // Outline of the 9x9 window and a tint for each cell by what the model receives there.
  drawFishEye(fx, fy, view, now) {
    const g = this.g;
    const x0 = Math.round(fx) - HALF * CELL, y0 = Math.round(fy) - HALF * CELL;
    for (let i = 0; i < VIEW; i++) {
      for (let j = 0; j < VIEW; j++) {
        const key = view[i * VIEW + j];
        const col = keyColor(key);
        if (!col) continue;
        g.globalAlpha = 0.22;
        g.fillStyle = col;
        g.fillRect(x0 + j * CELL + 1, y0 + i * CELL + 1, CELL - 2, CELL - 2);
      }
    }
    g.globalAlpha = 0.6 + 0.3 * Math.sin(now * 0.006);
    g.strokeStyle = PALETTE.m;
    g.setLineDash([4, 3]);
    g.strokeRect(x0 + 0.5, y0 + 0.5, VIEW * CELL - 1, VIEW * CELL - 1);
    g.setLineDash([]);
    g.globalAlpha = 1;
  }
}

// Gravel band along the bottom of the tank.
function makeGravel(W, rnd) {
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = 8;
  const g = cv.getContext("2d");
  const cols = ["#c9a66b", "#8c6d46", "#e2cfa0", "#5b4a38", "#a3896a", "#6f7c8c"];
  g.fillStyle = "#5b4a38";
  g.fillRect(0, 3, W, 5);
  for (let x = 0; x < W; x += 2) {
    const h = 2 + Math.floor(rnd() * 3);
    g.fillStyle = cols[Math.floor(rnd() * cols.length)];
    g.fillRect(x, 8 - h - Math.floor(rnd() * 3), 2 + Math.floor(rnd() * 2), h);
  }
  return cv;
}

// The aquarium around the water: lid with a lamp strip, metal rims, glass edges and reflections,
// and a wooden stand. The water window is left transparent.
function makeFrame(W, H) {
  const { side, top, bottom } = FRAME;
  const cv = document.createElement("canvas");
  cv.width = W + 2 * side;
  cv.height = H + top + bottom;
  const g = cv.getContext("2d");
  const CW = cv.width, CH = cv.height;
  const rect = (x, y, w, h, c) => { g.fillStyle = c; g.fillRect(x, y, w, h); };
  // metal body
  rect(0, 0, CW, CH, "#1b2133");
  // lid
  rect(2, 0, CW - 4, 2, "#3e4a68");
  rect(0, 2, CW, 8, "#262e45");
  rect(0, 9, CW, 1, "#11151f");
  // lamp strip under the lid
  rect(side + 6, 10, W - 12, 3, "#fff1b8");
  rect(side + 6, 13, W - 12, 1, "#e0c878");
  rect(side + 2, 10, 4, 3, "#3e4a68");
  rect(side + W - 6, 10, 4, 3, "#3e4a68");
  // top rim
  rect(0, top - 4, CW, 4, "#2c3550");
  rect(0, top - 4, CW, 1, "#46557a");
  // side posts with a highlight
  rect(2, top, 2, H, "#3a4562");
  rect(CW - 4, top, 2, H, "#11151f");
  // bottom rim and wooden stand
  rect(0, top + H, CW, 4, "#2c3550");
  rect(0, top + H, CW, 1, "#46557a");
  rect(0, top + H + 4, CW, bottom - 4, "#6b4428");
  rect(0, top + H + 4, CW, 1, "#8a5a36");
  for (let x = 24; x < CW; x += 48) rect(x, top + H + 6, 1, bottom - 7, "#4e301b");
  rect(0, CH - 2, CW, 2, "#3c2616");
  // water window, glass edges and two reflection streaks
  g.clearRect(side, top, W, H);
  g.fillStyle = "rgba(170,230,255,0.35)";
  g.fillRect(side, top, 1, H);
  g.fillRect(side + W - 1, top, 1, H);
  g.fillStyle = "rgba(255,255,255,0.06)";
  for (const [x0, w] of [[0.08, 10], [0.14, 4], [0.62, 6]]) {
    for (let y = 0; y < H; y += 2) g.fillRect(side + Math.round(W * x0 + (H - y) * 0.35), top + y, w, 2);
  }
  return cv;
}

// Colour of a sensor key: innate tokens fixed, novel species a stable hue from their index.
export function keyColor(key) {
  if (key === TOK.DOT) return null;
  if (key === TOK.WALL) return "#8a93a8";
  if (key === TOK.SELF) return PALETTE.c;
  if (key === TOK.STAR) return PALETTE.y;
  if (key === TOK.HAT) return PALETTE.v;
  if (key === TOK.PRED) return PALETTE.r;
  if (key >= NOVEL_KEY) return `hsl(${((key - NOVEL_KEY) * 67) % 360} 90% 65%)`;
  return "#fff";
}

export function keyGlyph(key) {
  return { [TOK.DOT]: "·", [TOK.WALL]: "#", [TOK.SELF]: "@", [TOK.STAR]: "*", [TOK.HAT]: "^", [TOK.PRED]: "P" }[key]
    ?? (key >= NOVEL_KEY ? String.fromCharCode(945 + (key - NOVEL_KEY)) : "?");
}

export { keySpecies };

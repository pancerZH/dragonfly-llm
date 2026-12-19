// Pixel renderer: tank background, decor, creatures tweened between ticks, effects, and the
// "fish-eye" overlay that shows the 9x9 window the model actually sees.

import { CELL, NATIVE_FACE, PALETTE, rockCanvas, spriteCanvas } from "./sprites.js";
import { HALF, NOVEL_KEY, VIEW, keySpecies } from "./engine/world.js";
import { SPECIES, TOK } from "./engine/species.js";

const lerp = (a, b, t) => a + (b - a) * t;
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
    this.cv.width = tank.w * CELL;
    this.cv.height = tank.h * CELL;
    this.g.imageSmoothingEnabled = false;
    // Decor is drawn only: the sensor layer never sees it.
    let s = 12345;
    const rnd = () => ((s = (s * 1103515245 + 12345) >>> 0) / 4294967296);
    this.weeds = Array.from({ length: Math.floor(tank.w / 1.5) }, () => ({
      x: rnd() * tank.w * CELL, h: 14 + rnd() * 30, ph: rnd() * 6, hue: rnd() < 0.5 ? PALETTE.G : PALETTE.T,
    }));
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
    const g = this.g, W = this.cv.width;
    const bw = 30, bh = 18;
    const s = Math.min(1, 0.6 + k * 8); // pop in
    const bx = Math.round(Math.min(W - bw - 1, Math.max(1, fx + 8 - bw / 2))), by = Math.round(Math.max(1, fy - bh - 5));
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
    const g = this.g, tank = this.tank, W = this.cv.width, H = this.cv.height;
    const a = ease(Math.min(1, Math.max(0, alpha)));
    this.frameNo = (this.frameNo || 0) + 1;
    if (tank.t !== this.lastT) {
      // a new tick: every tween restarts from the position drawn last frame
      this.lastT = tank.t;
      for (const [k, v] of this.vis) {
        if (v.seen < this.frameNo - 1) this.vis.delete(k);
        else { v.sy = v.y; v.sx = v.x; }
      }
    }

    // water
    const grd = g.createLinearGradient(0, 0, 0, H);
    grd.addColorStop(0, "#06203a");
    grd.addColorStop(1, "#020812");
    g.fillStyle = grd;
    g.fillRect(0, 0, W, H);
    // light shafts
    g.globalAlpha = 0.05;
    g.fillStyle = PALETTE.c;
    for (let i = 0; i < 5; i++) {
      const x = ((i * 157 + now * 0.01) % (W + 200)) - 100;
      g.beginPath();
      g.moveTo(x, 0); g.lineTo(x + 40, 0); g.lineTo(x - 60, H); g.lineTo(x - 120, H);
      g.fill();
    }
    // neon cell grid
    g.globalAlpha = 0.06;
    g.fillStyle = PALETTE.c;
    for (let x = 0; x <= W; x += CELL) g.fillRect(x, 0, 1, H);
    for (let y = 0; y <= H; y += CELL) g.fillRect(0, y, W, 1);
    g.globalAlpha = 1;
    // sand + weeds
    g.fillStyle = "#1c1a2a";
    g.fillRect(0, H - 5, W, 5);
    for (const wd of this.weeds) {
      for (let y = 0; y < wd.h; y += 2) {
        const sway = Math.sin(now * 0.002 + wd.ph + y * 0.15) * (y / wd.h) * 4;
        g.fillStyle = wd.hue;
        g.fillRect(Math.round(wd.x + sway), H - 5 - y, 2, 2);
      }
    }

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
        const p = this.vis.get(e.id), x = p.x * CELL, y = p.y * CELL;
        g.globalAlpha = 0.18 + 0.08 * Math.sin(now * 0.005 + e.id);
        g.fillStyle = PALETTE.l;
        g.beginPath();
        g.arc(x + 3, y + 2, 6, 0, Math.PI * 2);
        g.fill();
        g.globalAlpha = 1;
      }
    }

    // the fish
    const f = tank.fish;
    if (f.c !== f.pc) this.facing = f.c > f.pc ? 1 : -1;
    const fp = this.place("fish", f.pr, f.pc, f.r, f.c, a);
    const fx = fp.x * CELL, fy = fp.y * CELL + Math.round(Math.sin(now * 0.006));
    if (f.alive) {
      g.globalAlpha = 0.25;
      g.fillStyle = PALETTE.c;
      g.beginPath();
      g.arc(fx + 8, fy + 8, 11, 0, Math.PI * 2);
      g.fill();
      g.globalAlpha = 1;
      g.drawImage(spriteCanvas("fish", Math.floor(now / 220), this.facing !== NATIVE_FACE.fish), Math.round(fx), Math.round(fy));
    }

    // bubbles from the fish
    if (Math.random() < 0.04) this.bubbles.push({ x: fx + 8 + this.facing * 6, y: fy + 4, v: 0.3 + Math.random() * 0.3 });
    g.fillStyle = "rgba(160,240,255,0.55)";
    this.bubbles = this.bubbles.filter((b) => (b.y -= b.v) > 0);
    for (const b of this.bubbles) g.fillRect(Math.round(b.x + Math.sin(b.y * 0.2)), Math.round(b.y), 2, 2);

    if (fishEye && view) this.drawFishEye(fx, fy, view, now);
    if (f.alive) this.drawThought(fx, fy, now);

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

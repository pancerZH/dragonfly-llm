// All pixel art, drawn in code at 16 px per tile: ground, buildings, trees, people, icons.

import { BUILDINGS, FIELD, GROUND, H, PEN, STALLS, TABLES, W, WELL } from "./engine/map.js";

export const TILE = 16;
export const STANCE = { trust: "#3b8fd6", stranger: "#6d7a72", wary: "#c98a1e", fear: "#cf3f5f" };

export function canvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

export function rowsCanvas(rows, palette) {
  const c = canvas(rows[0].length, rows.length), g = c.getContext("2d");
  rows.forEach((row, y) => [...row].forEach((ch, x) => { if (palette[ch]) { g.fillStyle = palette[ch]; g.fillRect(x, y, 1, 1); } }));
  return c;
}

function random(seed) {
  let s = seed;
  return () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 4294967296);
}

// -- icons (9 x 9), white ink ------------------------------------------------------------------------------------
export const ICONS = {
  trust: [".........", ".www.www.", "wwwwwwwww", "wwwwwwwww", ".wwwwwww.", "..wwwww..", "...www...", "....w....", "........."],
  stranger: [".........", ".........", ".........", "...www...", "...www...", "...www...", ".........", ".........", "........."],
  wary: ["...www...", "...www...", "...www...", "...www...", "...www...", "....w....", ".........", "...www...", "...www..."],
  fear: [".wwwwwww.", "wwwwwwwww", "w..www..w", "w..www..w", "wwww.wwww", ".wwwwwww.", "..w.w.w..", "..w.w.w..", "........."],
  kind: ["....w....", "..wwwww..", ".w.www.w.", "...www...", "wwwwwwwww", "wwwwwwwww", ".wwwwwww.", ".wwwwwww.", ".wwwwwww."],
  cheat: ["..wwwww..", ".ww...ww.", "ww..w..ww", "w..www..w", "w..w....w", "w...ww..w", "ww.www.ww", ".ww.w.ww.", "..wwwww.."],
  violent: ["w...w...w", ".w..w..w.", "..w.w.w..", "...www...", "wwwwwwwww", "...www...", "..w.w.w..", ".w..w..w.", "w...w...w"],
  told: [".wwwwwww.", "wwwwwwwww", "w.w.w.w.w", "wwwwwwwww", ".wwwwwww.", "..ww.....", ".ww......", ".w.......", "........."],
  trade: ["...www...", "..w...w..", ".wwwwwww.", "wwwwwwwww", "ww.www.ww", "wwwwwwwww", "ww.www.ww", ".wwwwwww.", "........."],
  inn: [".........", "w........", "w........", "w.ww.....", "wwwwwwwww", "wwwwwwwww", "w.......w", "w.......w", "........."],
  memory: ["..wwwww..", ".w.....w.", "w..www..w", "w.w...w.w", "w.w.w.w.w", "w.w..w..w", "w..w.....", ".w.....w.", "..wwwww.."],
  meet: ["..w...w..", ".www.www.", "..w...w..", ".www.www.", "wwwwwwwww", "wwwwwwwww", ".www.www.", ".w.w.w.w.", ".w.w.w.w."],
};
const iconCache = {};
export const icon = (name, color = "#fff") => (iconCache[name + color] ??= rowsCanvas(ICONS[name], { w: color }));

// -- people --------------------------------------------------------------------------------------------------------
// o outline, h hair, s skin, d skin in shade, k eye, c shirt, C shirt in shade, p trousers, b boots
export const BODY = {
  down: [
    "................", "....oooooooo....", "...ohhhhhhhho...", "...ohhhhhhhho...", "...ohhsssshho...", "...ohskssksho...", "...osssssssdo...", "....osssssdo....",
    "...occccccCCo...", "..oscccccccCso..", "..oscccccccCso..", "...oocccccCoo...", "....oppppppo....",
  ],
  up: [
    "................", "....oooooooo....", "...ohhhhhhhho...", "...ohhhhhhhho...", "...ohhhhhhhho...", "...ohhhhhhhho...", "...ohhhhhhhho...", "....osshhsdo....",
    "...occccccCCo...", "..oscccccccCso..", "..oscccccccCso..", "...oocccccCoo...", "....oppppppo....",
  ],
  left: [
    "................", "....oooooooo....", "...ohhhhhhhho...", "...ohhhhhhhho...", "...osssshhhho...", "...osksshhhho...", "...ossssshhho...", "....osssssdo....",
    "....occccCCo....", "....occsscCo....", "....occsscCo....", "....oocccCoo....", "....oppppppo....",
  ],
};
export const LEGS = {
  front: [
    ["....oppooppo....", "....obboobbo....", "................"],
    ["....oppooppo....", "....obbooooo....", ".....oo........."],
    ["....oppooppo....", "....oooobbo.....", ".........oo....."],
  ],
  side: [
    [".....opppo......", ".....obbbo......", "................"],
    ["....oppoppo.....", "...obbo.obbo....", "................"],
    [".....opppo......", "....obbbbo......", "................"],
  ],
};

const dark = (hex, k = 0.72) => "#" + [1, 3, 5].map((i) => Math.round(parseInt(hex.slice(i, i + 2), 16) * k).toString(16).padStart(2, "0")).join("");

const LOOKS = {
  Anna: { hair: "#a85a24", shirt: "#c8553d", pants: "#6b3b33", long: true, cap: "#f4efe2", apron: "#f4efe2" },
  Bruno: { hair: "#2c2730", shirt: "#6a5a50", pants: "#3b3438", skin: "#c98f63", beard: "#2c2730", apron: "#7b4a2a" },
  Clara: { hair: "#e8c35a", shirt: "#4fa79c", pants: "#2f6b66", long: true },
  Dante: { hair: "#2f2a35", shirt: "#7a4fa3", pants: "#3c2c52", hat: "#4b3168", skin: "#d9a273" },
  Elsa: { hair: "#d98440", shirt: "#7fae4f", pants: "#5a4a34", long: true },
  Felix: { hair: "#7a5533", shirt: "#4f7fbf", pants: "#33475f", hat: "#e2c069", beard: "#7a5533" },
  Gina: { hair: "#5c3a26", shirt: "#d9a441", pants: "#7a5a2a", cap: "#c23f3f", long: true, skin: "#c98f63" },
  Hugo: { hair: "#a4402a", shirt: "#9c3b2e", pants: "#3d4a3a", beard: "#a4402a" },
  Iris: { hair: "#23202c", shirt: "#c86aa0", pants: "#6f3a63", long: true },
  Jonas: { hair: "#9a958c", shirt: "#e0dac8", pants: "#8a8270", cap: "#e9e4d6" },
  Lena: { hair: "#6b452c", shirt: "#46597c", pants: "#2b3650", long: true },
  Otto: { hair: "#d9a273", shirt: "#3f6b4a", pants: "#4a3a2c", beard: "#5c3a26", apron: "#efe8d6" },
};

function person(look, dir, legs) {
  const skin = look.skin ?? "#f0c49a", palette = {
    o: "#2a2230", h: look.hair, s: skin, d: dark(skin, 0.86), k: "#2a2230", c: look.shirt, C: dark(look.shirt, 0.82), p: look.pants, b: "#4a3324",
  };
  const c = rowsCanvas([...BODY[dir], ...legs], palette), g = c.getContext("2d");
  const px = (color, ...rects) => { g.fillStyle = color; for (const r of rects) g.fillRect(...r); };
  if (look.long) {
    if (dir === "down") px(look.hair, [4, 6, 1, 3], [11, 6, 1, 3]);
    if (dir === "up") px(look.hair, [4, 7, 8, 3]);
    if (dir === "left") px(look.hair, [9, 6, 3, 4]);
  }
  if (look.beard && dir === "down") px(look.beard, [5, 7, 6, 1], [6, 6, 4, 1]), px(dark(skin, 0.7), [7, 6, 2, 1]);
  if (look.beard && dir === "left") px(look.beard, [4, 7, 4, 1], [4, 6, 2, 1]);
  if (look.apron && dir !== "up") px(look.apron, dir === "down" ? [5, 9, 6, 4] : [5, 9, 2, 4]);
  if (look.cap) px(look.cap, [4, 1, 8, 2], [4, 3, 8, 1]), px(dark(look.cap, 0.85), [4, 3, 8, 1]);
  if (look.hat) px(look.hat, [5, 0, 6, 3], [2, 3, 12, 1]), px(dark(look.hat), [5, 2, 6, 1], [2, 4, 12, 1]);
  return c;
}

function flip(c) {
  const out = canvas(c.width, c.height), g = out.getContext("2d");
  g.translate(c.width, 0); g.scale(-1, 1); g.drawImage(c, 0, 0);
  return out;
}

// id -> {down, up, left, right}: [standing, step, other step]
export const PERSON = {};
export function buildPeople() {
  for (const [id, look] of Object.entries(LOOKS)) {
    const left = LEGS.side.map((l) => person(look, "left", l));
    PERSON[id] = { down: LEGS.front.map((l) => person(look, "down", l)), up: LEGS.front.map((l) => person(look, "up", l)), left, right: left.map(flip) };
  }
}

// -- the land ------------------------------------------------------------------------------------------------------
const C = {
  grass: "#6d9f58", grassD: "#5f8f4c", grassL: "#80b168", path: "#c7a673", pathD: "#ad8b5a", pathL: "#d9bd8d", paving: "#b3ab9c", pavingD: "#968e80", pavingL: "#c5beb0",
  plank: "#a67a4c", plankD: "#875f38", water: "#4688b0", waterD: "#3a7499", waterL: "#8cc4dc", soil: "#86603a", soilD: "#6e4d2d", ink: "#2a2230",
};

export function drawLand() {
  const c = canvas(W * TILE, H * TILE), g = c.getContext("2d"), rnd = random(11);
  const px = (color, x, y, w = 1, h = 1) => { g.fillStyle = color; g.fillRect(x, y, w, h); };
  const kind = (x, y) => (x < 0 || y < 0 || x >= W || y >= H ? "grass" : GROUND[y * W + x]);
  const speck = (x, y, n, colors, w = 1) => { for (let k = 0; k < n; k++) px(colors[Math.floor(rnd() * colors.length)], x + Math.floor(rnd() * 15), y + Math.floor(rnd() * 15), w, 1); };
  for (let ty = 0; ty < H; ty++) for (let tx = 0; tx < W; tx++) {
    const x = tx * TILE, y = ty * TILE, k = kind(tx, ty);
    px(C.grass, x, y, 16, 16);
    speck(x, y, 7, [C.grassD, C.grassD, C.grassL], 2);
    if (k === "grass" && rnd() < 0.1) { const f = ["#f4efe2", "#f2c14e", "#d98ab0"][Math.floor(rnd() * 3)], a = x + 3 + Math.floor(rnd() * 9), b = y + 3 + Math.floor(rnd() * 9); px(f, a - 1, b, 3, 1); px(f, a, b - 1, 1, 3); px("#b8722a", a, b); }
    if (k === "path") {
      px(C.path, x, y, 16, 16); speck(x, y, 9, [C.pathD, C.pathL], 2);
      for (const [dx, dy] of [[0, -1], [0, 1], [-1, 0], [1, 0]]) if (["grass", "field"].includes(kind(tx + dx, ty + dy))) {
        for (let i = 0; i < 16; i += 2) { const n = 1 + Math.floor(rnd() * 3); dx ? px(C.grass, dx < 0 ? x : x + 16 - n, y + i, n, 2) : px(C.grass, x + i, dy < 0 ? y : y + 16 - n, 2, n); }
      }
    }
    if (k === "paving") {
      px(C.paving, x, y, 16, 16);
      for (const [a, b, w, h] of [[0, 0, 9, 7], [10, 0, 6, 7], [0, 8, 5, 8], [6, 8, 10, 8]]) { px(C.pavingD, x + a, y + b + h - 1, w, 1); px(C.pavingD, x + a + w - 1, y + b, 1, h); if (rnd() < 0.35) px(C.pavingL, x + a, y + b, w - 1, h - 1); }
    }
    if (k === "yard") for (let i = 0; i < 4; i++) { px(i % 2 ? C.plank : "#9c7145", x, y + 4 * i, 16, 4); px(C.plankD, x, y + 4 * i + 3, 16, 1); px(C.plankD, x + Math.floor(rnd() * 15), y + 4 * i, 1, 3); }
    if (k === "field") { px(C.soil, x, y, 16, 16); for (let i = 2; i < 16; i += 5) { px(C.soilD, x, y + i + 2, 16, 1); for (let a = 1; a < 16; a += 5) { px("#7fae4f", x + a, y + i - 1, 3, 2); px("#5f8f3c", x + a + 1, y + i + 1, 1, 1); if (rnd() < 0.3) px("#e08a3a", x + a + 1, y + i, 1, 1); } } }
    if (k === "water") { px(C.water, x, y, 16, 16); speck(x, y, 3, [C.waterD], 4); if (kind(tx - 1, ty) !== "water") px("#cbb585", x, y, 2, 16); if (kind(tx + 1, ty) !== "water") px("#cbb585", x + 14, y, 2, 16); if (ty && ["grass", "path"].includes(kind(tx, ty - 1))) px("#cbb585", x, y, 16, 3); if (ty < H - 1 && ["grass", "path"].includes(kind(tx, ty + 1))) px("#cbb585", x, y + 14, 16, 2); }
    if (k === "bridge") { for (let i = 0; i < 16; i += 4) { px("#9a6d40", x + i, y, 3, 16); px("#6f4b2a", x + i + 3, y, 1, 16); } if (kind(tx, ty - 1) !== "bridge") px("#6f4b2a", x, y, 16, 3), px("#b98a57", x, y, 16, 1); if (kind(tx, ty + 1) !== "bridge") px("#6f4b2a", x, y + 13, 16, 3), px("#b98a57", x, y + 13, 16, 1); }
  }
  const pen = { x: PEN.x * 16, y: PEN.y * 16, w: PEN.w * 16, h: PEN.h * 16 }; // sheep and their fence
  for (let i = 0; i < pen.w; i += 8) for (const yy of [pen.y, pen.y + pen.h - 5]) px("#8a6238", pen.x + i, yy, 2, 6), px("#a67a4c", pen.x + i, yy + 2, 8, 1);
  for (let i = 0; i < pen.h - 4; i += 8) px("#8a6238", pen.x + pen.w - 2, pen.y + i, 2, 6);
  for (const [a, b] of [[4, 14], [17, 24], [8, 33]]) { px("#f4efe2", pen.x + a, pen.y + b, 9, 6); px("#dcd5c2", pen.x + a, pen.y + b + 5, 9, 1); px(C.ink, pen.x + a - 2, pen.y + b + 1, 3, 3); px(C.ink, pen.x + a + 1, pen.y + b + 6, 1, 2); px(C.ink, pen.x + a + 7, pen.y + b + 6, 1, 2); }
  for (const [name, b] of Object.entries(BUILDINGS)) building(px, name, b);
  for (const [x, y] of TABLES) { px("#6f4b2a", 16 * x + 3, 16 * y + 11, 2, 4); px("#6f4b2a", 16 * x + 11, 16 * y + 11, 2, 4); px("#d1a26a", 16 * x + 1, 16 * y + 4, 14, 7); px("#8f643b", 16 * x + 1, 16 * y + 10, 14, 1); px("#f2c14e", 16 * x + 4, 16 * y + 5, 3, 3); px("#fff", 16 * x + 4, 16 * y + 4, 3, 1); }
  const [wx, wy] = [WELL[0] * 16, WELL[1] * 16];
  px("#7d7668", wx + 1, wy + 7, 14, 8); px("#a39b8b", wx + 1, wy + 7, 14, 2); px("#2f5f7d", wx + 3, wy + 8, 10, 3); px("#6f4b2a", wx + 1, wy - 3, 2, 11); px("#6f4b2a", wx + 13, wy - 3, 2, 11); px("#a8452f", wx - 1, wy - 7, 18, 4); px("#7d3122", wx - 1, wy - 4, 18, 1);
  return c;
}

const HOUSES = {
  church: { roof: "#5c6b86", wall: "#ddd6c6" }, clara: { roof: "#4c8a82", wall: "#efe5cf" }, bakery: { roof: "#b5563a", wall: "#f0dfbd" }, tavern: { roof: "#8c4a34", wall: "#e2c596" },
  elsa: { roof: "#7a9a4a", wall: "#eadfc6" }, smithy: { roof: "#55505a", wall: "#a79d92" }, dante: { roof: "#6c4d92", wall: "#e6d9c4" }, iris: { roof: "#a85384", wall: "#f0e2d2" },
  farm: { roof: "#c08a3a", wall: "#d8b98a" }, hugo: { roof: "#4f6b3f", wall: "#b08254" }, mill: { roof: "#8a6a4a", wall: "#e8e0cc" }, felix: { roof: "#41719c", wall: "#d9cdb4" },
};
export const WINDOWS = []; // lit after dark: [x, y, w, h]
export const CHIMNEYS = [];

function building(px, name, b) {
  const { roof, wall } = HOUSES[name], x = b.x * 16, y = b.y * 16, w = b.w * 16, h = b.h * 16, base = y + h, wallH = name === "tavern" ? 24 : 19, top = y + 2;
  px("rgba(30,40,30,.28)", x + 1, base - 1, w, 4);
  px(C.ink, x + 1, base - wallH - 1, w - 2, wallH + 1);
  px(wall, x + 2, base - wallH, w - 4, wallH - 1);
  px(dark(wall, 0.85), x + 2, base - 4, w - 4, 3);
  for (let i = x + 2; i < x + w - 3; i += 14) px(dark(wall, 0.62), i, base - wallH, 2, wallH - 1); // timber frame
  const eaves = base - wallH + 3;
  px(C.ink, x - 1, top, w + 2, eaves - top + 1); // roof
  for (let yy = top + 1, k = 0; yy < eaves; yy += 4, k++) {
    px(k % 2 ? roof : dark(roof, 0.9), x, yy, w, Math.min(4, eaves - yy));
    px(dark(roof, 0.7), x, Math.min(yy + 3, eaves - 1), w, 1);
    for (let i = (k % 2) * 4; i < w; i += 8) px(dark(roof, 0.7), x + i, yy, 1, Math.min(4, eaves - yy));
  }
  px("rgba(255,255,255,.22)", x, top + 1, w, 2);
  const dx = b.door[0] * 16 + 3;
  px(C.ink, dx - 1, base - 14, 12, 14); px("#7a4f2c", dx, base - 13, 10, 13); px("#5f3b20", dx + 4, base - 13, 1, 13); px("#f2c14e", dx + 7, base - 7, 1, 2);
  for (let i = x + 6; i < x + w - 10; i += 16) if (Math.abs(i + 4 - dx - 5) > 11) { px(C.ink, i, base - 13, 9, 8); px("#a9cfe0", i + 1, base - 12, 7, 6); px(C.ink, i + 4, base - 12, 1, 6); WINDOWS.push([i + 1, base - 12, 7, 6]); }
  if (name === "church") { // tower and bell
    const m = x + w / 2;
    px(C.ink, m - 10, y - 14, 20, 38); px(wall, m - 9, y - 13, 18, 36); px(C.ink, m - 5, y - 6, 10, 11); px("#e0b040", m - 3, y - 3, 6, 5); px("#a87a20", m - 4, y + 2, 8, 1);
    for (let k = 0; k < 6; k++) px(k % 2 ? roof : dark(roof, 0.85), m - 11 + 2 * k, y - 14 - 2 * k - 2, 22 - 4 * k, 2);
    px(C.ink, m - 1, y - 33, 2, 8); px(C.ink, m - 3, y - 31, 6, 2);
  } else if (name !== "mill") { const cx = x + w - 13; px(C.ink, cx, top - 6, 8, 12); px("#96695a", cx + 1, top - 5, 6, 11); px("#c49a86", cx + 1, top - 5, 6, 2); CHIMNEYS.push([cx + 4, top - 7]); }
  const sign = { bakery: "#e2b36a", tavern: "#f2c14e", smithy: "#cfd4da", iris: "#f3a7cf", clara: "#e05a5a" }[name];
  if (sign) { px(C.ink, dx + 13, base - 17, 10, 8); px("#f4efe2", dx + 14, base - 16, 8, 6); px(sign, dx + 16, base - 15, 4, 4); }
  if (name === "hugo") for (let i = 0; i < 3; i++) px("#a67a4c", x + w + 1, base - 4 - 4 * i, 8, 3), px("#e0bd8a", x + w + 1, base - 4 - 4 * i, 2, 3);
  if (name === "smithy") px("#4a4650", x - 9, base - 8, 8, 3), px("#4a4650", x - 7, base - 5, 4, 5);
}

export function drawSails(g, t) { // the mill turns
  const b = BUILDINGS.mill, cx = b.x * 16 + 32, cy = b.y * 16 + 16;
  for (let k = 0; k < 4; k++) {
    const a = t / 2600 + (k * Math.PI) / 2;
    for (let r = 3; r < 27; r += 1.5) {
      const x = Math.round(cx + Math.cos(a) * r), y = Math.round(cy + Math.sin(a) * r);
      g.fillStyle = "#5f3b20"; g.fillRect(x, y, 2, 2);
      if (r > 8) { g.fillStyle = "#efe8d6"; g.fillRect(Math.round(x - Math.sin(a) * 4), Math.round(y + Math.cos(a) * 4), 3, 3); }
    }
  }
  g.fillStyle = "#2a2230"; g.fillRect(cx - 1, cy - 1, 4, 4);
}

export const TREE = [0, 1].map((v) => {
  const c = canvas(24, 32), g = c.getContext("2d"), rnd = random(5 + v);
  g.fillStyle = "rgba(30,40,30,.3)"; g.fillRect(5, 28, 14, 3);
  g.fillStyle = "#6f4b2a"; g.fillRect(10, 21, 4, 9); g.fillStyle = "#553719"; g.fillRect(13, 21, 1, 9);
  const blob = (r, color, ox = 0, oy = 0) => { g.fillStyle = color; for (let y = -r; y <= r; y++) { const w = Math.floor(Math.sqrt(r * r - y * y)); g.fillRect(12 + ox - w, 12 + oy + y, 2 * w, 1); } };
  if (v === 0) { blob(11, "#2a3a26"); blob(10, "#3f7338"); blob(7, "#4f8a42", -2, -2); blob(3, "#69a653", -4, -4); } else {
    for (let k = 0; k < 4; k++) { const w = 5 + 4 * k, y = 2 + 5 * k; for (let i = 0; i < 7; i++) { const ww = Math.round((w * (i + 3)) / 9); g.fillStyle = i === 6 ? "#24402c" : "#33613f"; g.fillRect(12 - ww, y + i, 2 * ww, 1); g.fillStyle = "#4a7f52"; g.fillRect(12 - ww, y + i, 2, 1); } }
  }
  g.fillStyle = "#8cc06a"; if (v === 0) for (let k = 0; k < 9; k++) g.fillRect(5 + Math.floor(rnd() * 12), 4 + Math.floor(rnd() * 12), 1, 1);
  return c;
}, 0);

const AWNING = ["#c8553d", "#7a4fa3", "#3b7fb5", "#c99a2e"], GOODS = [["#d9a05a", "#b5763a"], ["#c23f3f", "#e07a5a"], ["#9fc0d0", "#6d97ad"], ["#f4efe2", "#d8c8a8"]];
export function drawStall(g, i) {
  const x = STALLS[i].x * 16 - 4, y = STALLS[i].y * 16, px = (c, ...r) => { g.fillStyle = c; g.fillRect(...r); };
  px("rgba(30,40,30,.3)", x, y + 14, 24, 3);
  px("#6f4b2a", x + 1, y - 4, 2, 19); px("#6f4b2a", x + 21, y - 4, 2, 19);
  px("#8f643b", x, y + 6, 24, 9); px("#b98a57", x, y + 5, 24, 2);
  for (let k = 0; k < 6; k++) px(GOODS[i][k % 2], x + 2 + 3.5 * k, y + 2, 3, 4);
  for (let k = 0; k < 6; k++) { px(k % 2 ? "#f4efe2" : AWNING[i], x + 4 * k, y - 10, 4, 7); px(k % 2 ? "#dcd5c2" : dark(AWNING[i]), x + 4 * k, y - 4, 4, 2); }
}

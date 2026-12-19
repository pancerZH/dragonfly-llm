// Hand-made pixel sprites (16 px per tank cell). Each row is one string; '.' is transparent and
// other letters index PALETTE. Look-alike species reuse a shape with a palette swap, mirroring
// the cosine similarity of their sensor vectors.

export const CELL = 16;

export const PALETTE = {
  c: "#3ef0ff", C: "#1a8fb0", m: "#ff4fd8", M: "#a02c8c", w: "#ffffff", k: "#0b0f1a",
  y: "#ffe14f", o: "#ff9a3c", O: "#b8621c", r: "#ff4a5a", R: "#8f1f33", p: "#ff9ad5", P: "#c2508f",
  g: "#7dff8a", G: "#2e9e5a", b: "#6a7bff", B: "#2c3570", s: "#c8d2e0", S: "#7a8496", d: "#3d4558",
  v: "#b07bff", V: "#563196", t: "#3fd9b0", T: "#1f7a66", l: "#fff7a8",
};

const FISH_A = [
  "................",
  "................",
  "................",
  "......mm........",
  ".....mmmm.......",
  "...cccccccc.....",
  "..cccccccccc..mm",
  ".cwkcccccCCcc.mm",
  ".ccccccccCCccmmm",
  "..ccccccccccc.mm",
  "...cccccccc...mm",
  ".....mmm........",
  "......m.........",
  "................",
  "................",
  "................",
];
const FISH_B = FISH_A.map((row, i) =>
  i >= 6 && i <= 10 ? row.slice(0, 13) + (i === 6 || i === 10 ? "..." : i === 8 ? "mm." : "mmm") : row,
);

const PELLET = [
  "................", "................", "................", "................",
  "................", "................", "......yy........", ".....yooy..y....",
  ".....yooy.yoy...", "......yy...y....", "........y.......", ".......yoy......",
  "........y.......", "................", "................", "................",
];

const URCHIN = [
  "................", ".......v........", "...v...v...v....", "....v.vVv.v.....",
  ".....VVVVV......", "..vvVVkVVVVvv...", "....VVVVVVV.....", ".vvVVVVVVVVVvv..",
  "....VVVVVVV.....", "..vvVVVVVVVvv...", ".....VVVVV......", "....v.vVv.v.....",
  "...v...v...v....", ".......v........", "................", "................",
];

const KRILL = [
  "................", "................", "................", "................",
  "...........p....", "..........p.....", "....ppppppPp....", "..pPpPpPpPppw...",
  ".ppPpPpPpPppkp..", "..pPpPpPpPpp....", "....P.P.P.P.....", "...P.P.P.P......",
  "................", "................", "................", "................",
];

const PUFFER = [
  "................", "................", "....o..o..o.....", ".....yyyyyy.....",
  "..o.yyyyyyyy.o..", "...yyyyyyyyyy...", "..yywkyyyyyyyo..", ".oyykkyyyyyyyyo.",
  "..yyyyyyyyyyyo..", "...yyyyOOOOyy...", "..o.yyyyyyyy.o..", ".....yyyyyy.....",
  "....o..o..o.....", "................", "................", "................",
];

const PIRANHA = [
  "................", "................", "................", ".....RR.........",
  "....RRRR........", "...RrrrrrR....RR", "..RrrrrrrrrR.RRR", ".RwkrrrrrrrrRRR.",
  ".Rsrsrrrrrrrrrr.", ".RsRsrrrrrrrRRR.", "..RRrrrrrrrR.RRR", "...RRRRRRRR...RR",
  "......RR........", "................", "................", "................",
];

const LANTERN = [
  "................", "..l.............", "..ly............", "...b............",
  "....b...........", "....BBBBBBB.....", "...BbbbbbbbB..BB", "..BbwkbbbbbbBBBB",
  "..BbbbbbbbbbbBB.", "..BbbbbbbbbbBBBB", "...BBbbbbbbB..BB", ".....BBBBBB.....",
  "................", "................", "................", "................",
];

const SHARK = [
  "................................................",
  "................................................",
  "................................................",
  "....................SS..........................",
  "...................SSS..........................",
  "..................SSSS..........................",
  ".................SSSSS..........................",
  "................SSSSSS...........................".slice(0, 48),
  "........SSSSSSSSSSSSSSSSSSSSSSSSS...............",
  "......SSSsssssssssssssssssssssSSSSSS........SSSS",
  ".....SSssssssssssssssssssssssssssSSSSS....SSSSS.",
  "....SSsssssssssssssssssssssssssssssSSSSSSSSSSS..",
  "...SSsrkssssssssssssssssssssssssssssSSSSSSSSS...",
  "..SSssrrssssssssdsdsdsssssssssssssssssSSSSSS....",
  "..SssssssssssssssdsdsdssssssssssssssssssSSSSS...",
  ".SSswswswssssssssssssssssssssssssssssssSSSSSSS..",
  ".SSswswswwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwSSSSSSSS.",
  "..SSwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwSSS...SSSSS",
  "...SSwwwwwwwwwwwwwwwwwwwwwwwwwwwwwSSS.......SSSS",
  "....SSSwwwwwwwwwwwwwwwwwwwwwwwSSSS..............",
  "......SSSSSSSSSSSSSSSSSSSSSSSSSS................",
  "..............SSSS.......SSS....................",
  "...............SSS........SS....................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
  "................................................",
];

const OCTOPUS = [
  "................................",
  "................................",
  "...........tttttttttt...........",
  ".........tttttttttttttt.........",
  "........tttttttttttttttt........",
  ".......tttttttttttttttttt.......",
  ".......tttTtttttttttTtttt.......",
  "......ttttttttttttttttttttt.....",
  "......tttwwktttttttwwktttttt....".slice(0, 32),
  "......tttwkktttttttwkkttttt.....",
  "......ttttttttttttttttttttt.....",
  ".......tttttttttttttttttttt.....",
  ".......ttttttTTTTTTtttttttt.....",
  "........tttttttttttttttttt......",
  ".........tttttttttttttttt.......",
  "........tt.tt.tt.tt.tt.tt.......",
  ".......tt..tt.tt.tt.tt..tt......",
  "......tt..tt..tt.tt..tt..tt.....",
  ".....tt..tt...tt.tt...tt..tt....",
  ".....t..tt...tt...tt...tt..t....",
  "....tt..t....tt...tt....t..tt...",
  "....t..tt...tt.....tt...tt..t...",
  "...tt..t....t.......t....t..tt..",
  "...t...t...tt.......tt...t...t..",
  "...t..tt...t.........t...tt..t..",
  "..tt..t....t.........t....t..tt.",
  "..t...t...tt.........tt...t...t.",
  "......t...t...........t...t.....",
  "................................",
  "................................",
  "................................",
  "................................",
];

// Marks for the fish's thought bubble: likes it, dangerous, saw something happen.
const HEART = [
  ".rr...rr.", "rrrr.rrrr", "rwrrrrrrr", "rrrrrrrrr", ".rrrrrrr.", "..rrrrr..", "...rrr...", "....r....", ".........",
];
const DANGER = [
  "....r....", "...rrr...", "...rwr...", "..rrwrr..", "..rrwrr..", ".rrrwrrr.", ".rrrrrrr.", "rrrrwrrrr", "rrrrrrrrr",
];
// UI icons (9x9).
const COIN = [
  "..yyyyy..", ".yoooooy.", "yoyyyyyoy", "yoyoooyoy", "yoyoooyoy", "yoyoooyoy", "yoyyyyyoy", ".yoooooy.", "..yyyyy..",
];
const BOLT = [
  ".....yy..", "....yy...", "...yy....", "..yyyyy..", "....yy...", "...yy....", "..yy.....", ".yy......", ".........",
];
const QMARK = [
  "..SSSSS..", ".SS...SS.", ".....SS..", "....SS...", "...SS....", "...SS....", ".........", "...SS....", "...SS....",
];
const MEH = [
  ".........", ".........", ".........", ".........", ".SS.SS.SS", ".SS.SS.SS", ".........", ".........", ".........",
];
const CHECK = [
  ".........", "........g", ".......gg", "......gg.", "g....gg..", "gg..gg...", ".gggg....", "..gg.....", ".........",
];
const EYE = [
  ".........", "..wwwww..", ".wwcccww.", "wwckkkcww", "wwckwkcww", "wwckkkcww", ".wwcccww.", "..wwwww..", ".........",
];
const ALERT = [
  "...yyy...", "...yyy...", "...yyy...", "...yyy...", "....y....", ".........", "...yyy...", "...yyy...", ".........",
];

function swap(rows, map) {
  return rows.map((r) => [...r].map((ch) => map[ch] ?? ch).join(""));
}

export const SPRITES = {
  fish: [FISH_A, FISH_B],
  pellet: [PELLET],
  urchin: [URCHIN],
  krill: [KRILL],
  goldkrill: [swap(KRILL, { p: "y", P: "o" })],
  baitkrill: [swap(KRILL, { p: "r", P: "R", w: "y" })],
  puffer: [PUFFER],
  piranha: [PIRANHA],
  lantern: [LANTERN],
  shark: [SHARK],
  octopus: [OCTOPUS],
  octopusAngry: [swap(OCTOPUS, { t: "r", T: "R" })],
  heart: [HEART],
  danger: [DANGER],
  alert: [ALERT],
  coin: [COIN],
  bolt: [BOLT],
  qmark: [QMARK],
  meh: [MEH],
  check: [CHECK],
  eye: [EYE],
};

// Which way each sprite is drawn (-1 = facing left, 1 = right); the renderer flips to match motion.
export const NATIVE_FACE = { fish: -1, krill: 1, goldkrill: 1, baitkrill: 1, puffer: -1, piranha: -1, lantern: -1, shark: -1 };

const cache = new Map();

// Render a sprite frame to a cached canvas; `flip` mirrors it horizontally.
export function spriteCanvas(name, frame = 0, flip = false) {
  const key = `${name}/${frame}/${flip}`;
  if (cache.has(key)) return cache.get(key);
  const rows = SPRITES[name][frame % SPRITES[name].length];
  const h = rows.length, w = rows[0].length;
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  const g = cv.getContext("2d");
  rows.forEach((row, y) => {
    for (let x = 0; x < w; x++) {
      const ch = row[x];
      if (!ch || ch === ".") continue;
      g.fillStyle = PALETTE[ch];
      g.fillRect(flip ? w - 1 - x : x, y, 1, 1);
    }
  });
  cache.set(key, cv);
  return cv;
}

// Procedural rock for any footprint: seeded blobs, a highlight edge and a few neon moss pixels.
// A shaded pixel stone filling its footprint: rounded corners, lit from above, a few moss patches.
export function rockCanvas(w, h, seed) {
  const key = `rock/${w}x${h}/${seed}`;
  if (cache.has(key)) return cache.get(key);
  const W = w * CELL, H = h * CELL, P = 2; // drawn in 2x2 blocks
  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const g = cv.getContext("2d");
  let s = seed * 2654435761 >>> 0;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const shades = ["#2b2f3a", "#3f4553", "#565d6e", "#727a8c", "#959db0"];
  const cols = W / P, rows = H / P, cut = Math.min(3, Math.floor(Math.min(cols, rows) / 3));
  const inside = (i, j) => {
    const dx = Math.max(0, cut - Math.min(i, cols - 1 - i)), dy = Math.max(0, cut - Math.min(j, rows - 1 - j));
    return dx * dx + dy * dy <= cut * cut;
  };
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      if (!inside(i, j)) continue;
      let k = 3 - Math.floor((3 * j) / rows) + (rnd() < 0.25 ? -1 : 0);
      if (!inside(i, j - 1)) k = 4; // lit top edge
      if (!inside(i, j + 1) || !inside(i + 1, j)) k = 0; // shadowed bottom-right edge
      else if (!inside(i - 1, j)) k = Math.min(4, k + 1);
      g.fillStyle = shades[Math.max(0, Math.min(4, k))];
      if (j < rows / 3 && k > 0 && rnd() < 0.12) g.fillStyle = rnd() < 0.5 ? "#3f8f4e" : "#5fb35f"; // moss
      g.fillRect(i * P, j * P, P, P);
    }
  }
  cache.set(key, cv);
  return cv;
}

export function checkSprites() {
  for (const [name, frames] of Object.entries(SPRITES)) {
    for (const rows of frames) {
      const w = rows[0].length;
      rows.forEach((r, i) => {
        if (r.length !== w) throw new Error(`${name} row ${i}: ${r.length} != ${w}`);
        for (const ch of r) if (ch !== "." && !PALETTE[ch]) throw new Error(`${name}: bad colour ${ch}`);
      });
    }
  }
}

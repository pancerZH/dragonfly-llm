// The village map: 40 x 26 tiles, buildings, places, and walking distances. No drawing here.

export const W = 40, H = 26;

// x, y, w, h in tiles; the door is the tile in front of the building.
export const BUILDINGS = {
  church: { x: 17, y: 2, w: 5, h: 5, door: [19, 7] },
  clara: { x: 4, y: 4, w: 4, h: 3, door: [6, 7] },
  bakery: { x: 10, y: 6, w: 4, h: 3, door: [12, 9] },
  tavern: { x: 24, y: 5, w: 6, h: 4, door: [27, 9] },
  elsa: { x: 3, y: 11, w: 4, h: 3, door: [5, 14] },
  smithy: { x: 9, y: 15, w: 4, h: 3, door: [11, 18] },
  dante: { x: 17, y: 18, w: 3, h: 3, door: [18, 21] },
  iris: { x: 25, y: 16, w: 4, h: 3, door: [26, 19] },
  farm: { x: 3, y: 18, w: 4, h: 3, door: [5, 21] },
  hugo: { x: 24, y: 21, w: 3, h: 3, door: [25, 24] },
  mill: { x: 35, y: 7, w: 4, h: 4, door: [36, 11] },
  felix: { x: 35, y: 16, w: 4, h: 3, door: [36, 19] },
};
export const WELL = [19, 12];
export const STALLS = [ // the seller stands behind (above), customers in front
  { x: 15, y: 11, seller: [15, 10], front: [[15, 12], [16, 12], [14, 12]] },
  { x: 22, y: 11, seller: [22, 10], front: [[22, 12], [23, 12], [21, 12]] },
  { x: 15, y: 15, seller: [15, 14], front: [[15, 16], [16, 16], [14, 16]] },
  { x: 22, y: 15, seller: [22, 14], front: [[22, 16], [23, 16], [21, 16]] },
];
export const TABLES = [[25, 11], [28, 11], [25, 13], [28, 13]];
export const TREES = [
  [1, 1], [3, 1], [8, 1], [12, 2], [14, 1], [24, 1], [27, 2], [29, 1], [35, 2], [37, 1], [38, 4], [36, 5], [1, 5], [1, 9], [9, 11], [1, 16],
  [14, 20], [13, 23], [22, 23], [21, 24], [28, 22], [29, 24], [22, 21], [29, 20], [36, 13], [38, 14], [38, 21], [35, 22], [37, 24],
  [16, 24], [2, 24], [30, 3], [34, 25], [8, 9],
];
export const FIELD = { x: 8, y: 21, w: 5, h: 4 }; // crops: walkable
export const PEN = { x: 0, y: 12, w: 2, h: 3 }; // sheep, drawn only
export const BRIDGE = [13, 14]; // rows
const SQUARE = { x: 14, y: 9, w: 10, h: 8 }, YARD = { x: 24, y: 10, w: 6, h: 5 };

const at = (x, y) => y * W + x;
export const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H;
const within = (r, x, y) => x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
export const riverLeft = (y) => 31 + Math.round(Math.sin(y / 4)); // the river is 3 tiles wide

// What the ground is, for walking and drawing.
export const GROUND = Array.from({ length: W * H }, (_, i) => {
  const x = i % W, y = Math.floor(i / W), r = riverLeft(y);
  if (BRIDGE.includes(y) && x >= r - 1 && x < r + 4) return "bridge";
  if (x >= r && x < r + 3) return "water";
  if (within(SQUARE, x, y)) return "paving";
  if (within(YARD, x, y)) return "yard";
  return within(FIELD, x, y) ? "field" : "grass";
});
const BLOCKED = GROUND.map((g) => g === "water");
for (const b of Object.values(BUILDINGS)) for (let y = b.y; y < b.y + b.h; y++) for (let x = b.x; x < b.x + b.w; x++) BLOCKED[at(x, y)] = true;
for (const [x, y] of [WELL, ...TABLES, ...TREES, ...STALLS.map((s) => [s.x, s.y])]) BLOCKED[at(x, y)] = true;
for (let y = PEN.y; y < PEN.y + PEN.h; y++) for (let x = PEN.x; x < PEN.x + PEN.w; x++) BLOCKED[at(x, y)] = true;
export const walkable = (x, y) => inside(x, y) && !BLOCKED[at(x, y)];

const DIRS = [[0, 1], [1, 0], [0, -1], [-1, 0]];
const cost = (i) => ({ grass: 1.7, field: 2.5 })[GROUND[i]] ?? 1; // people keep to the paths

function distances(tx, ty) {
  const d = new Float32Array(W * H).fill(Infinity), queue = [at(tx, ty)];
  d[queue[0]] = 0;
  while (queue.length) {
    const i = queue.shift(), x = i % W, y = Math.floor(i / W);
    for (const [dx, dy] of DIRS) {
      const j = at(x + dx, y + dy);
      if (walkable(x + dx, y + dy) && d[i] + cost(i) < d[j] - 1e-6) { d[j] = d[i] + cost(i); queue.push(j); }
    }
  }
  return d;
}

const cache = new Map();
const field = (tx, ty) => cache.get(at(tx, ty)) ?? cache.set(at(tx, ty), distances(tx, ty)).get(at(tx, ty));

// The next tile on the way from (x, y) to (tx, ty).
export function stepTo(x, y, tx, ty) {
  if (x === tx && y === ty) return [x, y];
  const d = field(tx, ty);
  let best = [x, y], bd = Infinity;
  for (const [dx, dy] of DIRS) {
    if (!walkable(x + dx, y + dy)) continue;
    const v = d[at(x + dx, y + dy)] + cost(at(x + dx, y + dy));
    if (v < bd) { bd = v; best = [x + dx, y + dy]; }
  }
  return best;
}

// Trodden paths: from every door to the well, each one leaning on those before it.
for (const b of Object.values(BUILDINGS)) {
  cache.clear();
  let [x, y] = b.door;
  for (let k = 0; k < 90 && !["paving", "yard"].includes(GROUND[at(x, y)]); k++) {
    if (GROUND[at(x, y)] === "grass") GROUND[at(x, y)] = "path";
    [x, y] = stepTo(x, y, WELL[0], WELL[1] + 1);
  }
}
cache.clear();

export const reachable = (x, y) => walkable(x, y) && field(WELL[0], WELL[1] + 1)[at(x, y)] < Infinity;

const fronts = new Set(STALLS.flatMap((s) => [s.seller, ...s.front]).map(([x, y]) => at(x, y)));
const spotsIn = (r) => {
  const out = [];
  for (let y = r.y; y < r.y + r.h; y++) for (let x = r.x; x < r.x + r.w; x++) if (reachable(x, y) && !fronts.has(at(x, y))) out.push([x, y]);
  return out;
};
export const around = ([x, y], r = 2) => spotsIn({ x: x - r, y: y - r, w: 2 * r + 1, h: 2 * r + 1 });
export const SPOTS = {
  square: spotsIn(SQUARE), tavern: spotsIn(YARD), river: spotsIn({ x: 28, y: 13, w: 9, h: 3 }),
};

export function placeAt(x, y) {
  if (STALLS.some((s) => [s.seller, ...s.front].some(([a, b]) => a === x && b === y))) return "stall";
  const g = inside(x, y) ? GROUND[at(x, y)] : null;
  if (g === "paving") return "square";
  if (g === "yard") return "tavern";
  return Math.abs(x - riverLeft(y) - 1) <= 3 ? "river" : null;
}

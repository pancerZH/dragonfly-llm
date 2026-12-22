// Prints the map and checks that everybody can get everywhere. Usage: node web/village/tools/map.mjs
import { BUILDINGS, GROUND, H, SPOTS, STALLS, TREES, W, reachable, stepTo, walkable } from "../engine/map.js";

const ch = { grass: ".", path: "=", paving: ":", yard: ",", water: "~", bridge: "#", field: "f" };
const rows = Array.from({ length: H }, (_, y) => Array.from({ length: W }, (_, x) => ch[GROUND[y * W + x]]));
for (const [name, b] of Object.entries(BUILDINGS)) for (let y = b.y; y < b.y + b.h; y++) for (let x = b.x; x < b.x + b.w; x++) rows[y][x] = name[0].toUpperCase();
for (const [x, y] of TREES) rows[y][x] = "T";
for (const s of STALLS) rows[s.y][s.x] = "$";
console.log(rows.map((r) => r.join("")).join("\n"));
const must = [...Object.values(BUILDINGS).map((b) => b.door), ...STALLS.flatMap((s) => [s.seller, ...s.front])];
const bad = must.filter(([x, y]) => !reachable(x, y));
const clash = TREES.filter(([x, y]) => GROUND[y * W + x] !== "grass");
console.log("unreachable:", bad, "trees off the grass:", clash, "spots:", Object.fromEntries(Object.entries(SPOTS).map(([k, v]) => [k, v.length])));
let [x, y] = BUILDINGS.clara.door, n = 0;
while ((x !== BUILDINGS.felix.door[0] || y !== BUILDINGS.felix.door[1]) && n++ < 200) [x, y] = stepTo(x, y, ...BUILDINGS.felix.door);
console.log("clara -> felix:", n, "steps");
if (bad.length || clash.length || n > 199 || !walkable(x, y)) process.exit(1);

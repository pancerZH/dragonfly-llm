// Species catalog: what each tank creature or item is, how big it is, and how the fish's
// 9x9 sensor sees it (a fixed vocabulary token, or a per-species novel vector the fish must learn).

import { Rng } from "./rng.js";

export const TOK = {
  PAD: 0, BOS: 1, SEP: 2, FB: 3, N: 4, E: 5, S: 6, W: 7, NONE: 8,
  DOT: 9, WALL: 10, SELF: 11, STAR: 12, HAT: 13, PRED: 14,
};

// Contact rules (what happens when the fish swims into an occupied cell):
//   solid  - blocked, nothing happens          eat    - fish moves in, item consumed, +gain
//   sting  - fish moves in, item stays, -pain   bite   - blocked, -pain
//   gamble - consumed, +gain with pGood else -pain
//   mood   - friendly: +gain and the creature swims off; hostile: blocked, -pain (flips every `period` steps).
//            The fish sees the mood: while hostile the creature shows its `angryLook` key instead.
//   lethal - the fish dies (never chosen by a healthy model: innate `P`)
// Behaviour (one cell per tick at most): `roam` = chance to drift each tick, `cruise` = chance to keep
// heading; `hunts` within `sight` cells are chased with chance `chase` and eaten when reached (the
// predation the fish can witness); creatures flee anything in `flees` within 2 cells.
export const SPECIES = {
  pellet:    { name: "饲料",     token: TOK.STAR, size: [1, 1], contact: "eat", gain: 28 },
  urchin:    { name: "海胆",     token: TOK.HAT,  size: [1, 1], contact: "sting", pain: 22 },
  shark:     { name: "鲨鱼",     token: TOK.PRED, size: [3, 2], contact: "lethal", roam: 0.3, cruise: 0.85, hunts: ["piranha"], sight: 4, chase: 0.5 },
  rock:      { name: "礁石",     token: TOK.WALL, size: [1, 1], contact: "solid" },
  krill:     { name: "磷虾",     vec: { seed: 1101 }, size: [1, 1], contact: "eat", gain: 30, roam: 0.15, flees: ["piranha"] },
  goldkrill: { name: "金磷虾",   vec: { like: "krill", cos: 0.5, seed: 1102 }, size: [1, 1], contact: "eat", gain: 40, roam: 0.15, flees: ["piranha"] },
  baitkrill: { name: "诱饵虾",   vec: { like: "krill", cos: 0.5, seed: 1103 }, size: [1, 1], contact: "bite", pain: 30, roam: 0.15 },
  puffer:    { name: "河豚",     vec: { seed: 1201 }, size: [1, 1], contact: "gamble", pGood: 0.65, gain: 40, pain: 50, roam: 0.08 },
  octopus:   { name: "变色章鱼", vec: { seed: 1301 }, size: [2, 2], contact: "mood", gain: 30, pain: 30, period: 400, angryLook: "octopusAngry", roam: 0.05 },
  piranha:   { name: "食人鱼",   vec: { seed: 1401 }, size: [1, 1], contact: "bite", pain: 40, roam: 0.3, hunts: ["lantern", "krill"], sight: 6, chase: 0.8, flees: ["shark"] },
  lantern:   { name: "灯笼鱼",   vec: { seed: 1501 }, size: [1, 1], contact: "solid", roam: 0.2, flees: ["piranha"] },
  // Looks only (never placed): what a creature shows in another state, a look-alike of its base.
  octopusAngry: { name: "生气的变色章鱼", vec: { like: "octopus", cos: 0.5, seed: 1302 }, size: [2, 2], look: true },
};

const EMB_STD = 0.02;

function gaussVec(seed, d) {
  const r = new Rng(seed);
  const v = new Float32Array(d);
  for (let i = 0; i < d; i++) v[i] = r.gauss() * EMB_STD;
  return v;
}

function unit(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n) || 1;
  return v.map((x) => x / n);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// Novel vectors follow the training placeholders: N(0, 0.02^2) per dim; look-alikes get an exact
// cosine to their base (as in `sample_batch_novel_vecs`), both rescaled to norm 0.02*sqrt(d).
export function speciesVectors(d) {
  const out = {};
  const target = EMB_STD * Math.sqrt(d);
  for (const [id, sp] of Object.entries(SPECIES)) {
    if (sp.vec && !sp.vec.like) out[id] = gaussVec(sp.vec.seed, d);
  }
  for (const [id, sp] of Object.entries(SPECIES)) {
    if (!sp.vec || !sp.vec.like) continue;
    const base = unit(out[sp.vec.like]);
    const raw = gaussVec(sp.vec.seed, d);
    const p = dot(raw, base);
    const orth = unit(raw.map((x, i) => x - p * base[i]));
    const a = sp.vec.cos;
    const b = Math.sqrt(1 - a * a);
    const u = base.map((x, i) => a * x + b * orth[i]);
    out[sp.vec.like] = base.map((x) => x * target);
    out[id] = u.map((x) => x * target);
  }
  return out;
}

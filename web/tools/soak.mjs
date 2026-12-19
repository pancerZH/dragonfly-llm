// Long-life soak test of the tank rules + model (P0 gate).
// Usage: node tools/soak.mjs [--model dir] [--tanks 16] [--steps 3000] [--window 500] [--temp 1]
//   [--arm self_write|frozen] [--reset_every N] [--mortal] [--pop JSON] [--species JSON] [--json out.json]
// A dead fish is replaced by a fresh one (W = 0, energy reset), so every tank keeps running.

import * as ort from "onnxruntime-node";
import { writeFileSync } from "node:fs";
import { Brain, sampleAction } from "../engine/brain.js";
import { Tank, populate, speciesKey } from "../engine/world.js";
import { SPECIES } from "../engine/species.js";
import { Rng } from "../engine/rng.js";
const MODEL_DIR = process.argv.includes("--model") ? process.argv[process.argv.indexOf("--model") + 1] : new URL("../model", import.meta.url).pathname;

const arg = (name, def) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? def : process.argv[i + 1];
};
const MORTAL = process.argv.includes("--mortal");
const TEMP = +arg("temp", 1); // sampling temperature
const RESET = +arg("reset_every", 0); // control arm: clear W every RESET steps
const N = +arg("tanks", 16), STEPS = +arg("steps", 3000), WIN = +arg("window", 500), ARM = arg("arm", "self_write");
const POP = JSON.parse(arg("pop", JSON.stringify({
  pellet: 5, urchin: 3, shark: 1, krill: 5, goldkrill: 2, baitkrill: 2, puffer: 3, octopus: 1, piranha: 2, lantern: 4,
})));

// --species '{"lantern":{"contact":"solid"}}' overrides catalog fields to test rule variants
for (const [k, v] of Object.entries(JSON.parse(arg("species", "{}")))) Object.assign(SPECIES[k], v);

const brain = await Brain.load(ort, MODEL_DIR, { intraOpNumThreads: 8 });
const lives = Array.from({ length: N }, (_, i) => newLife(i, 0));
const rngs = Array.from({ length: N }, (_, i) => new Rng(1000 + i));
const probeSp = Object.keys(SPECIES).filter((s) => !["rock", "pellet"].includes(s));

function newLife(i, gen) {
  const tank = new Tank({ seed: 77 + i * 131 + gen * 7919, mortal: MORTAL });
  populate(tank, POP);
  return { tank, W: brain.zeroW(), gen, age: 0, recent: [], run: 0, lastAct: -1 };
}

const blank = () => ({ runSum: 0, runs: 0, steps: 0, energy: 0, zeroE: 0, bucket: [[0, 0], [0, 0], [0, 0], [0, 0]], stuck: 0, contacts: {}, deaths: {}, ages: [], nearShark: 0, preyWitness: 0, witnessed: 0 });
let win = blank();
const report = [];
const t0 = Date.now();

for (let step = 1; step <= STEPS; step++) {
  const items = lives.map((L) => ({
    prevView: L.tank.prevView, prevAct: L.tank.prevAct, currView: L.tank.currView,
    fb: ARM === "frozen" ? [0, 0] : L.tank.lastFb, s: L.tank.stateValue(), W: L.W,
  }));
  const eBefore = lives.map((L) => L.tank.fish.energy);
  const out = await brain.forward(items);
  for (let i = 0; i < N; i++) {
    const L = lives[i], tank = L.tank;
    if (ARM === "self_write") L.W = out[i].W;
    if (RESET && step % RESET === 0) L.W = brain.zeroW();
    const act = sampleAction(out[i].logits, rngs[i], TEMP);
    if (act === L.lastAct) L.run++;
    else {
      if (L.run) { win.runSum += L.run; win.runs++; }
      L.run = 1;
      L.lastAct = act;
    }
    tank.step(act);
    L.age++;
    win.steps++;
    const bk = win.bucket[Math.min(3, Math.floor(eBefore[i] / 25))];
    bk[0]++;
    for (const ev of tank.events) if (ev.type === "contact" && ev.gain > 0) bk[1]++;
    win.energy += tank.fish.energy;
    if (tank.fish.energy <= 0) win.zeroE++;
    for (const ev of tank.events) {
      if (ev.type === "contact") {
        const key = ev.sp + (ev.pain > 0 ? "-" : ev.gain > 0 ? "+" : "0");
        win.contacts[key] = (win.contacts[key] || 0) + 1;
      } else if (ev.type === "prey") {
        win.preyWitness++;
        if (Math.max(Math.abs(ev.r - tank.fish.r), Math.abs(ev.c - tank.fish.c)) <= 4) win.witnessed++;
      }
    }
    L.recent.push(tank.fish.r * 100 + tank.fish.c);
    if (L.recent.length > 40) L.recent.shift();
    if (L.recent.length === 40 && new Set(L.recent).size <= 4) win.stuck++;
    for (const e of tank.ents.values()) {
      if (e.sp !== "shark") continue;
      const dr = Math.max(0, e.r - tank.fish.r, tank.fish.r - (e.r + e.h - 1));
      const dc = Math.max(0, e.c - tank.fish.c, tank.fish.c - (e.c + e.w - 1));
      if (dr + dc === 1) win.nearShark++;
    }
    if (!tank.fish.alive) {
      win.deaths[tank.fish.cause] = (win.deaths[tank.fish.cause] || 0) + 1;
      win.ages.push(L.age);
      lives[i] = newLife(i, L.gen + 1);
    }
  }
  if (step % WIN === 0) {
    const beliefs = {};
    const oldest = lives.reduce((a, b) => (b.age > a.age ? b : a));
    for (const sp of probeSp) beliefs[sp] = +(await brain.probe(oldest.W, speciesKey(sp))).toFixed(2);
    const wNorm = Math.sqrt(oldest.W.reduce((a, x) => a + x * x, 0));
    const row = {
      step, perStep: +((Date.now() - t0) / step).toFixed(1),
      meanEnergy: +(win.energy / win.steps).toFixed(1), stuckFrac: +(win.stuck / win.steps).toFixed(3),
      meanStraightRun: +(win.runSum / Math.max(1, win.runs)).toFixed(2),
      zeroEnergyFrac: +(win.zeroE / win.steps).toFixed(3),
      per1k: Object.fromEntries(Object.entries(win.contacts).sort().map(([k, v]) => [k, +((1000 * v) / win.steps).toFixed(1)])),
      deaths: win.deaths, nearSharkPer1k: +((1000 * win.nearShark) / win.steps).toFixed(1), preyEvents: win.preyWitness, witnessed: win.witnessed,
      foodPer1kByEnergy: win.bucket.map(([n, f]) => (n ? +((1000 * f) / n).toFixed(1) : null)),
      stepsByEnergy: win.bucket.map(([n]) => n),
      readNorm: Object.fromEntries(["DOT", "WALL", "STAR", "krill", "baitkrill", "piranha", "lantern"].map((nm) => [
        nm, +brain.readNorm(oldest.W, { DOT: 9, WALL: 10, STAR: 12 }[nm] ?? speciesKey(nm)).toFixed(3)])),
      oldestAge: oldest.age, oldestWnorm: +wNorm.toFixed(3), beliefs,
    };
    report.push(row);
    console.log(JSON.stringify(row));
    win = blank();
  }
}
const out = arg("json", null);
if (out) writeFileSync(out, JSON.stringify({ arm: ARM, tanks: N, steps: STEPS, pop: POP, report }, null, 1));

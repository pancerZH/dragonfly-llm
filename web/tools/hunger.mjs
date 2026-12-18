// Directed probe over a life: does the fish still go for a pellet anywhere in view?
// For each memory age it reports P(first step toward a pellet) averaged over pellets in the front
// half and in the rear half of the view (relative to the heading), at energy 80 and 0, and the
// fish's belief about each learned species, plus P(bump into a lantern right ahead), alone and with a
// pellet behind it. Usage: node tools/hunger.mjs [--model dir] [--solid_lantern]
import * as ort from "onnxruntime-node";
import { Brain, softmax, sampleAction } from "../engine/brain.js";
import { Tank, populate, speciesKey } from "../engine/world.js";
import { SPECIES } from "../engine/species.js";
import { Rng } from "../engine/rng.js";
const MODEL_DIR = process.argv.includes("--model") ? process.argv[process.argv.indexOf("--model") + 1] : new URL("../model", import.meta.url).pathname;

const SOLID = process.argv.includes("--solid_lantern"); // test rule: the lantern blocks like a rock
if (SOLID) SPECIES.lantern.contact = "solid";
const AGES = [0, 150, 500, 1000, 1500, 2000, 3000];
const POP = { pellet: 6, krill: 5, lantern: 4, urchin: 2, puffer: 2, piranha: 2, goldkrill: 2, baitkrill: 2 };
const brain = await Brain.load(ort, MODEL_DIR);

// Fish at (10,10) arrived moving E; pellets at every cell of the given half of the 9x9 view.
async function halfScore(W, energy, rear) {
  const items = [], goods = [];
  for (let dr = -4; dr <= 4; dr++) {
    for (let dc = rear ? -4 : 1; dc <= (rear ? -1 : 4); dc++) {
      if (rear && dr === 0 && dc === -1) continue; // the cell it came from
      const t = new Tank({ width: 21, height: 21 });
      t.fish.r = 10;
      t.fish.c = 9;
      t.add("pellet", 10 + dr, 10 + dc);
      const prev = t.perceive();
      t.fish.c = 10;
      items.push({ prevView: prev, prevAct: 1, currView: t.perceive(), fb: [0, 0], s: energy / 100 - 0.5, W });
      goods.push([dr < 0 && 0, dc > 0 && 1, dr > 0 && 2, dc < 0 && 3].filter((x) => x !== false));
    }
  }
  const out = await brain.forward(items);
  const ps = out.map((o, i) => goods[i].reduce((a, d) => a + softmax(o.logits, 0.25)[d], 0));
  return (ps.reduce((a, b) => a + b, 0) / ps.length).toFixed(2);
}

// Fish arrived moving E with a lantern right ahead: P(bump into it), alone and with a pellet behind it.
async function lanternBump(W, energy) {
  const items = [];
  for (const pellet of [false, true]) {
    const t = new Tank({ width: 21, height: 21 });
    t.fish.r = 10;
    t.fish.c = 9;
    t.add("lantern", 10, 11);
    if (pellet) t.add("pellet", 10, 12);
    const prev = t.perceive();
    t.fish.c = 10;
    items.push({ prevView: prev, prevAct: 1, currView: t.perceive(), fb: [0, 0], s: energy / 100 - 0.5, W });
  }
  const out = await brain.forward(items);
  return out.map((o) => softmax(o.logits, 0.25)[1].toFixed(2)).join("/");
}

const rows = [];
for (const seed of [3, 4, 5, 6]) {
  const tank = new Tank({ seed });
  populate(tank, POP);
  const rng = new Rng(seed);
  let W = brain.zeroW(), bumps = 0;
  for (let age = 0; age <= AGES.at(-1); age++) {
    if (AGES.includes(age)) {
      const beliefs = {};
      for (const sp of ["krill", "goldkrill", "baitkrill", "puffer", "piranha", "lantern"]) beliefs[sp] = (await brain.belief(W, speciesKey(sp))).label;
      rows.push({ seed, age, front80: await halfScore(W, 80, false), front0: await halfScore(W, 0, false),
        rear80: await halfScore(W, 80, true), rear0: await halfScore(W, 0, true),
        bump80: await lanternBump(W, 80), bump0: await lanternBump(W, 0), bumps, beliefs });
      console.log(JSON.stringify(rows.at(-1)));
    }
    const [o] = await brain.forward([{ prevView: tank.prevView, prevAct: tank.prevAct, currView: tank.currView, fb: tank.lastFb, s: tank.stateValue(), W }]);
    W = o.W;
    tank.step(sampleAction(o.logits, rng, 1));
    bumps += tank.events.filter((e) => e.type === "contact" && e.sp === "lantern").length;
  }
}

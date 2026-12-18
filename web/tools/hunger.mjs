// Directed probe over a life: does the fish still go for a pellet anywhere in view?
// For each memory age it reports P(first step toward a pellet) averaged over pellets in the front
// half and in the rear half of the view (relative to the heading), at energy 80 and 0, and the
// fish's belief about each learned species. Usage: node tools/hunger.mjs [--forget_structure]
import * as ort from "onnxruntime-node";
import { Brain, softmax, chooseAction } from "../engine/brain.js";
import { Tank, populate, speciesKey } from "../engine/world.js";
import { Rng } from "../engine/rng.js";

const FORGET = process.argv.includes("--forget_structure");
const AGES = [0, 150, 500, 1500, 3000];
const POP = { pellet: 6, krill: 5, lantern: 4, urchin: 2, puffer: 2, piranha: 2, goldkrill: 2, baitkrill: 2 };
const brain = await Brain.load(ort, new URL("../model", import.meta.url).pathname);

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

const rows = [];
for (const seed of [3, 4, 5, 6]) {
  const tank = new Tank({ seed });
  populate(tank, POP);
  const rng = new Rng(seed);
  let W = brain.zeroW();
  for (let age = 0; age <= AGES.at(-1); age++) {
    if (AGES.includes(age)) {
      const beliefs = {};
      for (const sp of ["krill", "goldkrill", "baitkrill", "puffer", "piranha", "lantern"]) beliefs[sp] = (await brain.belief(W, speciesKey(sp))).label;
      rows.push({ seed, age, front80: await halfScore(W, 80, false), front0: await halfScore(W, 0, false),
        rear80: await halfScore(W, 80, true), rear0: await halfScore(W, 0, true), beliefs });
      console.log(JSON.stringify(rows.at(-1)));
    }
    const [o] = await brain.forward([{ prevView: tank.prevView, prevAct: tank.prevAct, currView: tank.currView, fb: tank.lastFb, s: tank.stateValue(), W }]);
    W = FORGET ? brain.forgetStructure(o.W) : o.W;
    tank.step(chooseAction(o.logits, tank.currView, rng, { wander: 0.1 }).act);
  }
}

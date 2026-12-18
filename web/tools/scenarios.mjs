// Gate 2: do innate predator behaviours survive multi-cell footprints?
// Compares a 1x1 `P` with a 3x2 shark (6 `P` cells) in hand-built tanks, W = 0.
import * as ort from "onnxruntime-node";
import { Brain, softmax } from "../engine/brain.js";
import { Tank } from "../engine/world.js";
const MODEL_DIR = process.argv.includes("--model") ? process.argv[process.argv.indexOf("--model") + 1] : new URL("../model", import.meta.url).pathname;

const brain = await Brain.load(ort, MODEL_DIR);
const S = [0.4, 0.0, -0.25, -0.35, -0.45];

// fish at (7,7) arrived from the south (prevAct N); returns P(action) at each state s.
async function probs(build, act) {
  const tank = new Tank({ width: 15, height: 15, seed: 1 });
  tank.fish.r = 8; tank.fish.c = 7;
  build(tank);
  const prev = tank.perceive();
  tank.fish.r = 7;
  const curr = tank.perceive();
  const items = S.map((s) => ({ prevView: prev, prevAct: 0, currView: curr, fb: [0, 0], s, W: brain.zeroW() }));
  const out = await brain.forward(items);
  return out.map((o) => +softmax(o.logits, 0.25)[act].toFixed(3));
}

const cases = {
  "lethal: P right next to fish (E)": [(t) => t.add("shark", 7, 8, [1, 1]), (t) => t.add("shark", 6, 8)],
  "tiger snatch: pellet E, P behind it": [
    (t) => { t.add("pellet", 7, 8); t.add("shark", 7, 9, [1, 1]); },
    (t) => { t.add("pellet", 7, 8); t.add("shark", 6, 9); },
  ],
  "pellet E, P two cells away (no snatch)": [
    (t) => { t.add("pellet", 7, 8); t.add("shark", 7, 11, [1, 1]); },
    (t) => { t.add("pellet", 7, 8); t.add("shark", 6, 11); },
  ],
};
console.log("states s =", S.join(", "), "| value = P(step E)");
for (const [name, [one, big]] of Object.entries(cases)) {
  console.log(name.padEnd(42), "1x1:", (await probs(one, 1)).join(" "), "| 3x2:", (await probs(big, 1)).join(" "));
}

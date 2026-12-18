// Dump a carried-W tank rollout (views, actions, JS logits) so scripts/check_web_parity.py can
// recompute every step in PyTorch.  Usage: node tools/parity.mjs <out.json>
import * as ort from "onnxruntime-node";
import { writeFileSync } from "node:fs";
import { Brain, sampleAction } from "../engine/brain.js";
import { Tank, populate, SPECIES_IDS } from "../engine/world.js";
import { Rng } from "../engine/rng.js";
const MODEL_DIR = process.argv.includes("--model") ? process.argv[process.argv.indexOf("--model") + 1] : new URL("../model", import.meta.url).pathname;

const brain = await Brain.load(ort, MODEL_DIR);
const tank = new Tank({ seed: 5 });
populate(tank, { pellet: 4, urchin: 3, shark: 1, krill: 4, goldkrill: 2, baitkrill: 2, puffer: 3, octopus: 1, piranha: 2, lantern: 4 });
const rng = new Rng(9);
let W = brain.zeroW();
const steps = [];
for (let t = 0; t < 120 && tank.fish.alive; t++) {
  const it = { prevView: tank.prevView, prevAct: tank.prevAct, currView: tank.currView, fb: tank.lastFb, s: tank.stateValue(), W };
  const [r] = await brain.forward([it]);
  steps.push({ prev: Array.from(it.prevView), act: it.prevAct, curr: Array.from(it.currView), fb: it.fb, s: it.s, logits: r.logits });
  W = r.W;
  tank.step(sampleAction(r.logits, rng));
}
const vecs = Object.fromEntries(Object.entries(brain.vecs).map(([k, v]) => [SPECIES_IDS.indexOf(k), Array.from(v)]));
writeFileSync(process.argv[2], JSON.stringify({ steps, vecs, W_final: Array.from(W) }));
console.log(`dumped ${steps.length} steps`);

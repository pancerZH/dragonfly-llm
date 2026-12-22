// Records the model's village for the page to play back without a model (engine/brain.js, ReplayBrain).
// Usage: node web/village/tools/record.mjs --url http://localhost:8010/api [--seed 1] [--days 12] [--out web/village/recording.json]
// Without --url the stand-in is recorded, for testing.

import fs from "node:fs";
import { HttpBrain, RecordingBrain, StandInBrain } from "../engine/brain.js";
import { DAY, World } from "../engine/world.js";

const arg = (name, def) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? def : process.argv[i + 1]; };
const url = arg("url"), seed = +arg("seed", 1), days = +arg("days", 12), out = arg("out", "web/village/recording.json");
const brain = new RecordingBrain(url ? await HttpBrain.connect(url) : new StandInBrain());
const world = new World({ seed, brain });
await world.init();
while (world.t < days * DAY) await world.tick();
fs.writeFileSync(out, JSON.stringify(brain.file(seed, world.t)));
const same = world.pairs.filter(([v, p]) => world.now[v][p].state === world.now[v][p].rule).length / world.pairs.length;
console.log(`${brain.info.name}: ${days} days, ${world.log.length} events, last evening ${Math.round(100 * same)}% as the rule, ${(fs.statSync(out).size / 1e6).toFixed(2)} MB in ${out}`);

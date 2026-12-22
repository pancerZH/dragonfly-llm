// Long headless run of the village, with the stand-in brain or the model: does its social life stay alive?
// Usage: node web/village/tools/soak.mjs [--days 160] [--seeds 4] [--noise 0.1] [--firsthand]
//        node web/village/tools/soak.mjs --url http://localhost:8010/api --seeds 1      (serve.py is running)
// Fails when, on any evening from day 20 on, trust or bad blood (wary + fear) covers under 10% or over 80% of the
// table, when a villager lives through more than 25 sentences a day (what the model's long tests cover), or when the
// brain's readings agree with the rule less than 85% of the time over all evenings.

import { HttpBrain, StandInBrain } from "../engine/brain.js";
import { STATES } from "../engine/rule.js";
import { DAY, World } from "../engine/world.js";

const arg = (name, def) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? def : +process.argv[i + 1]; };
const DAYS = arg("days", 160), SEEDS = arg("seeds", 4), noise = arg("noise", 0);
const url = process.argv.includes("--url") ? process.argv[process.argv.indexOf("--url") + 1] : null;
let failed = false;

for (let seed = 1; seed <= SEEDS; seed++) {
  const brain = url ? await HttpBrain.connect(url) : new StandInBrain({ noise });
  if (process.argv.includes("--firsthand")) brain.info.caps = { hearsay: false, witness: false };
  const w = new World({ seed, brain }), t0 = performance.now(), evenings = [], right = [], wrong = {};
  await w.init();
  for (let d = 1; d <= DAYS; d++) {
    for (let k = 0; k < DAY; k++) await w.tick();
    const n = Object.fromEntries(STATES.map((s) => [s, 0]));
    let hits = 0;
    for (const [v, p] of w.pairs) {
      const { state, rule } = w.now[v][p];
      n[state] += 1 / w.pairs.length;
      hits += state === rule;
      if (state !== rule) wrong[`${rule} read as ${state}`] = (wrong[`${rule} read as ${state}`] ?? 0) + 1;
    }
    right.push(hits / w.pairs.length);
    evenings.push(n);
  }
  const late = evenings.slice(Math.min(19, DAYS - 1)), range = (f) => [Math.min(...late.map(f)), Math.max(...late.map(f))].map((x) => Math.round(100 * x));
  const trust = range((n) => n.trust), bad = range((n) => n.wary + n.fear);
  const per = (f) => +(w.log.filter(f).length / DAYS / w.people.length).toFixed(2);
  const lived = Math.max(...w.people.map((p) => w.lived[p.id].length)) / DAYS;
  const agree = right.reduce((a, b) => a + b) / DAYS;
  const mix = (n) => STATES.map((s) => `${s} ${Math.round(100 * n[s])}%`).join("  ");
  const ok = trust[0] >= 10 && trust[1] <= 80 && bad[0] >= 10 && bad[1] <= 80 && lived <= 25 && agree >= 0.85;
  failed ||= !ok;
  console.log(`seed ${seed}: ${ok ? "ok  " : "FAIL"} trust ${trust.join("-")}%  bad blood ${bad.join("-")}%  agrees with rule ${(100 * agree).toFixed(1)}% (worst evening ${Math.round(100 * Math.min(...right))}%)  ${Math.round(performance.now() - t0)} ms`);
  console.log(`  day 1:   ${mix(evenings[0])}\n  day ${String(DAYS).padEnd(4)} ${mix(evenings.at(-1))}`);
  console.log(`  a day per villager: meetings ${2 * per((e) => e.type === "meet")}  deeds ${["kind", "cheat", "violent"].map((k) => `${k} ${per((e) => e.type === "deed" && e.kind === k)}`).join(" ")}`
    + `  told ${per((e) => e.type === "told")}  trades ${per((e) => e.type === "trade")}  bought ${per((e) => e.type === "trade" && e.answers[0].choice === " buy")}`
    + `  inn ${per((e) => e.type === "inn" && e.answers[0].choice === " rent")}  sentences (most) ${lived.toFixed(1)}`);
  const slips = Object.entries(wrong).sort((a, b) => b[1] - a[1]).slice(0, 5);
  if (slips.length) console.log("  departures from the rule, evenings x pairs: " + slips.map(([k, n]) => `${k} ${n}`).join("  "));
  const from = (id) => w.pairs.filter(([, p]) => p === id).map(([v]) => w.now[v][id].state);
  console.log("  seen as: " + w.people.map((p) => `${p.id}/${p.temper} ${STATES.map((s) => from(p.id).filter((x) => x === s).length).join(":")}`).join("  "));
}
process.exit(failed ? 1 : 0);

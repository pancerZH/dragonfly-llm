// Who remembers and decides for the villagers. Both brains answer the same calls:
//   info                                   {name, standin, caps: {hearsay, witness}}
//   reset(npcs)                            empty memories
//   observe([{npc, text, drives, mark}])   each NPC lives one sentence (every npc at most once per call)
//   choose([{npc, text, options, drives}]) -> [[probability per option]]
//   stances([[npc, person]])               -> [{state, calm: [greet, avoid, flee], afraid: [...], kept: [six numbers]}]
//   forget(npc, person?), swap(a, b)       the player's hand in their memories
// `mark` says in game terms what the sentence means. Only the stand-in looks at it; the model gets the text alone.

import { STATES, keptOf, stanceOf } from "./rule.js";

// The LLM behind dragonfly/npc/serve.py.
export class HttpBrain {
  static async connect(url = "/api") {
    const b = new HttpBrain();
    b.url = url;
    b.info = await b.call("info");
    return b;
  }

  async call(name, body = {}) {
    const r = await fetch(`${this.url}/${name}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`${name}: ${r.status} ${await r.text()}`);
    return r.json();
  }

  reset(npcs) { return this.call("reset", { npcs }); }
  observe(items) { return this.call("observe", { items: items.map(({ npc, text, drives }) => ({ npc, text, drives })) }); }
  choose(items) { return this.call("choose", { items: items.map(({ npc, text, options, drives }) => ({ npc, text, options, drives })) }); }
  stances(pairs) { return this.call("stances", { pairs }); }
  forget(npc, person = null) { return this.call("forget", { npc, person }); }
  swap(a, b) { return this.call("swap", { a, b }); }
}

const CALM = { trust: [0.96, 0.03, 0.01], stranger: [0.94, 0.05, 0.01], wary: [0.04, 0.93, 0.03], fear: [0.01, 0.05, 0.94] };

// No model: keeps the acts themselves and answers by the rule. For building the world and testing the page.
// `noise` is the share of readings that come out wrong, each one stable until something new happens between the two.
export class StandInBrain {
  constructor({ noise = 0, lag = 0 } = {}) {
    this.noise = noise;
    this.lag = lag;
    this.info = { name: "规则替身", standin: true, caps: { hearsay: true, witness: true } };
  }

  once(items) { if (new Set(items.map((i) => i.npc)).size < items.length) throw new Error("an npc comes at most once per call"); }
  async wait() { if (this.lag) await new Promise((r) => setTimeout(r, this.lag)); }
  async reset(npcs) { this.mem = Object.fromEntries(npcs.map((n) => [n, {}])); }

  async observe(items) {
    this.once(items);
    await this.wait();
    for (const { npc, mark } of items) if (mark) (this.mem[npc][mark.about] ??= []).push(mark.act);
  }

  state(npc, person) {
    const acts = this.mem[npc][person], s = stanceOf(acts);
    if (!this.noise || !acts) return s;
    let h = 2166136261;
    for (const c of `${npc}|${person}|${acts.length}`) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
    h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d) >>> 0;
    return h / 2 ** 32 < this.noise ? { trust: "stranger", stranger: "trust", wary: "fear", fear: "wary" }[s] : s;
  }

  async choose(items) {
    this.once(items);
    await this.wait();
    return items.map(({ npc, options, drives, mark }) => {
      const [hunger, fatigue, fear] = drives;
      if (options.length === 3) {
        const s = this.state(npc, mark.about);
        return s === "stranger" && fear > 0 ? [0.03, 0.94, 0.03] : CALM[s];
      }
      const welcome = mark && ["trust", "stranger"].includes(this.state(npc, mark.about));
      const yes = options[0] === " buy" ? hunger > 0 && welcome : options[0] === " rent" ? fatigue > 0 : welcome;
      return yes ? [0.95, 0.05] : [0.05, 0.95];
    });
  }

  async stances(pairs) {
    await this.wait();
    return pairs.map(([npc, person]) => {
      const state = this.state(npc, person);
      return { state, calm: CALM[state], afraid: state === "stranger" ? [0.02, 0.95, 0.03] : CALM[state], kept: keptOf(this.mem[npc][person]) };
    });
  }

  async forget(npc, person = null) {
    if (person === null) this.mem[npc] = {};
    else delete this.mem[npc][person];
  }

  async swap(a, b) { [this.mem[a], this.mem[b]] = [this.mem[b], this.mem[a]]; }
}

// A recording is the seed of the world and every answer a brain gave it, in order: with the same answers the same
// village happens again, so nothing else has to be stored. The world gets the rounded answers while it is recorded.
const round = (a, k) => a.map((x) => Math.round(x * k) / k);
const pack = (s) => [STATES.indexOf(s.state), ...round(s.calm, 100), ...round(s.afraid, 100), ...round(s.kept, 100)];
const unpack = (a) => ({ state: STATES[a[0]], calm: a.slice(1, 4), afraid: a.slice(4, 7), kept: a.slice(7) });

export class RecordingBrain {
  constructor(brain) {
    this.brain = brain;
    this.info = brain.info;
    this.answers = [];
  }

  reset(npcs) { return this.brain.reset(npcs); }
  observe(items) { return this.brain.observe(items); }

  async choose(items) {
    const got = (await this.brain.choose(items)).map((p) => round(p, 1000));
    this.answers.push(got);
    return got;
  }

  async stances(pairs) {
    const got = (await this.brain.stances(pairs)).map(pack);
    this.answers.push(got);
    return got.map(unpack);
  }

  file(seed, ticks) { return { name: this.info.name, caps: this.info.caps, seed, ticks, answers: this.answers }; }
}

export class ReplayBrain {
  constructor(file) {
    this.file = file;
    this.next = 0;
    this.info = { name: file.name, standin: false, recorded: true, caps: file.caps };
  }

  async reset() { this.next = 0; }
  async observe() {}
  async choose() { return this.file.answers[this.next++]; }
  async stances() { return this.file.answers[this.next++].map(unpack); }
}

// The village: twelve people who walk, meet, trade, do things to each other and talk. Game rules decide the walking,
// the schedule, the drives and who does which deed; the brain (brain.js) decides what everybody remembers, what they
// make of each other, and what they do when they meet, are offered food or a bed. No drawing here; runs in Node too.

import { Rng } from "../../engine/rng.js";
import { BUILDINGS, H, SPOTS, STALLS, W, around, placeAt, reachable, stepTo } from "./map.js";
import { stanceOf } from "./rule.js";
import { ASKS, DEEDS, DISTRACT, FOODS, INN, KINDS, MEET, NEUTRAL, OPTIONS, PLACE, TOLD, TRADE, fill } from "./text.js";

export const DAY = 180; // ticks from 6:00 to midnight; the night is skipped
const MARKET = [10, 52], EVENING = 112, BEDTIME = 160;
const READ_EVERY = 45; // ticks between readings of the whole table
const SIGHT = 4; // tiles within which a deed is witnessed

export const PEOPLE = [
  { id: "Anna", trade: "面包师", home: "bakery", temper: "warm", stall: 0, sells: "bread" },
  { id: "Bruno", trade: "铁匠", home: "smithy", temper: "hot" },
  { id: "Clara", trade: "医师", home: "clara", temper: "warm" },
  { id: "Dante", trade: "商贩", home: "dante", temper: "sly", stall: 1, sells: "apples" },
  { id: "Elsa", trade: "牧羊人", home: "elsa", temper: "plain" },
  { id: "Felix", trade: "渔夫", home: "felix", temper: "plain", stall: 2, sells: "fish" },
  { id: "Gina", trade: "农妇", home: "farm", temper: "warm", stall: 3, sells: "eggs" },
  { id: "Hugo", trade: "樵夫", home: "hugo", temper: "hot" },
  { id: "Iris", trade: "裁缝", home: "iris", temper: "plain" },
  { id: "Jonas", trade: "磨坊主", home: "mill", temper: "sly" },
  { id: "Lena", trade: "敲钟人", home: "church", temper: "plain" },
  { id: "Otto", trade: "酒馆老板", home: "tavern", temper: "plain" },
];

// The visitor: you, by name. Not a villager; they remember you and talk about you like anyone else.
export const GUEST = "Leo";
const zhName = (id) => (id === GUEST ? "你" : id), tidy = (zh) => zh.replace(/ ?你 ?/g, "你");

// Chance that a meeting makes someone of this temper do something to the other, before the stances count.
export const TEMPER = {
  warm: { zh: "热心", kind: 0.42, cheat: 0, violent: 0 },
  plain: { zh: "普通", kind: 0.16, cheat: 0.05, violent: 0.02 },
  sly: { zh: "狡猾", kind: 0.1, cheat: 0.5, violent: 0.01 },
  hot: { zh: "暴躁", kind: 0.12, cheat: 0.02, violent: 0.42 },
};
// ... times what the doer makes of the other,
const TOWARD = {
  trust: { kind: 1.4, cheat: 0.4, violent: 0.2 }, stranger: { kind: 1, cheat: 1, violent: 1 },
  wary: { kind: 0.3, cheat: 1, violent: 1.4 }, fear: { kind: 0.1, cheat: 0.5, violent: 0.5 },
};
// ... times how the other took the meeting: whoever keeps away is hard to cheat or hit.
const TAKEN = {
  " greet": { kind: 1, cheat: 1, violent: 1 }, " avoid": { kind: 0.6, cheat: 0.15, violent: 0.5 }, " flee": { kind: 0.35, cheat: 0, violent: 0 },
};
const REST_FEAR = -0.6;
const FEED = { kind: -0.25 };

const clamp = (v) => Math.max(-1, Math.min(1, v));
const far = (a, b) => Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));

export class World {
  constructor({ seed = 1, brain }) {
    this.rng = new Rng(seed);
    this.brain = brain;
    this.t = 0;
    this.people = PEOPLE.map((p) => ({ ...p }));
    this.by = Object.fromEntries(this.people.map((p) => [p.id, p]));
    this.pairs = this.people.flatMap((v) => this.people.filter((p) => p !== v).map((p) => [v.id, p.id]));
    this.all = [...this.pairs, ...this.people.map((v) => [v.id, GUEST])]; // `pairs` and what they make of you
    this.acts = {}; // viewer -> person -> what the viewer lived, saw or heard of them: the rule's side of the table
    this.now = {}; // viewer -> person -> the brain's latest reading
    this.history = {}; // viewer -> person -> readings that changed, each with the event behind it
    for (const [v, p] of this.all) {
      (this.acts[v] ??= {})[p] = [];
      (this.now[v] ??= {})[p] = null;
      (this.history[v] ??= {})[p] = [];
    }
    this.log = []; // events, oldest first; `id` is the index
    this.lived = Object.fromEntries(this.people.map((p) => [p.id, []])); // sentences: [{t, text, zh, ev}]
    this.inbox = [];
    this.cool = new Map(); // pair -> tick from which they may meet again
    this.toldOf = new Map(); // "speaker|listener|person" -> tick
  }

  async init() {
    await this.brain.reset(this.people.map((p) => p.id));
    for (const p of this.people) {
      Object.assign(p, { hunger: 0, fatigue: 0, fear: REST_FEAR, inn: false, nextMeet: 0 });
      this.wake(p);
    }
    await this.read(this.all);
  }

  get day() { return Math.floor(this.t / DAY); }
  get tod() { return this.t % DAY; }

  // -- one tick ----------------------------------------------------------------------------------------------
  async tick() {
    this.t++;
    if (this.tod === 0) for (const p of this.people) this.wake(p);
    for (const p of this.people) this.move(p);
    const asks = [], asked = new Set(); // nobody faces two situations at once
    for (const some of [this.meetings, this.offers, this.beds]) {
      for (const a of some.call(this, asked)) {
        asks.push(a);
        for (const q of a.ask) asked.add(q.npc);
      }
    }
    if (asks.length) {
      const people = asks.flatMap((a) => a.ask);
      const answers = await this.brain.choose(people.map((q) => ({ ...q, drives: this.drives(q.npc) })));
      let i = 0;
      for (const a of asks) {
        a.then(...a.ask.map((q) => {
          const p = answers[i++], best = p.indexOf(Math.max(...p));
          return { choice: q.options[best], p: p[best], state: this.now[q.npc][q.mark?.about]?.state };
        }));
      }
    }
    this.background();
    await this.deliver();
    if (this.t % READ_EVERY === 0) await this.read(this.all);
  }

  drives(id) {
    const p = this.by[id];
    return [p.hunger, p.fatigue, p.fear];
  }

  emit(type, fields) {
    const ev = { id: this.log.length, t: this.t, type, ...fields };
    this.log.push(ev);
    return ev;
  }

  // -- walking and the day ------------------------------------------------------------------------------------
  wake(p) {
    const [x, y] = BUILDINGS[p.home].door, bed = p.inn && this.spot(p, SPOTS.tavern); // lodgers come out into the tavern yard
    Object.assign(p, {
      x: bed ? bed.x : x, y: bed ? bed.y : y, dir: "down", goal: null, stay: 0, busy: null, busyUntil: 0, inside: false, inn: false, asked: false, shopped: false,
      hunger: clamp(0.1 + 0.3 * this.rng.gauss()), fatigue: -0.8 + 0.1 * this.rng.next(),
      effort: 0.002 + 0.0065 * this.rng.next(), // a light day or a hard one: by bedtime about half are tired
    });
    p.px = p.x; p.py = p.y;
  }

  move(p) {
    p.px = p.x; p.py = p.y;
    p.hunger = clamp(p.hunger + 0.009);
    p.fatigue = clamp(p.fatigue + p.effort);
    p.fear += (REST_FEAR - p.fear) * 0.03;
    if (p.inside) return;
    if (p.busy && this.t >= p.busyUntil) p.busy = null;
    if (p.busy === "chat") return;
    if (!p.goal || (this.arrived(p) && p.stay-- <= 0) || (p.goal.until && this.t >= p.goal.until)) this.plan(p);
    for (let k = 0; k < (p.busy === "flee" ? 2 : 1); k++) this.walk(p);
    if (p.goal.bed && this.arrived(p)) p.inside = true;
    if (this.arrived(p) && p.goal.eat && p.hunger > -0.5) p.hunger = clamp(p.hunger - 0.08);
  }

  arrived(p) { return p.x === p.goal.x && p.y === p.goal.y; }

  walk(p) {
    const [x, y] = stepTo(p.x, p.y, p.goal.x, p.goal.y);
    this.face(p, { x, y });
    p.x = x; p.y = y;
  }

  face(p, q) {
    const dx = q.x - p.x, dy = q.y - p.y;
    if (dx || dy) p.dir = Math.abs(dx) >= Math.abs(dy) ? (dx > 0 ? "right" : "left") : dy > 0 ? "down" : "up";
  }

  spot(p, spots) { // a free one if there is one
    const taken = new Set(this.people.filter((q) => q !== p && q.goal).map((q) => `${q.goal.x},${q.goal.y}`));
    const free = spots.filter(([x, y]) => !taken.has(`${x},${y}`));
    const [x, y] = this.rng.pick(free.length ? free : spots);
    return { x, y };
  }

  // Where to next. A schedule with some chance in it; whom to visit depends on what the visitor makes of them.
  plan(p) {
    const r = this.rng.next(), tod = this.tod, home = BUILDINGS[p.home].door;
    const go = (spots, stay, extra = {}) => { p.goal = { ...this.spot(p, spots), ...extra }; p.stay = stay + this.rng.int(stay); };
    p.goal = null;
    if (tod >= BEDTIME) return go([home], 0, { bed: true });
    if (p.stall !== undefined && tod >= MARKET[0] - 6 && tod < MARKET[1]) {
      return go([STALLS[p.stall].seller], MARKET[1] - tod, { until: this.t + MARKET[1] - tod, stall: true });
    }
    if (tod < MARKET[0]) return go(around(home), 4);
    if (tod < MARKET[1]) {
      const sellers = this.people.filter((q) => q.stall !== undefined);
      if (!p.shopped && r < 0.6) return go(STALLS[this.rng.pick(sellers).stall].front, 3, { shop: true });
      return go(r < 0.85 ? SPOTS.square : around(home), 7);
    }
    if (tod < EVENING) {
      if (r < 0.4) return go(around(home), 10);
      if (r < 0.7) {
        const hosts = this.people.filter((q) => q !== p && !["wary", "fear"].includes(this.now[p.id][q.id]?.state));
        if (hosts.length) return go(around(BUILDINGS[this.rng.pick(hosts).home].door), 6);
      }
      return go(r < 0.85 ? SPOTS.square : SPOTS.river, 8);
    }
    return go(r < 0.75 ? SPOTS.tavern : around(home), 12, { eat: true });
  }

  flee(p, from) {
    let best = null, bd = -1;
    for (let k = 0; k < 24; k++) {
      const x = p.x + this.rng.int(21) - 10, y = p.y + this.rng.int(21) - 10;
      const d = reachable(x, y) ? Math.hypot(x - from.x, y - from.y) : -1;
      if (d > bd) { bd = d; best = { x, y }; }
    }
    if (best) Object.assign(p, { goal: { ...best, until: this.t + 9 }, stay: 0, busy: "flee", busyUntil: this.t + 9 });
  }

  leave(p) { p.goal = null; p.busy = null; }

  // -- situations put to the brain: {ask: [question, ...], then(answer, ...)} ----------------------------------
  free(p) { return !p.inside && !p.busy && !p.goal?.stall; }

  meetings() {
    const out = [], used = new Set();
    const ready = (p) => this.free(p) && !used.has(p) && p.nextMeet <= this.t;
    for (const a of this.rng.shuffle([...this.people])) {
      if (!ready(a)) continue;
      const near = this.people.filter((b) => b !== a && ready(b) && far(a, b) <= 2 && (this.cool.get(key(a, b)) ?? 0) <= this.t);
      if (!near.length) continue;
      const b = near.reduce((m, q) => (far(a, q) < far(a, m) ? q : m));
      used.add(a); used.add(b);
      this.cool.set(key(a, b), this.t + 60);
      for (const p of [a, b]) p.nextMeet = this.t + 14 + this.rng.int(10);
      const lines = placeAt(b.x, b.y) === "tavern" ? MEET.tavern : MEET.comes;
      out.push({ ask: [this.about(a, b, MEET.runs_into), this.about(b, a, lines)], then: (ra, rb) => this.met(a, b, ra, rb) });
    }
    return out;
  }

  about(me, other, lines) {
    return { npc: me.id, text: " " + fill(this.rng.pick(lines), { n: other.id }), options: OPTIONS.meet, mark: { about: other.id } };
  }

  met(a, b, ra, rb) {
    this.emit("meet", { who: [a.id, b.id], answers: [ra, rb] });
    this.face(a, b); this.face(b, a);
    const deed = this.act(a, b, ra, rb) || this.act(b, a, rb, ra);
    const all = [[a, b, ra], [b, a, rb]];
    if (deed?.kind === "violent") return this.flee(deed.to, deed.from);
    if (ra.choice === " greet" && rb.choice === " greet") {
      for (const [p] of all) { p.busy = "chat"; p.busyUntil = this.t + 8; }
      if (!deed) this.gossip(...(this.rng.next() < 0.5 ? [a, b] : [b, a]));
      return;
    }
    for (const [p, q, r] of all) {
      if (r.choice === " flee") { p.fear = clamp(p.fear + 0.4); this.flee(p, q); } else if (r.choice === " avoid") this.leave(p);
    }
  }

  // Does `from` do something to `to`? By temper, by what `from` makes of `to`, and by how `to` took the meeting.
  act(from, to, mine, theirs) {
    let r = this.rng.next();
    for (const k of KINDS) {
      const p = TEMPER[from.temper][k] * TOWARD[mine.state ?? "stranger"][k] * TAKEN[theirs.choice][k] * (mine.choice === " flee" ? 0 : 1);
      if (r < p) return this.deed(from, to, k);
      r -= p;
    }
    return null;
  }

  deed(from, to, kind, at = placeAt(to.x, to.y)) {
    const d = this.rng.pick(DEEDS[kind].filter((x) => !x.at || x.at === at)), place = PLACE[at];
    const v = { n: from.id, m: to.id };
    const ev = this.emit("deed", { who: [from.id, to.id], kind, zh: tidy(`${place?.zh ?? ""}${zhName(from.id)} ${fill(d.zh, v)}`) });
    this.live(to, ` ${place?.en ?? ""}${from.id} ${d.en}.`, ev.zh, ev, from.id, kind);
    if (kind === "violent") to.fear = clamp(to.fear + 1.2);
    to.hunger = clamp(to.hunger + (FEED[kind] ?? 0));
    if (this.brain.info.caps.witness) {
      ev.seenBy = this.people.filter((p) => p !== from && p !== to && !p.inside && far(p, to) <= SIGHT).map((p) => p.id);
      for (const id of ev.seenBy) {
        this.live(this.by[id], ` You see ${from.id} ${fill(d.see, v)}.`, `看见${ev.zh}`, ev, from.id, "^" + kind);
        if (kind === "violent") this.by[id].fear = clamp(this.by[id].fear + 0.4);
      }
    }
    return { kind, from, to };
  }

  // The speaker passes on what it makes of someone (the brain's reading, not the log), so mistakes spread too.
  gossip(from, to) {
    if (!this.brain.info.caps.hearsay || this.rng.next() > (placeAt(to.x, to.y) === "tavern" ? 0.9 : 0.5)) return;
    const w = { trust: 1, wary: 2, fear: 3 };
    const topics = [...this.people, { id: GUEST }].filter((p) => p !== from && p !== to && w[this.now[from.id][p.id].state]
      && this.t - (this.toldOf.get(`${from.id}|${to.id}|${p.id}`) ?? -1e9) > 3 * DAY);
    if (!topics.length) return;
    let r = this.rng.next() * topics.reduce((s, p) => s + w[this.now[from.id][p.id].state], 0);
    const p = topics.find((q) => (r -= w[this.now[from.id][q.id].state]) < 0) ?? topics[0];
    const kind = { trust: "kind", wary: "cheat", fear: "violent" }[this.now[from.id][p.id].state];
    this.toldOf.set(`${from.id}|${to.id}|${p.id}`, this.t);
    this.tell(from.id, to, p.id, kind);
  }

  tell(from, to, about, kind) {
    const ev = this.emit("told", { who: [from, to.id], about, kind, zh: tidy(fill(TOLD[kind].zh, { n: zhName(about), t: zhName(from) })) });
    this.live(to, " " + fill(TOLD[kind].en, { n: about, t: from }), ev.zh, ev, about, "~" + kind);
    return ev;
  }

  // -- your hand in it, between two ticks ---------------------------------------------------------------------
  async guestDeed(id, kind) {
    const d = this.deed({ id: GUEST }, this.by[id], kind);
    await this.deliver();
    return d;
  }

  async guestTells(id, about, kind) {
    this.tell(GUEST, this.by[id], about, kind);
    await this.deliver();
  }

  async guestAsks(id, what) { // "meet", or one of ASKS
    const to = this.by[id], ask = ASKS[what], text = " " + fill(ask ? ask.en : MEET.comes[0], { n: GUEST }), options = ask ? ask.options : OPTIONS.meet;
    const [p] = await this.brain.choose([{ npc: id, text, options, drives: this.drives(id), mark: { about: GUEST } }]);
    const best = p.indexOf(Math.max(...p)), r = { choice: options[best], p: p[best], state: this.now[id][GUEST].state };
    const zh = ask ? `${id} ${ask.zh[best]}` : `${id} 看见你，${{ " greet": "打了招呼", " avoid": "躲开了", " flee": "吓跑了" }[r.choice]}`;
    this.emit("asked", { who: [id, GUEST], what, answers: [r], text, zh });
    if (r.choice === " flee") to.fear = clamp(to.fear + 0.4);
  }

  async forget(id, person = null) {
    await this.brain.forget(id, person);
    const lost = this.all.filter(([v, p]) => v === id && (person === null || p === person));
    for (const [, p] of lost) this.acts[id][p] = [];
    await this.changed(lost, person === null ? `${id} 把所有人都忘了` : `${id} 忘了 ${zhName(person)}`, [id, person]);
  }

  async swap(a, b) {
    await this.brain.swap(a, b);
    const [x, y] = [this.acts[a], this.acts[b]], of = (acts, self) => Object.fromEntries([...this.people.map((p) => p.id), GUEST].filter((p) => p !== self).map((p) => [p, acts[p] ?? []]));
    this.acts[a] = of(y, a); // what b kept of a is now a's picture of itself, which nobody asks for
    this.acts[b] = of(x, b);
    await this.changed(this.all.filter(([v]) => v === a || v === b), `${a} 和 ${b} 互换了记忆`, [a, b]);
  }

  async changed(pairs, zh, who) {
    const ev = this.emit("memory", { who, zh: tidy(zh) });
    await this.read(pairs, pairs.map(() => ev.id));
  }

  offers(asked) {
    const out = [];
    for (const s of this.people) {
      if (!s.goal?.stall || !this.arrived(s)) continue;
      const c = this.people.find((p) => !asked.has(p.id) && p.goal?.shop && !p.shopped && !p.busy && this.arrived(p) && STALLS[s.stall].front.some(([x, y]) => x === p.x && y === p.y));
      if (!c) continue;
      c.shopped = true;
      const text = " " + fill(this.rng.pick(TRADE), { n: s.id, f: s.sells });
      out.push({ ask: [{ npc: c.id, text, options: OPTIONS.buy, mark: { about: s.id } }], then: (r) => this.traded(s, c, r) });
    }
    return out;
  }

  traded(s, c, r) {
    this.face(c, s);
    const buys = r.choice === " buy";
    this.emit("trade", { who: [c.id, s.id], answers: [r], zh: `${c.id} ${buys ? "买了" : "没买"} ${s.id} 的${FOODS[s.sells]}` });
    if (!buys) return;
    c.hunger = -0.9;
    if (s.temper === "sly" && this.rng.next() < 0.4) this.deed(s, c, "cheat", "stall");
  }

  beds(asked) {
    if (this.tod !== BEDTIME - 2) return [];
    return this.people.filter((p) => !asked.has(p.id) && this.free(p) && p.home !== "tavern" && placeAt(p.x, p.y) === "tavern").map((p) => ({
      ask: [{ npc: p.id, text: " " + this.rng.pick(INN), options: OPTIONS.inn }],
      then: (r) => {
        p.inn = r.choice === " rent";
        this.emit("inn", { who: [p.id], answers: [r], zh: `${p.id} ${p.inn ? "在酒馆住下了" : "回家睡觉"}` });
        if (p.inn) { p.goal = { x: BUILDINGS.tavern.door[0], y: BUILDINGS.tavern.door[1], bed: true }; p.stay = 99; }
      },
    }));
  }

  // -- what is lived ------------------------------------------------------------------------------------------
  live(p, text, zh, ev = null, about = null, act = null) {
    this.inbox.push({ npc: p.id, text, zh, ev, mark: about && { about, act } });
  }

  background() { // small sentences in which nothing happens to anybody
    for (const p of this.people) {
      if (p.inside || this.rng.next() > 0.03) continue;
      const near = this.people.filter((q) => q !== p && !q.inside && far(p, q) <= 8);
      const s = near.length && this.rng.next() < 0.5 ? this.rng.pick(NEUTRAL) : null, n = s && this.rng.pick(near).id;
      const d = s ?? this.rng.pick(DISTRACT);
      this.live(p, " " + fill(d.en, { n }), fill(d.zh, { n }));
    }
  }

  async deliver() { // one sentence per villager at a time, and the pair is read again after each that means something
    while (this.inbox.length) {
      const first = new Map();
      for (const m of this.inbox) if (!first.has(m.npc)) first.set(m.npc, m);
      const now = [...first.values()];
      this.inbox = this.inbox.filter((m) => first.get(m.npc) !== m);
      await this.brain.observe(now.map((m) => ({ ...m, drives: this.drives(m.npc) })));
      for (const m of now) {
        this.lived[m.npc].push({ t: this.t, text: m.text.trim(), zh: m.zh, ev: m.ev?.id ?? null });
        if (m.mark) this.acts[m.npc][m.mark.about].push(m.mark.act);
      }
      const told = now.filter((m) => m.mark);
      if (told.length) await this.read(told.map((m) => [m.npc, m.mark.about]), told.map((m) => m.ev.id));
    }
  }

  async read(pairs, evs = null) {
    const got = await this.brain.stances(pairs);
    pairs.forEach(([v, p], i) => {
      const r = { t: this.t, ...got[i], rule: stanceOf(this.acts[v][p]), ev: evs ? evs[i] : null }, last = this.now[v][p];
      this.now[v][p] = r;
      if (!last || evs || last.state !== r.state) this.history[v][p].push(r);
    });
  }

  // The table as it stood at tick t.
  tableAt(t) {
    return Object.fromEntries(Object.entries(this.history).map(([v, row]) => [v, Object.fromEntries(Object.entries(row).map(([p, h]) => {
      let i = h.length - 1;
      while (i > 0 && h[i].t > t) i--;
      return [p, h[i]];
    }))]));
  }
}

const key = (a, b) => (a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`);
export { H, W };

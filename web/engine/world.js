// Tank rules and the sensor layer that turns a world of differently sized things into the
// fish's fixed 9x9 ego-centric grid. One tick = one fish move; every other creature moves at
// most one cell per tick so each (o_{t-1}, a_{t-1}, o_t) pair stays physically coherent.

import { Rng } from "./rng.js";
import { SPECIES, TOK } from "./species.js";

export const VIEW = 9;
export const HALF = 4;
export const DELTAS = [[-1, 0], [0, 1], [1, 0], [0, -1]]; // N, E, S, W (row, col)
export const NOVEL_KEY = 1000; // view keys >= NOVEL_KEY are novel species (key - NOVEL_KEY = species index)

export const SPECIES_IDS = Object.keys(SPECIES);
const SPECIES_INDEX = Object.fromEntries(SPECIES_IDS.map((id, i) => [id, i]));

export class Tank {
  // `mortal`: energy 0 kills (eval-world rule). Default: hunger and bites only drain energy, so an idle
  // fish at 0 just becomes desperate; only the innate lethal contact (shark) ends a life early.
  constructor({ width = 40, height = 22, seed = 1, eMax = 100, energy0 = 70, stepCost = 1.0, mortal = false, feeder = true } = {}) {
    this.mortal = mortal;
    this.w = width;
    this.h = height;
    this.rng = new Rng(seed);
    this.eMax = eMax;
    this.stepCost = stepCost;
    this.occ = new Int32Array(width * height).fill(-1); // cell -> entity id
    this.ents = new Map(); // id -> {id, sp, r, c, w, h}
    this.nextId = 0;
    this.respawns = []; // {sp, at}
    this.t = 0;
    this.events = []; // per-tick log for UI / stats
    const fr = Math.floor(height / 2), fc = Math.floor(width / 2);
    this.fish = { r: fr, c: fc, pr: fr, pc: fc, energy: energy0, alive: true, cause: "" };
    this.feeder = feeder;
    this.prevAct = null;
    this.lastFb = [0, 0];
    this.prevView = null;
    this.currView = null;
  }

  // ---------- occupancy ----------
  inside(r, c) {
    return r >= 0 && r < this.h && c >= 0 && c < this.w;
  }

  entityAt(r, c) {
    if (!this.inside(r, c)) return null;
    const id = this.occ[r * this.w + c];
    return id < 0 ? null : this.ents.get(id);
  }

  footprintFree(r, c, w, h, selfId = -1, allowFish = false) {
    for (let dr = 0; dr < h; dr++) {
      for (let dc = 0; dc < w; dc++) {
        const rr = r + dr, cc = c + dc;
        if (!this.inside(rr, cc)) return false;
        const id = this.occ[rr * this.w + cc];
        if (id >= 0 && id !== selfId) return false;
        if (!allowFish && rr === this.fish.r && cc === this.fish.c) return false;
      }
    }
    return true;
  }

  _mark(e, val) {
    for (let dr = 0; dr < e.h; dr++) for (let dc = 0; dc < e.w; dc++) this.occ[(e.r + dr) * this.w + e.c + dc] = val;
  }

  add(spId, r, c, size = null) {
    const sp = SPECIES[spId];
    const [w, h] = size || sp.size;
    if (!this.footprintFree(r, c, w, h)) return null;
    const e = { id: this.nextId++, sp: spId, r, c, w, h, pr: r, pc: c, born: this.t };
    this.ents.set(e.id, e);
    this._mark(e, e.id);
    return e;
  }

  remove(e) {
    this._mark(e, -1);
    this.ents.delete(e.id);
  }

  moveEntity(e, r, c) {
    this._mark(e, -1);
    e.r = r;
    e.c = c;
    this._mark(e, e.id);
  }

  // Place a species somewhere free, at Chebyshev distance >= minCheb from the fish (default: out of view).
  spawn(spId, minCheb = HALF + 1, size = null) {
    const [w, h] = size || SPECIES[spId].size;
    for (let tries = 0; tries < 200; tries++) {
      const r = this.rng.int(this.h - h + 1);
      const c = this.rng.int(this.w - w + 1);
      const d = Math.max(
        Math.max(0, r - this.fish.r, this.fish.r - (r + h - 1)),
        Math.max(0, c - this.fish.c, this.fish.c - (c + w - 1)),
      );
      if (d < minCheb) continue;
      const e = this.add(spId, r, c, size);
      if (e) return e;
    }
    return null;
  }

  count(spId) {
    let n = 0;
    for (const e of this.ents.values()) if (e.sp === spId) n++;
    return n;
  }

  // ---------- sensor layer ----------
  // Every cell of an entity's footprint shows the same key; out-of-tank cells read as wall.
  perceive() {
    const v = new Int32Array(VIEW * VIEW);
    for (let i = 0; i < VIEW; i++) {
      for (let j = 0; j < VIEW; j++) {
        const r = this.fish.r - HALF + i, c = this.fish.c - HALF + j;
        let key = TOK.DOT;
        if (!this.inside(r, c)) key = TOK.WALL;
        else {
          const e = this.entityAt(r, c);
          if (e) key = speciesKey(this.look(e));
        }
        v[i * VIEW + j] = key;
      }
    }
    v[HALF * VIEW + HALF] = TOK.SELF;
    return v;
  }

  stateValue() {
    return Math.min(1, Math.max(0, this.fish.energy / this.eMax)) - 0.5;
  }

  begin() {
    this.currView = this.perceive();
    this.prevView = this.currView.slice();
  }

  // ---------- save / load ----------
  toJSON() {
    const { w, h, eMax, stepCost, mortal, feeder, nextId, respawns, t, fish, prevAct, lastFb } = this;
    const ents = [...this.ents.values()].map(({ id, sp, r, c, w, h }) => ({ id, sp, r, c, w, h }));
    return { w, h, rng: this.rng.s, eMax, stepCost, mortal, feeder, nextId, respawns, t, fish, prevAct, lastFb, ents };
  }

  static fromJSON(o) {
    const tank = new Tank({ width: o.w, height: o.h, eMax: o.eMax, stepCost: o.stepCost, mortal: o.mortal, feeder: o.feeder });
    tank.rng.s = o.rng >>> 0;
    Object.assign(tank, { nextId: o.nextId, respawns: o.respawns, t: o.t, fish: o.fish, prevAct: o.prevAct, lastFb: o.lastFb });
    for (const e of o.ents) {
      const ent = { ...e, pr: e.r, pc: e.c, born: 0 };
      tank.ents.set(ent.id, ent);
      tank._mark(ent, ent.id);
    }
    tank.fish.pr = tank.fish.r;
    tank.fish.pc = tank.fish.c;
    tank.begin();
    return tank;
  }

  // ---------- one tick ----------
  step(act) {
    if (!this.fish.alive) return;
    this.events = [];
    for (const e of this.ents.values()) { e.pr = e.r; e.pc = e.c; }
    this.fish.pr = this.fish.r;
    this.fish.pc = this.fish.c;
    this.prevView = this.currView;
    this.prevAct = act;
    this.t++;
    const [dr, dc] = DELTAS[act];
    const nr = this.fish.r + dr, nc = this.fish.c + dc;
    let gain = 0, pain = 0, cause = "starve";
    const moveFish = () => { this.fish.r = nr; this.fish.c = nc; };

    if (this.inside(nr, nc)) {
      const e = this.entityAt(nr, nc);
      if (!e) moveFish();
      else {
        const sp = SPECIES[e.sp];
        const look = this.look(e);
        switch (sp.contact) {
          case "eat":
            this.remove(e);
            moveFish();
            gain = sp.gain;
            if (e.sp !== "pellet" || this.feeder) this.respawns.push({ sp: e.sp, at: this.t + 1 });
            break;
          case "sting":
            moveFish();
            pain = sp.pain;
            cause = e.sp;
            break;
          case "bite":
            pain = sp.pain;
            cause = e.sp;
            break;
          case "gamble":
            this.remove(e);
            moveFish();
            if (this.rng.next() < sp.pGood) gain = sp.gain;
            else { pain = sp.pain; cause = e.sp; }
            this.respawns.push({ sp: e.sp, at: this.t + 1 });
            break;
          case "mood":
            if (this.isFriendly(sp)) {
              gain = sp.gain;
              this.relocate(e);
            } else {
              pain = sp.pain;
              cause = e.sp;
            }
            break;
          case "lethal":
            this.fish.alive = false;
            this.fish.cause = e.sp;
            break;
        }
        this.events.push({ type: "contact", sp: e.sp, look, gain, pain, r: nr, c: nc });
      }
    }
    if (!this.fish.alive) return;

    this.worldDynamics();

    this.fish.energy = Math.min(this.eMax, this.fish.energy - this.stepCost + gain - pain);
    if (!this.mortal) this.fish.energy = Math.max(0, this.fish.energy);
    else if (this.fish.energy <= 0) {
      this.fish.alive = false;
      this.fish.cause = pain > 0 ? cause : "starve";
    }
    this.lastFb = [Math.min(1, Math.max(0, gain / this.eMax)), Math.min(1, Math.max(0, pain / this.eMax))];
    this.currView = this.perceive();
  }

  // The species the fish sees for an entity (a moody creature looks different while hostile).
  look(e) {
    const sp = SPECIES[e.sp];
    return sp.angryLook && !this.isFriendly(sp) ? sp.angryLook : e.sp;
  }

  isFriendly(sp) {
    return Math.floor(this.t / sp.period) % 2 === 0;
  }

  relocate(e) {
    this.remove(e);
    this.respawns.push({ sp: e.sp, at: this.t + 1, size: [e.w, e.h] });
  }

  worldDynamics() {
    for (const e of [...this.ents.values()]) {
      if (!this.ents.has(e.id)) continue;
      const sp = SPECIES[e.sp];
      if (!sp.roam) continue;
      const hunter = sp.flees && this.nearest(e, sp.flees, 2);
      if (hunter) {
        if (this.rng.next() < 0.35) this.stepBy(e, (d) => -this.gap(d, hunter, true));
        continue;
      }
      const prey = sp.hunts && this.nearest(e, sp.hunts, sp.sight);
      if (prey) {
        if (this.rng.next() < sp.chase && !this.tryPrey(e, prey)) this.stepBy(e, (d) => this.gap(d, prey, true));
        continue;
      }
      if (this.rng.next() < sp.roam) this.wander(e, sp);
    }
    const due = this.respawns.filter((x) => x.at <= this.t);
    this.respawns = this.respawns.filter((x) => x.at > this.t);
    for (const x of due) if (!this.spawn(x.sp, HALF + 1, x.size)) this.respawns.push({ ...x, at: this.t + 5 });
  }

  // Cells between two footprints (0 = overlapping, 1 = touching), Chebyshev or Manhattan.
  gap(a, b, manhattan = false) {
    const dr = Math.max(0, a.r - (b.r + b.h - 1), b.r - (a.r + a.h - 1));
    const dc = Math.max(0, a.c - (b.c + b.w - 1), b.c - (a.c + a.w - 1));
    return manhattan ? dr + dc : Math.max(dr, dc);
  }

  nearest(e, species, range) {
    let best = null, bd = range + 1;
    for (const o of this.ents.values()) {
      if (o === e || !species.includes(o.sp)) continue;
      const d = this.gap(e, o);
      if (d < bd) { best = o; bd = d; }
    }
    return best;
  }

  // Move one free cell in the direction that minimises cost(footprint after the move), if it helps.
  stepBy(e, cost) {
    const here = cost(e);
    let best = null, bc = here;
    for (const di of this.rng.shuffle([0, 1, 2, 3])) {
      const [dr, dc] = DELTAS[di];
      const n = { r: e.r + dr, c: e.c + dc, w: e.w, h: e.h };
      if (!this.footprintFree(n.r, n.c, e.w, e.h, e.id)) continue;
      const k = cost(n);
      if (k < bc) { best = n; bc = k; }
    }
    if (best) this.moveEntity(e, best.r, best.c);
  }

  // Drift one cell, keeping the current heading with chance `cruise`.
  wander(e, sp) {
    const dirs = this.rng.shuffle([0, 1, 2, 3]);
    if (e.dir !== undefined && this.rng.next() < (sp.cruise || 0)) dirs.unshift(e.dir);
    for (const di of dirs) {
      const [dr, dc] = DELTAS[di];
      if (this.footprintFree(e.r + dr, e.c + dc, e.w, e.h, e.id)) {
        this.moveEntity(e, e.r + dr, e.c + dc);
        e.dir = di;
        return;
      }
    }
  }

  // A predator next to its victim swims onto it in one move and the victim vanishes: the native
  // 2-frame predation the fish learns from by watching. Only if the victim is all it would touch.
  tryPrey(e, victim) {
    if (this.gap(e, victim, true) !== 1) return false;
    for (const [dr, dc] of DELTAS) {
      const r = e.r + dr, c = e.c + dc;
      let ok = true, hit = false;
      for (let i = 0; i < e.h && ok; i++) {
        for (let j = 0; j < e.w && ok; j++) {
          if (!this.inside(r + i, c + j) || (r + i === this.fish.r && c + j === this.fish.c)) ok = false;
          const o = this.entityAt(r + i, c + j);
          if (o === victim) hit = true;
          else if (o && o !== e) ok = false;
        }
      }
      if (!ok || !hit) continue;
      this.remove(victim);
      this.moveEntity(e, r, c);
      this.respawns.push({ sp: victim.sp, at: this.t + 30, size: [victim.w, victim.h] });
      this.events.push({ type: "prey", sp: e.sp, victim: victim.sp, r: victim.r, c: victim.c });
      return true;
    }
    return false;
  }
}

export function speciesKey(spId) {
  const sp = SPECIES[spId];
  return sp.token !== undefined ? sp.token : NOVEL_KEY + SPECIES_INDEX[spId];
}

export function keySpecies(key) {
  return SPECIES_IDS[key - NOVEL_KEY];
}

// Default starter tank: rocks of mixed sizes plus one of each population.
export function populate(tank, counts) {
  const rocks = [[3, 2], [2, 2], [1, 3], [4, 1], [2, 1], [1, 1]];
  for (const size of rocks) tank.spawn("rock", 2, size);
  for (const [sp, n] of Object.entries(counts)) for (let i = 0; i < n; i++) tank.spawn(sp, 2);
  tank.begin();
}

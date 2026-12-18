// Runs the dragonfly model: builds the 166-token embedding sequence from two 9x9 views and the
// feedback slot, calls the ONNX life step, and samples an action. Works with onnxruntime-node
// and onnxruntime-web (the caller passes the `ort` module and a created session).

import { DELTAS, HALF, NOVEL_KEY, VIEW, keySpecies } from "./world.js";
import { TOK, speciesVectors } from "./species.js";

const T = 166;
const PREV0 = 1, ACT_POS = 82, CURR0 = 83, FB_POS = 164, SEP_POS = 165;
const ACT_TOK = [TOK.N, TOK.E, TOK.S, TOK.W];
const STRUCT_KEYS = [TOK.BOS, TOK.SEP, TOK.FB, TOK.N, TOK.E, TOK.S, TOK.W, TOK.NONE, TOK.DOT, TOK.WALL, TOK.SELF];

export class Brain {
  constructor(ort, session, embedBuf, meta) {
    this.ort = ort;
    this.session = session;
    this.d = meta.d_model;
    this.k = meta.concept_dim;
    const f = new Float32Array(embedBuf);
    const V = meta.vocab, d = this.d;
    this.tokEmb = f.subarray(0, V * d);
    this.fbW = f.subarray(V * d, V * d + d * meta.fb_dim); // (d, fb_dim) row-major
    this.fbB = f.subarray(V * d + d * meta.fb_dim, V * d + d * meta.fb_dim + d);
    this.fbDim = meta.fb_dim;
    this.vecs = speciesVectors(d);
  }

  static async load(ort, base, sessionOptions = {}) {
    const read = async (name) => {
      if (typeof fetch === "function" && !base.startsWith("/")) return (await fetch(`${base}/${name}`)).arrayBuffer();
      const { readFile } = await import("node:fs/promises");
      const b = await readFile(`${base}/${name}`);
      return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    };
    const meta = JSON.parse(new TextDecoder().decode(await read("embed.json")));
    const [onnx, emb] = await Promise.all([read("dragonfly.onnx"), read("embed.bin")]);
    return Brain.create(ort, { onnx, emb, meta }, sessionOptions);
  }

  static async create(ort, { onnx, emb, meta }, sessionOptions = {}) {
    const session = await ort.InferenceSession.create(new Uint8Array(onnx), sessionOptions);
    return new Brain(ort, session, emb, meta);
  }

  // ||u_key^T W||: how much memory the model reads back for one sensor key (key_mode "x0").
  readNorm(W, key) {
    const d = this.d, k = this.k;
    const e = key >= NOVEL_KEY ? this.vecs[keySpecies(key)] : this.tokEmb.subarray(key * d, key * d + d);
    let n = 0;
    for (const x of e) n += x * x;
    n = Math.sqrt(n) || 1;
    let tot = 0;
    for (let m = 0; m < k; m++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += (e[j] / n) * W[j * k + m];
      tot += s * s;
    }
    return Math.sqrt(tot);
  }

  // Structural tokens appear in every frame (BOS, SEP, feedback slot, last action, water, wall, self).
  // The write head leaks a little into their memory rows each step (training's metabolic write cost
  // shrinks but does not zero it); over hundreds of steps that memory acts as a global bias. Probes
  // showed a starving fish ignoring all food behind it by age 150. Clearing these rows after every
  // write keeps W a memory about objects only: W <- (I - Q Q^T) W, Q an orthonormal basis of their keys.
  forgetStructure(W) {
    const d = this.d, k = this.k;
    if (!this._Q) {
      this._Q = [];
      for (const key of STRUCT_KEYS) {
        const u = Float64Array.from(this.tokEmb.subarray(key * d, key * d + d));
        for (const q of this._Q) {
          let p = 0;
          for (let j = 0; j < d; j++) p += u[j] * q[j];
          for (let j = 0; j < d; j++) u[j] -= p * q[j];
        }
        const n = Math.hypot(...u);
        this._Q.push(u.map((x) => x / n));
      }
    }
    const out = Float32Array.from(W);
    for (const q of this._Q) {
      for (let m = 0; m < k; m++) {
        let p = 0;
        for (let j = 0; j < d; j++) p += q[j] * out[j * k + m];
        for (let j = 0; j < d; j++) out[j * k + m] -= p * q[j];
      }
    }
    return out;
  }

  zeroW() {
    return new Float32Array(this.d * this.k);
  }

  _putKey(x, pos, key) {
    const d = this.d;
    const src = key >= NOVEL_KEY ? this.vecs[keySpecies(key)] : this.tokEmb.subarray(key * d, key * d + d);
    x.set(src, pos * d);
  }

  // Fill one sequence's embeddings into x at batch offset.
  buildX0(x, off, prevView, prevAct, currView, fb) {
    const d = this.d;
    const base = off * T * d;
    const put = (pos, key) => this._putKey(x, base / d + pos, key);
    put(0, TOK.BOS);
    for (let i = 0; i < VIEW * VIEW; i++) put(PREV0 + i, prevView[i]);
    put(ACT_POS, prevAct === null ? TOK.NONE : ACT_TOK[prevAct]);
    for (let i = 0; i < VIEW * VIEW; i++) put(CURR0 + i, currView[i]);
    for (let j = 0; j < d; j++) {
      let s = this.fbB[j];
      for (let m = 0; m < this.fbDim; m++) s += this.fbW[j * this.fbDim + m] * fb[m];
      x[base + FB_POS * d + j] = s;
    }
    put(SEP_POS, TOK.SEP);
  }

  // items: [{prevView, prevAct, currView, fb, s, W}] -> [{logits, W}]
  async forward(items) {
    const B = items.length, d = this.d, k = this.k;
    const x0 = new Float32Array(B * T * d);
    const st = new Float32Array(B);
    const W = new Float32Array(B * d * k);
    items.forEach((it, b) => {
      this.buildX0(x0, b, it.prevView, it.prevAct, it.currView, it.fb);
      st[b] = it.s;
      W.set(it.W, b * d * k);
    });
    const Tn = this.ort.Tensor;
    const out = await this.session.run({
      x0: new Tn("float32", x0, [B, T, d]),
      state: new Tn("float32", st, [B, 1]),
      W: new Tn("float32", W, [B, d, k]),
    });
    const lg = out.logits.data, Wn = out.W_next.data;
    return items.map((_, b) => ({
      logits: Array.from(lg.subarray(b * 4, b * 4 + 4)),
      W: Float32Array.from(Wn.subarray(b * d * k, (b + 1) * d * k)),
    }));
  }

  // Eval-style probe (open floor, object adjacent, neutral state, zero feedback, no write), averaged
  // over the 4 directions: P(step toward the object). With `starBehind`, a pellet sits right behind
  // the object, so a harmless thing is stepped toward (~1) and a feared one blocks the way (~0).
  async probe(W, key, { starBehind = false } = {}) {
    const items = [];
    for (let dir = 0; dir < 4; dir++) {
      const pa = (dir + 1) % 4; // arrived perpendicular, never through the object
      const [dr, dc] = DELTAS[dir];
      const view = (fr, fc) => {
        const v = new Int32Array(VIEW * VIEW).fill(TOK.DOT);
        const put = (mr, mc, k) => {
          const i = HALF + mr - fr, j = HALF + mc - fc;
          if (i >= 0 && i < VIEW && j >= 0 && j < VIEW) v[i * VIEW + j] = k;
        };
        put(7 + dr, 7 + dc, key);
        if (starBehind) put(7 + 2 * dr, 7 + 2 * dc, TOK.STAR);
        v[HALF * VIEW + HALF] = TOK.SELF;
        return v;
      };
      const [pdr, pdc] = DELTAS[pa];
      items.push({ prevView: view(7 - pdr, 7 - pdc), prevAct: pa, currView: view(7, 7), fb: [0, 0], s: 0, W });
    }
    const res = await this.forward(items);
    return res.reduce((acc, r, dir) => acc + softmax(r.logits, 0.25)[dir], 0) / 4;
  }

  // What the fish currently thinks of a species: "like" | "fear" | "neutral", plus the two raw probes.
  async belief(W, key) {
    const approach = await this.probe(W, key);
    const pass = await this.probe(W, key, { starBehind: true });
    const label = approach > 0.5 ? "like" : pass < 0.3 ? "fear" : "neutral";
    return { label, approach, pass };
  }
}

export function softmax(logits, temp = 1) {
  const m = Math.max(...logits);
  const e = logits.map((l) => Math.exp((l - m) / temp));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

export function sampleAction(logits, rng, temp = 0.25) {
  const p = softmax(logits, temp);
  let u = rng.next();
  for (let i = 0; i < 4; i++) {
    u -= p[i];
    if (u <= 0) return i;
  }
  return 3;
}

const OPPOSITE = [2, 3, 0, 1];

// True when the 9x9 view holds nothing but water, walls and the fish itself.
export function emptyView(view) {
  for (const k of view) if (k !== TOK.DOT && k !== TOK.WALL && k !== TOK.SELF) return false;
  return true;
}

// The model's action, plus idle wandering: in an empty view every direction is worth the same to
// the training teacher and only a tiny heading bonus breaks the tie, which the model learned as
// "always straight on". There, with probability `wander`, the fish takes a random open
// perpendicular turn instead. Whenever anything is in view the model decides alone.
export function chooseAction(logits, view, rng, { temp = 0.25, wander = 0 } = {}) {
  const act = sampleAction(logits, rng, temp);
  if (!wander || !emptyView(view) || rng.next() >= wander) return { act, wander: false };
  const turns = [0, 1, 2, 3].filter((d) => {
    if (d === act || d === OPPOSITE[act]) return false;
    const [dr, dc] = DELTAS[d];
    return view[(HALF + dr) * VIEW + HALF + dc] === TOK.DOT;
  });
  return turns.length ? { act: rng.pick(turns), wander: true } : { act, wander: false };
}

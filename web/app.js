// Cyber tank: idle loop, economy, save/load, UI wiring.

import * as ort from "./vendor/ort.min.mjs";
import { Brain, sampleAction } from "./engine/brain.js";
import { Tank, populate, speciesKey, SPECIES_IDS } from "./engine/world.js";
import { SPECIES } from "./engine/species.js";
import { Rng } from "./engine/rng.js";
import { Renderer } from "./render.js";
import { spriteCanvas, checkSprites } from "./sprites.js";

const SAVE_KEY = "dragonfly-tank-v1";
const MODEL_VER = "starter-v10b-k8-s0";
const TICK_MS = { 1: 500, 2: 250, 4: 125 };
// Soak tests (tools/soak.mjs) keep the model healthy over 6000 steps of carried memory; a fish lives that
// long (about 50 minutes at 1x) and then hatches a successor with empty memory.
const LIFESPAN = 6000;
// The model's probabilities are calibrated (e.g. ~12% side turns in open water), so sample them as is.
const TEMP = 1;
const OFFLINE_CAP_S = 8 * 3600;

// Shop: price, cap in tank. Order = unlock order in the list.
const SHOP = [
  { sp: "krill", price: 15, cap: 8 },
  { sp: "lantern", price: 25, cap: 8 },
  { sp: "urchin", price: 20, cap: 6 },
  { sp: "rock", price: 10, cap: 14 },
  { sp: "puffer", price: 45, cap: 5 },
  { sp: "piranha", price: 90, cap: 3 },
  { sp: "goldkrill", price: 120, cap: 4 },
  { sp: "baitkrill", price: 100, cap: 4 },
  { sp: "octopus", price: 220, cap: 1 },
  { sp: "shark", price: 400, cap: 1 },
];
const FEEDER_PRICE = 300;
const STARTER = { pellet: 6, krill: 5, lantern: 4, urchin: 2, puffer: 2 }; // also used by tools/soak.mjs --game
const MAX_PELLETS = 6;

const $ = (id) => document.getElementById(id);
let brain, tank, renderer, W, rng;
let st; // persistent game state besides the tank
let speed = 1, paused = false, fishEye = false;
// Tween clock: when the fish last moved and the recent gap between moves. Set at the move itself, not
// when tick() returns (it may still run a belief probe), or sprites jump ahead and snap back. A move
// tweens over 80% of the gap so it ends before the next one starts despite timer jitter.
let lastStep = performance.now(), stepGap = TICK_MS[1];
let beliefQueue = [];

function newState() {
  return { coins: 30, gen: 1, age: 0, learned: {}, seen: {}, beliefs: {}, earned: 0, playMs: 0, savedAt: Date.now(), rate: 0, history: [] };
}

function newTank(seed) {
  const t = new Tank({ seed, feeder: false });
  populate(t, STARTER);
  return t;
}

function save() {
  const Wb = btoa(String.fromCharCode(...new Uint8Array(W.buffer)));
  st.savedAt = Date.now();
  st.rate = st.playMs > 60000 ? st.earned / (st.playMs / 1000) : st.rate;
  localStorage.setItem(SAVE_KEY, JSON.stringify({ v: 1, model: MODEL_VER, st, tank: tank.toJSON(), W: Wb, rng: rng.s }));
}

function load() {
  try {
    const o = JSON.parse(localStorage.getItem(SAVE_KEY) || "null");
    if (!o) return false;
    st = o.st;
    tank = Tank.fromJSON(o.tank);
    if (o.model === MODEL_VER) {
      const bytes = Uint8Array.from(atob(o.W), (ch) => ch.charCodeAt(0));
      W = new Float32Array(bytes.buffer);
    } else {
      // A new model cannot read the old one's memory: keep the tank, coins and family, clear W.
      W = brain.zeroW();
      toast("小鱼换了新大脑");
    }
    rng = new Rng(o.rng);
    const away = Math.min(OFFLINE_CAP_S, (Date.now() - st.savedAt) / 1000);
    const gain = Math.floor(away * (st.rate || 0) * 0.3);
    if (away > 120 && gain > 0) {
      st.coins += gain;
      toast(`离线 ${fmtDur(away)} · +${gain}`);
    }
    return true;
  } catch (e) {
    console.warn("save ignored", e);
    return false;
  }
}

function fmtDur(s) {
  return s >= 3600 ? `${(s / 3600).toFixed(1)} 小时` : `${Math.round(s / 60)} 分钟`;
}

function toast(msg) {
  const el = document.createElement("div");
  el.className = "toast px";
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function addCoins(n) {
  st.coins += n;
  st.earned += n;
}

// ---------- the life loop ----------
async function tick() {
  const it = { prevView: tank.prevView, prevAct: tank.prevAct, currView: tank.currView, fb: tank.lastFb, s: tank.stateValue(), W };
  const [out] = await brain.forward([it]);
  W = out.W;
  tank.step(sampleAction(out.logits, rng, TEMP));
  const now = performance.now();
  stepGap = 0.7 * stepGap + 0.3 * Math.min(1.5 * TICK_MS[speed], Math.max(TICK_MS[speed], now - lastStep));
  lastStep = now;
  st.age++;
  for (const ev of tank.events) onEvent(ev);
  if (!tank.fish.alive) newLife(tank.fish.cause === "shark" ? "被鲨鱼吃掉了" : "离开了");
  else if (st.age >= LIFESPAN) newLife("寿终正寝");
  if (st.age % 25 === 0 && !beliefQueue.length) beliefQueue = presentSpecies().filter((sp) => st.seen[sp]);
  if (beliefQueue.length && st.age % 3 === 0) await refreshBelief(beliefQueue.shift());
}

function onEvent(ev) {
  if (ev.type === "contact") {
    st.seen[ev.look] = true;
    if (ev.gain > 0) {
      addCoins(Math.round(ev.gain / 4));
      renderer.addEffect({ kind: "text", text: `+${ev.gain}`, color: "#7dff8a", r: ev.r, c: ev.c });
    } else if (ev.pain > 0) {
      renderer.addEffect({ kind: "text", text: `-${ev.pain}`, color: "#ff4a5a", r: ev.r, c: ev.c });
      renderer.addEffect({ kind: "burst", color: "#ff4a5a", r: ev.r, c: ev.c, life: 600 });
    }
    beliefQueue.unshift(ev.look);
  } else if (ev.type === "prey") {
    renderer.addEffect({ kind: "burst", color: "#ffe14f", r: ev.r, c: ev.c, life: 700 });
    const dr = Math.abs(ev.r - tank.fish.r), dc = Math.abs(ev.c - tank.fish.c);
    if (Math.max(dr, dc) <= 4) {
      st.seen[ev.sp] = true;
      st.seen[ev.victim] = true;
      beliefQueue.unshift(ev.sp);
      renderer.think(ev.sp, "alert");
    }
  }
}

async function refreshBelief(sp) {
  if (!sp || SPECIES[sp].token !== undefined) return;
  const b = await brain.belief(W, speciesKey(sp));
  const prev = st.beliefs[sp];
  st.beliefs[sp] = b.label;
  if (b.label !== "neutral" && b.label !== prev) renderer.think(sp, b.label === "like" ? "heart" : "danger");
  if (b.label !== "neutral" && !st.learned[sp]) {
    st.learned[sp] = b.label;
    addCoins(40);
    renderer.addEffect({ kind: "text", text: "+40", color: "#ffe14f", r: tank.fish.r - 1, c: tank.fish.c, life: 1600 });
  }
}

function newLife(why) {
  const old = st.gen;
  const learned = Object.keys(st.learned).length;
  toast(`第 ${old} 代小鱼${why}`);
  addCoins(Math.floor(st.age / 50) + 30 * learned);
  st.history = [{ gen: old, age: st.age, learned, why }, ...(st.history || [])].slice(0, 12);
  renderer.addEffect({ kind: "burst", color: "#3ef0ff", r: tank.fish.r, c: tank.fish.c, life: 1500 });
  st.gen++;
  st.age = 0;
  st.learned = {};
  st.beliefs = {};
  st.seen = {};
  W = brain.zeroW();
  const f = tank.fish;
  f.alive = true;
  f.energy = 70;
  f.cause = "";
  tank.prevAct = null;
  tank.lastFb = [0, 0];
  tank.begin();
}

function presentSpecies() {
  return [...new Set([...tank.ents.values()].flatMap((e) => [e.sp, SPECIES[e.sp].angryLook ?? []].flat()))];
}

async function loop() {
  for (;;) {
    const t0 = performance.now();
    if (!paused && tank) {
      await tick();
      st.playMs += TICK_MS[speed];
    }
    const spent = performance.now() - t0;
    await new Promise((r) => setTimeout(r, Math.max(0, TICK_MS[speed] - spent)));
  }
}

function frame(now) {
  renderer.draw(now, (now - lastStep) / (0.8 * stepGap), { fishEye, view: tank.currView, octoFriendly: tank.isFriendly(SPECIES.octopus) });
  if (Math.floor(now / 250) !== frame.k) {
    frame.k = Math.floor(now / 250);
    updateHud();
  }
  requestAnimationFrame(frame);
}

// ---------- UI ----------
function updateHud() {
  const e = tank.fish.energy;
  $("energy-fill").style.width = `${e}%`;
  $("energy-fill").className = e < 25 ? "low" : "";
  $("coins").textContent = st.coins;
  $("gen").textContent = st.gen;
  $("life-fill").style.width = `${(100 * st.age) / LIFESPAN}%`;
  const learned = Object.keys(st.learned).length;
  const line = (g, age, n, now) => `<div class="${now ? "now" : ""}">第 ${g} 代 · ${age} 步 · ${n} 种${now ? " ◀" : ""}</div>`;
  const hist = line(st.gen, st.age, learned, true) + (st.history || []).map((h) => line(h.gen, h.age, h.learned)).join("");
  if (hist !== updateHud.hist) {
    updateHud.hist = hist;
    $("history").innerHTML = hist;
  }
  renderShop();
}

// Draw every <canvas data-ico="sprite"> under `root` (species icons, marks, UI icons).
function paintIcons(root) {
  for (const cv of root.querySelectorAll("canvas[data-ico]")) {
    const name = cv.dataset.ico;
    const g = cv.getContext("2d");
    if (name === "rock") {
      cv.width = cv.height = 16;
      g.fillStyle = "#5b6275";
      g.fillRect(2, 5, 12, 9);
      g.fillStyle = "#7d859a";
      g.fillRect(3, 5, 10, 2);
      continue;
    }
    const src = spriteCanvas(name);
    cv.width = src.width;
    cv.height = src.height;
    g.drawImage(src, 0, 0);
  }
}

// What the fish thinks of a species, as a mark: innate knowledge, or what it learned this life.
const INNATE_MARK = { urchin: "danger", shark: "danger", pellet: "heart" };
const LEARNED_MARK = { like: "heart", fear: "danger", neutral: "meh", unseen: "qmark" };
function markOf(sp) {
  if (SPECIES[sp].token !== undefined) return INNATE_MARK[sp] || null;
  return LEARNED_MARK[st.seen[sp] ? st.beliefs[sp] || "neutral" : "unseen"];
}

function renderShop() {
  const counts = {};
  for (const e of tank.ents.values()) counts[e.sp] = (counts[e.sp] || 0) + 1;
  const ico = (name, cls = "") => (name ? `<canvas data-ico="${name}" class="${cls}"></canvas>` : "");
  const rows = SHOP.map(({ sp, price, cap }) => {
    const n = counts[sp] || 0;
    const angry = SPECIES[sp].angryLook;
    const marks = angry ? ico(sp, "mini") + ico(markOf(sp)) + ico(angry, "mini") + ico(markOf(angry)) : ico(markOf(sp));
    const dis = st.coins < price || n >= cap ? "disabled" : "";
    return `<div class="row">${ico(sp, "ico")}<div class="nm">${SPECIES[sp].name}<small>×${n}</small></div>
      <span class="marks">${marks}</span>
      <button data-buy="${sp}" ${dis}>${ico("coin")}${price}</button>
      <button class="rm" data-rm="${sp}" ${n ? "" : "disabled"}>−</button></div>`;
  });
  const feeder = `<div class="row">${ico("pellet", "ico")}<div class="nm">自动喂食器</div><span></span>
    ${tank.feeder ? `<span class="marks">${ico("check")}</span>` : `<button data-buy-feeder ${st.coins < FEEDER_PRICE ? "disabled" : ""}>${ico("coin")}${FEEDER_PRICE}</button>`}<span></span></div>`;
  const html = rows.join("") + feeder;
  if (html !== renderShop.last) {
    renderShop.last = html;
    $("shop").innerHTML = html;
    paintIcons($("shop"));
  }
}

function bindUi() {
  $("shop").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    if (b.dataset.buy) {
      const item = SHOP.find((x) => x.sp === b.dataset.buy);
      if (st.coins < item.price) return;
      const size = item.sp === "rock" ? rng.pick([[1, 1], [2, 1], [1, 2], [2, 2], [3, 1]]) : null;
      if (tank.spawn(item.sp, 2, size)) st.coins -= item.price;
      else toast("没有空位了");
    } else if (b.dataset.rm) {
      const e = [...tank.ents.values()].reverse().find((x) => x.sp === b.dataset.rm);
      if (e) tank.remove(e);
    } else if ("buyFeeder" in b.dataset && st.coins >= FEEDER_PRICE) {
      st.coins -= FEEDER_PRICE;
      tank.feeder = true;
    }
    renderShop.last = null;
    updateHud();
  });
  $("tank").addEventListener("click", (ev) => {
    const rect = ev.target.getBoundingClientRect(), cv = ev.target;
    const cell = renderer.cellAt(((ev.clientX - rect.left) / rect.width) * cv.width, ((ev.clientY - rect.top) / rect.height) * cv.height);
    if (!cell) return;
    const [r, c] = cell;
    if (tank.count("pellet") >= MAX_PELLETS) return toast(`最多 ${MAX_PELLETS} 粒饲料`);
    if ((r === tank.fish.r && c === tank.fish.c) || !tank.add("pellet", r, c)) return;
    renderer.addEffect({ kind: "drop", r, c, life: 500 });
  });
  for (const s of [1, 2, 4]) {
    $(`sp${s}`).addEventListener("click", () => {
      speed = s;
      document.querySelectorAll(".speed button").forEach((x) => x.classList.toggle("on", x.id === `sp${s}`));
    });
  }
  $("pause").addEventListener("click", () => {
    paused = !paused;
    $("pause").textContent = paused ? "▶" : "❚❚";
    $("pause").title = paused ? "继续" : "暂停";
  });
  $("eyebtn").addEventListener("click", () => {
    fishEye = !fishEye;
    $("eyebtn").classList.toggle("on", fishEye);
  });
  $("reset").addEventListener("click", () => {
    if (!confirm("清空存档，重新开一缸？")) return;
    localStorage.removeItem(SAVE_KEY);
    location.reload();
  });
  addEventListener("pagehide", save);
  document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && save());
  setInterval(save, 15000);
}

// ---------- boot ----------
async function fetchWithProgress(url, label, onp) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get("content-length") || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onp(label, got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out.buffer;
}

async function createBrain(parts) {
  ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
  // Decide before the first session: ORT reads env.wasm.proxy once, so it cannot be switched on after
  // a failed WebGPU attempt ("worker not ready").
  const wantGpu = new URLSearchParams(location.search).get("cpu") === null && "gpu" in navigator
    && (await navigator.gpu.requestAdapter().catch(() => null)) !== null;
  if (wantGpu) {
    try {
      const b = await Brain.create(ort, parts, { executionProviders: ["webgpu"] });
      await b.forward([{ prevView: new Int32Array(81).fill(9), prevAct: null, currView: new Int32Array(81).fill(9), fb: [0, 0], s: 0, W: b.zeroW() }]);
      return [b, "WebGPU"];
    } catch (e) {
      console.warn("WebGPU unavailable, using WASM on the main thread", e);
      return [await Brain.create(ort, parts, { executionProviders: ["wasm"] }), "WASM"];
    }
  }
  // Run WASM inference in a worker so it never blocks drawing (a step takes ~60 ms, a belief probe more).
  ort.env.wasm.proxy = true;
  return [await Brain.create(ort, parts, { executionProviders: ["wasm"] }), "WASM"];
}

async function boot() {
  checkSprites();
  const prog = (label, got, total) => {
    if (total) $("load-fill").style.width = `${(100 * got) / total}%`;
    $("load-text").textContent = total ? `${Math.round((100 * got) / total)}%` : "";
  };
  const meta = await (await fetch("model/embed.json")).json();
  const emb = await fetchWithProgress("model/embed.bin", "词嵌入", prog);
  const onnx = await fetchWithProgress(`model/dragonfly.onnx?v=${MODEL_VER}`, "小鱼的大脑", prog);
  $("load-text").textContent = "";
  let backend;
  [brain, backend] = await createBrain({ onnx, emb, meta });
  $("title").title = `推理：${backend}`;
  if (!load()) {
    st = newState();
    tank = newTank((Math.random() * 2 ** 31) >>> 0);
    W = brain.zeroW();
    rng = new Rng((Math.random() * 2 ** 31) >>> 0);
    toast("点击鱼缸投喂饲料");
  }
  renderer = new Renderer($("tank"), tank);
  const fit = () => document.documentElement.style.setProperty("--hdr", `${document.querySelector("header").offsetHeight}px`);
  document.documentElement.style.setProperty("--aspect", $("tank").width / $("tank").height);
  paintIcons(document);
  addEventListener("resize", fit);
  fit();
  if (new URLSearchParams(location.search).has("debug")) window.__game = { get tank() { return tank; }, renderer };
  bindUi();
  $("loading").remove();
  requestAnimationFrame(frame);
  loop();
}

boot().catch((e) => {
  console.error(e);
  $("load-text").textContent = `加载失败：${e.message}`;
});

export { SPECIES_IDS };

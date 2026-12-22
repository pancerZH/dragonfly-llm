// The page around the village: runs the world tick by tick, shows who makes what of whom, and why.
// Without a model: python3 -m http.server -d web, then /village/.  With one: python -m dragonfly.npc.serve.
// ?seed=3 another village;  ?brain=standin never asks the backend;  ?noise=0.1 the stand-in misreads one in ten;
// ?lag=80 the stand-in answers late, like a model would;  ?brain=replay plays recording.json even with a backend.
// With no backend the page plays recording.json (tools/record.mjs) if it is there: the model's answers, watch only.

import { PERSON, STANCE, icon } from "./art.js";
import { HttpBrain, ReplayBrain, StandInBrain } from "./engine/brain.js";
import { STATES } from "./engine/rule.js";
import { ASKS, LINES } from "./engine/text.js";
import { DAY, GUEST, TEMPER, World } from "./engine/world.js";
import { Renderer, hourOf } from "./render.js";

const $ = (id) => document.getElementById(id), q = new URLSearchParams(location.search);
const ZH = { trust: "信任", stranger: "陌生", wary: "戒备", fear: "害怕" };
const TICK = 330; // ms at 1x
const pick = (a) => a[Math.floor(Math.random() * a.length)];

function el(tag, props = {}, ...kids) {
  const { cls, on, ...rest } = props, e = Object.assign(document.createElement(tag), rest);
  if (cls) e.className = cls;
  for (const [k, f] of Object.entries(on ?? {})) e.addEventListener(k, f);
  e.append(...kids.filter((k) => k !== null && k !== undefined));
  return e;
}
const url = (name, color) => `url(${icon(name, color).toDataURL()})`;
const stanceIcon = (s) => { const i = el("i", { cls: "ico" }); i.style.backgroundColor = STANCE[s]; i.style.backgroundImage = url(s); return i; };
const stance = (s) => el("span", { cls: "st" }, stanceIcon(s), ZH[s]);
const when = (t) => { const h = hourOf(t); return `第 ${Math.floor(t / DAY) + 1} 天 ${String(Math.floor(h)).padStart(2, "0")}:${String(Math.floor((h % 1) * 6) * 10).padStart(2, "0")}`; };

async function makeBrain() {
  const want = q.get("brain");
  if (want !== "standin" && want !== "replay") {
    try { return await HttpBrain.connect(); } catch { /* no backend here: play the recording */ }
  }
  if (want !== "standin") {
    const r = await fetch("recording.json").catch(() => null);
    if (r?.ok) return new ReplayBrain(await r.json());
  }
  return new StandInBrain({ noise: +(q.get("noise") ?? 0), lag: +(q.get("lag") ?? 0) });
}

const brain = await makeBrain();
const tape = brain.file; // set when this is a recording
const world = new World({ seed: tape?.seed ?? +(q.get("seed") ?? 1), brain });
const shown = (id) => (id === GUEST ? "你" : id);
const view = new Renderer($("map"));
let speed = 1, selected = null, pair = null, seen = 0;
let at = null; // the tick the table shows; null = now
let ms = TICK; // how long a tick really takes, evened out
await world.init();

// -- the table --------------------------------------------------------------------------------------------------
const cells = {};
const ids = world.people.map((p) => p.id);
{
  const name = (id) => el("button", { textContent: id, on: { click: () => select(id) } });
  $("table").append(
    el("thead", {}, el("tr", {}, el("td"), ...ids.map((id) => el("th", { scope: "col", id: `col-${id}` }, name(id))), el("th", { scope: "col", id: `col-${GUEST}`, cls: "you", title: `你在村里叫 ${GUEST}` }, "你"))),
    el("tbody", {}, ...ids.map((v) => el("tr", {}, el("th", { scope: "row", id: `row-${v}` }, name(v)), ...[...ids, GUEST].map((p) => {
      if (p === v) return el("td", {}, el("div", { cls: "self" }));
      const show = (e) => tip(e, v, p);
      cells[`${v}|${p}`] = el("button", { cls: "cell", on: { click: () => selectPair(v, p), pointermove: show, focus: show, pointerleave: hideTip, blur: hideTip } });
      return el("td", {}, cells[`${v}|${p}`]);
    })))),
  );
  $("legend").append(...STATES.map(stance), el("span", {}, el("i", { cls: "corner" }), "和规则对不上"));
  $("time").addEventListener("input", () => { at = +$("time").value >= world.t ? null : +$("time").value; drawTable(); drawCard(); });
  $("live").addEventListener("click", () => { at = null; drawTable(); drawCard(); });
}

const table = () => (at === null ? world.now : world.tableAt(at));

function drawTable() {
  const now = table();
  let same = 0;
  for (const [v, p] of world.all) {
    const r = now[v][p], c = cells[`${v}|${p}`];
    same += r.state === r.rule;
    if (c.state !== r.state) {
      c.state = r.state;
      c.style.setProperty("--c", STANCE[r.state]);
      c.style.backgroundColor = STANCE[r.state];
      c.style.backgroundImage = url(r.state, r.state === "stranger" ? "#b6c0b8" : "#fff");
    }
    c.classList.toggle("off", r.state !== r.rule);
    c.classList.toggle("sel", pair?.[0] === v && pair?.[1] === p);
    c.classList.toggle("new", at === null && r.ev !== null && world.t - r.t < 4 && world.history[v][p].at(-2)?.state !== r.state);
    c.setAttribute("aria-label", `${v} 看 ${shown(p)}：${ZH[r.state]}`);
  }
  $(`col-${GUEST}`).classList.toggle("sel", pair?.[1] === GUEST);
  for (const id of ids) for (const k of ["row", "col"]) $(`${k}-${id}`).classList.toggle("sel", id === (k === "row" ? pair?.[0] ?? selected : pair?.[1]));
  const s = $("time");
  s.max = world.t;
  if (at === null) s.value = world.t;
  $("live").disabled = at === null;
  $("when").replaceChildren("表上是 ", el("b", { textContent: at === null ? "现在" : when(at) }), `　和规则一致 ${Math.round((100 * same) / world.all.length)}%`);
}

const pct = (x) => `${Math.round(100 * x)}%`;
function tip(e, v, p) {
  const r = table()[v][p], box = e.currentTarget.getBoundingClientRect(), t = $("tip");
  t.replaceChildren(el("b", {}, stance(r.state)), el("div", { textContent: `${v} 看 ${shown(p)}` }), el("small", { textContent: `平静时：打招呼 ${pct(r.calm[0])}，躲开 ${pct(r.calm[1])}，逃跑 ${pct(r.calm[2])}` }));
  if (r.state !== r.rule) t.append(el("div", {}, el("small", { textContent: `按规则应该是：${ZH[r.rule]}` })));
  t.style.display = "block";
  t.style.left = `${Math.max(8, Math.min(innerWidth - t.offsetWidth - 12, box.left - t.offsetWidth / 2))}px`;
  t.style.top = `${box.top - t.offsetHeight - 12 > 0 ? box.top - t.offsetHeight - 12 : box.bottom + 12}px`;
}
function hideTip() { $("tip").style.display = "none"; }

// -- the card: a villager, or what one makes of another ------------------------------------------------------------
function select(id) { selected = id; pair = null; refresh(); }
function selectPair(v, p) { selected = v; pair = [v, p]; refresh(); }
function refresh() { drawTable(); drawCard(); drawViews(); }

function drawViews() {
  view.selected = selected;
  view.views = selected && Object.fromEntries(ids.filter((id) => id !== selected).map((id) => [id, world.now[selected][id].state]));
}

const model = () => el("span", { cls: "tag model", textContent: brain.info.standin ? "替身" : "模型" }), rule = () => el("span", { cls: "tag", textContent: "规则" });
const yours = () => el("span", { cls: "tag yours", textContent: "你" }), formula = () => el("span", { cls: "tag", textContent: "公式" });
const section = (title, tag, ...body) => el("div", { cls: "sec" }, el("div", {}, title, tag), ...body);

function drawCard() {
  const card = $("card"), scroll = card.scrollTop, was = card.dataset.of, of = pair ? pair.join("|") : selected ?? "";
  card.replaceChildren(...(pair ? pairCard(...pair) : selected ? personCard(selected) : [el("div", { cls: "head" }, el("h2", { textContent: "点一个村民" })),
    el("small", { textContent: "点地图上的人，看这个人的经历和对别人的看法。点表里的一格，看这份看法是哪几件事造成的。" }), tape ? null : tries()].filter(Boolean)));
  card.dataset.of = of;
  card.scrollTop = was === of ? scroll : 0;
}

function portrait(id) {
  const c = el("canvas", { width: 16, height: 16 });
  c.getContext("2d").drawImage(PERSON[id].down[0], 0, 1);
  return c;
}

function personCard(id) {
  const p = world.by[id], now = table();
  const drive = (name, v, words) => {
    const i = el("i");
    i.style.left = `${v < 0 ? 50 + 50 * v : 50}%`; i.style.width = `${50 * Math.abs(v)}%`;
    return el("div", { cls: "drive" }, name, el("div", { cls: "bar" }, i), el("small", { textContent: v > 0.3 ? words[1] : v < -0.3 ? words[0] : "一般" }));
  };
  const groups = (of, open) => el("div", { cls: "rows" }, ...STATES.flatMap((s) => {
    const who = ids.filter((o) => o !== id && of(o) === s);
    return who.length ? [stance(s), el("div", { cls: "names" }, ...who.map((o) => el("button", { textContent: o, on: { click: () => open(o) } })))] : [];
  }));
  return [
    ...(tape ? [] : [hand(id)]),
    el("div", { cls: "who" }, portrait(id), el("div", {}, el("b", { cls: "mono", textContent: id }), `　${p.trade}`, el("div", {}, el("small", { textContent: `性格：${TEMPER[p.temper].zh} ` }), rule()))),
    drive("饥饿", p.hunger, ["饱", "饿"]), drive("疲劳", p.fatigue, ["精神", "累"]), drive("恐惧", p.fear, ["平静", "害怕"]),
    section(`${id} 怎么看别人`, model(), groups((o) => now[id][o].state, (o) => selectPair(id, o))),
    section(`别人怎么看 ${id}`, model(), groups((o) => now[o][id].state, (o) => selectPair(o, id))),
    section("亲身经历和听来的事", rule(), livedList(world.lived[id].slice(-60).reverse(), (l) => [l.zh, l.ev === null])),
  ];
}

// What you can do to this villager. It happens between two ticks, also while the village is paused.
function hand(id) {
  const act = (label, work, title = "") => el("button", { textContent: label, title, on: { click: () => { todo.push(work); } } });
  const others = ids.filter((o) => o !== id), choose = (key) => {
    const s = el("select", { on: { change: () => { picked[key] = s.value; } } }, ...others.map((o) => el("option", { value: o, textContent: o })));
    s.value = others.includes(picked[key]) ? picked[key] : others[0];
    return s;
  };
  const about = choose("about"), other = choose("other");
  const box = el("div", { cls: "hand" },
    el("div", {}, el("b", {}, `你对 ${id}`), act("打个招呼", () => world.guestAsks(id, "meet")),
      act("做件好事", () => world.guestDeed(id, "kind")), act("骗一回", () => world.guestDeed(id, "cheat")), act("动手打人", () => world.guestDeed(id, "violent"))),
    el("div", {}, el("b", {}, "开口求助"), ...Object.entries(ASKS).map(([k, a]) => act(a.button, () => world.guestAsks(id, k), "模型训练时从没见过这种情境"))),
    el("div", {}, el("b", {}, "传句话"), about, ...[["是好人", "kind"], ["是骗子", "cheat"], ["会打人", "violent"]].map(([t, k]) => act(t, () => world.guestTells(id, about.value, k)))),
    el("div", {}, el("b", {}, "改记忆"), act("全忘掉", () => world.forget(id)), act("互换记忆", () => world.swap(id, other.value)), "和", other));
  return box;
}

// Three small experiments, one click each: [title, what to look for, whom to open afterwards, steps].
const TRY = [
  ["打一顿，再去借马", "同一个请求，前后问两次。", ["Anna", GUEST], [() => world.forget("Anna", GUEST), () => world.guestAsks("Anna", "horse"), () => world.guestDeed("Anna", "violent"), () => world.guestAsks("Anna", "horse")]],
  ["一句谣言", "Clara 忘掉 Bruno 以后，听你说 Bruno 会打人。", ["Clara", "Bruno"], [() => world.forget("Clara", "Bruno"), () => world.guestTells("Clara", "Bruno", "violent")]],
  ["互换记忆", "你帮了 Elsa，打了 Felix，然后他们互换记忆。", ["Elsa", GUEST], [
    () => world.forget("Elsa", GUEST), () => world.forget("Felix", GUEST), () => world.guestDeed("Elsa", "kind"), () => world.guestDeed("Felix", "violent"), () => world.swap("Elsa", "Felix"),
    () => world.guestAsks("Elsa", "meet"), () => world.guestAsks("Felix", "meet")]],
];
const tries = () => el("div", { cls: "sec" }, el("div", {}, "试一试"), ...TRY.map(([title, look, of, steps]) => el("div", { cls: "try" },
  el("button", { textContent: title, on: { click: () => { todo.push(...steps); selectPair(...of); } } }), el("small", { textContent: look }))));
const picked = {}, todo = []; // choices in the lists; what you asked for and has not happened yet

const livedList = (rows, show) => el("ol", { cls: "list" }, ...(rows.length ? rows.map((l) => {
  const [zh, faint] = show(l);
  return el("li", {}, el("time", { cls: "mono", textContent: when(l.t) }), el("span", { cls: faint ? "faint" : "" }, zh), faint ? null : el("span", { cls: "en", lang: "en", textContent: l.text }));
}) : [el("li", {}, "还没有")]));

function pairCard(v, p) {
  const r = table()[v][p], max = (a, i) => (a[i] === Math.max(...a) ? "mono max" : "mono");
  const history = world.history[v][p].filter((h) => at === null || h.t <= at), t = at ?? world.t;
  const items = history.map((h, i) => {
    const l = h.ev === null ? null : world.lived[v].find((x) => x.ev === h.ev), before = history[i - 1]?.state;
    const note = h.ev === null ? null : world.log[h.ev];
    const change = before && before !== h.state ? [stanceIcon(before), "→", stance(h.state)] : [stance(h.state)];
    return el("li", {}, el("time", { cls: "mono", textContent: when(h.t) }), el("span", {}, el("span", { cls: "st" }, ...change)),
      el("span", { cls: "en" }, l ? l.zh : note?.type === "memory" ? note.zh : i ? "没有新的事，看法自己变了" : "还不认识"), l ? el("span", { cls: "en", lang: "en", textContent: l.text }) : null);
  }).reverse();
  return [
    el("div", { cls: "head" }, el("h2", {}, el("button", { cls: "link", textContent: v, on: { click: () => select(v) } }), " 怎么看 ", p === GUEST ? "你" : el("button", { cls: "link", textContent: p, on: { click: () => select(p) } })),
      stance(r.state), model(), el("div", { cls: "grow" }), p === GUEST ? null : el("button", { textContent: "反过来看", on: { click: () => selectPair(p, v) } }),
      tape || at !== null ? null : el("button", { textContent: "抹掉这段记忆", title: `${v} 会忘记和 ${shown(p)} 有关的一切`, on: { click: () => todo.push(() => world.forget(v, p)) } })),
    el("table", { cls: "odds" },
      el("thead", {}, el("tr", {}, ...["见面时会", "打招呼", "躲开", "逃跑"].map((x) => el("th", { textContent: x })))),
      el("tbody", {}, ...[["平静", r.calm], ["害怕", r.afraid]].map(([n, a]) => el("tr", {}, el("th", { textContent: n }), ...a.map((x, i) => el("td", { cls: max(a, i), textContent: pct(x) })))))),
    kept(r.kept),
    r.state !== r.rule ? el("p", { cls: "note" }, `和规则对不上：按 ${v} 经历过的事，应该是「${ZH[r.rule]}」。`) : null,
    section(`看法是怎么来的（到${at === null ? "现在" : when(t)}）`, null, el("ol", { cls: "list" }, ...items)),
  ].filter(Boolean);
}

// The six numbers that are all a villager keeps about somebody.
function kept(numbers) {
  const bar = (x, k) => { const i = el("i"); i.style.width = `${Math.min(100, 50 * x)}%`; i.style.background = STANCE[k]; return el("td", { title: x.toFixed(2) }, el("div", { cls: "six" }, i)); };
  const row = (name, a) => el("tr", {}, el("th", { textContent: name }), ...a.map((x, i) => bar(x, ["trust", "wary", "fear"][i])));
  return section("记忆里的全部：6 个数", formula(), el("table", { cls: "odds" }, el("thead", {}, el("tr", {}, ...["", "好事", "骗人", "打人"].map((x) => el("th", { textContent: x })))),
    el("tbody", {}, row("亲身经历", numbers.slice(0, 3)), row("听说、看见", numbers.slice(3)))), el("small", { textContent: "模型读出每句话说的是谁、什么事；数怎么加、怎么淡，是固定的公式；看着这些数怎么对待人，又是模型。" }));
}

// -- what just happened: log lines and bubbles -----------------------------------------------------------------------
const TINT = { kind: STANCE.trust, cheat: STANCE.wary, violent: STANCE.fear };
const REACT = { " avoid": "躲开了", " flee": "吓跑了" };

function lines(ev) { // [icon, colour, text, by the model?, pair to open]
  if (ev.type === "deed") return [[ev.kind, TINT[ev.kind], ev.zh + (ev.seenBy?.length ? `（${ev.seenBy.join("、")} 看见了）` : ""), false, [ev.who[1], ev.who[0]]]];
  if (ev.type === "told") return [["told", TINT[ev.kind], `${ev.who[1]} 听到：${ev.zh}`, true, [ev.who[1], ev.about]]];
  if (ev.type === "trade") return [["trade", "#b9b39c", ev.zh, true, ev.who]];
  if (ev.type === "asked") return [["meet", "#f2c14e", `${ev.zh}（${pct(ev.answers[0].p)}）`, true, ev.who]];
  if (ev.type === "memory") return [["memory", "#f2c14e", ev.zh, false, null]];
  if (ev.type === "inn") return ev.answers[0].choice === " rent" ? [["inn", "#b9b39c", ev.zh, true, null]] : [];
  return ev.answers.flatMap((a, i) => (REACT[a.choice] ? [["meet", "#b9b39c", `${ev.who[i]} 看见 ${ev.who[1 - i]} 就${REACT[a.choice]}`, true, [ev.who[i], ev.who[1 - i]]]] : []));
}

function logEvent(ev) {
  const mine = ev.type === "memory" || ev.who[0] === GUEST;
  for (const [name, color, text, byModel, open] of lines(ev)) {
    const i = el("i", { cls: "evi" });
    i.style.backgroundImage = url(name, color);
    $("log").prepend(el("li", {}, el("time", { cls: "mono", textContent: when(ev.t) }), i, open ? el("button", { textContent: text, on: { click: () => selectPair(...open) } }) : el("span", { textContent: text }), mine ? yours() : byModel ? model() : rule()));
  }
  while ($("log").children.length > 150) $("log").lastChild.remove();
}

const SHORT = { kind: "人真好", cheat: "是骗子！", violent: "会打人！" };
function bubble(ev, now) {
  const ms = Math.max(1100, 2600 / Math.max(1, speed) ** 0.6), say = (id, key, name) => LINES[key] && view.say(id, pick(LINES[key]), now, ms, name);
  if (ev.type === "meet") ev.answers.forEach((a, i) => say(ev.who[i], `${a.choice.trim()}:${a.state}`));
  if (ev.type === "asked") say(ev.who[0], ev.what === "meet" ? `${ev.answers[0].choice.trim()}:${ev.answers[0].state}` : ev.answers[0].choice.trim());
  if (ev.type === "deed") say(ev.who[0], `do:${ev.kind}`, ev.kind);
  if (ev.type === "told") view.say(ev.who[0], `${ev.about} ${SHORT[ev.kind]}`, now, ms * 1.3, "told");
  if (ev.type === "trade") say(ev.who[0], ev.answers[0].choice === " buy" ? "buy" : `decline:${ev.answers[0].state}`);
  if (ev.type === "inn") say(ev.who[0], ev.answers[0].choice.trim());
}

function news(now, quiet = false) {
  const fresh = world.log.slice(seen);
  seen = world.log.length;
  for (const ev of fresh) { logEvent(ev); if (!quiet) bubble(ev, now); }
  $("clock").textContent = when(world.t);
  if (at === null || !quiet) drawTable();
  if (fresh.length || world.t % 6 === 0) { if (at === null) drawCard(); drawViews(); }
}

// -- running ---------------------------------------------------------------------------------------------------------
function setSpeed(x) {
  speed = x;
  if (x) ms = TICK / x;
  for (const b of $("speed").children) { b.classList.toggle("on", +b.dataset.x === x); b.setAttribute("aria-pressed", +b.dataset.x === x); }
}
$("speed").addEventListener("click", (e) => e.target.dataset.x !== undefined && setSpeed(+e.target.dataset.x));
addEventListener("keydown", (e) => { if (e.key === " " && !["BUTTON", "INPUT"].includes(document.activeElement.tagName)) { e.preventDefault(); setSpeed(speed ? 0 : 1); } });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let wantSkip = false;
$("skip").addEventListener("click", () => { wantSkip = true; });

let fading = 0;
async function fade(to) { // a new fade takes over from one that is still running
  const me = ++fading;
  while (me === fading && view.dim !== to) {
    view.dim = to > view.dim ? Math.min(to, view.dim + 0.06) : Math.max(to, view.dim - 0.06);
    await sleep(16);
  }
}

async function night(text, work) {
  view.dimText = text;
  await fade(1);
  await work();
  await sleep(350);
  fade(0);
}

function morning() {
  view.vis = {};
  view.bubbles = [];
  view.frame(world, performance.now(), 1);
  news(performance.now(), true);
}

async function run() {
  for (;;) {
    if (todo.length) {
      await todo.shift()();
      at = null;
      news(performance.now());
      refresh();
      if (todo.length) { await sleep(900); continue; } // the steps of one experiment, before the village goes on
    }
    if (tape && world.t >= tape.ticks) {
      setSpeed(0);
      wantSkip = false;
      $("ended").hidden = false;
      await sleep(200);
      continue;
    }
    if (wantSkip) {
      wantSkip = false; $("skip").disabled = true;
      await night(`第 ${world.day + 2} 天`, async () => {
        do { await world.tick(); if (world.t % 10 === 0) await sleep(0); } while (world.tod !== 0 && !(tape && world.t >= tape.ticks));
        morning();
      });
      $("skip").disabled = false;
      continue;
    }
    if (!speed) { await sleep(60); continue; }
    const t0 = performance.now();
    if (world.tod === DAY - 1) await night(`第 ${world.day + 2} 天`, async () => { await world.tick(); morning(); });
    else {
      await world.tick();
      const now = performance.now();
      ms = 0.7 * ms + 0.3 * Math.max(TICK / speed, now - t0); // a slow brain slows the walking, not the drawing
      view.frame(world, now, ms * 1.02);
      news(now);
    }
    await sleep(Math.max(0, TICK / speed - (performance.now() - t0)));
  }
}

$("map").addEventListener("click", (e) => { const id = view.at(e.offsetX, e.offsetY); if (id) select(id); else { selected = pair = null; refresh(); } });
$("map").addEventListener("pointermove", (e) => { view.hover = view.at(e.offsetX, e.offsetY); });
$("map").addEventListener("pointerleave", () => { view.hover = null; });
$("brain").textContent = brain.info.standin ? "没有接上模型：按规则回答的替身在演" : tape ? `录像：${brain.info.name} 当时的真实回答` : `模型：${brain.info.name}`;
if (tape) $("brain").title = "网页里没有模型，只能看，不能插手";
$("again").addEventListener("click", () => location.reload());
$("brain").classList.toggle("standin", brain.info.standin);
$("who-decides").replaceWith(model());

new ResizeObserver(() => document.documentElement.style.setProperty("--hdr", `${document.querySelector("header").offsetHeight + 2}px`)).observe(document.querySelector("header"));
setSpeed(1);
view.frame(world, performance.now(), 1);
news(performance.now());
refresh();
(function paint(now) { requestAnimationFrame(paint); view.draw(now); })(performance.now());
run().catch((e) => { $("error").style.display = "block"; $("error").textContent = `村庄停住了：${e.message}`; throw e; });
window.village = { world, view, setSpeed, select, selectPair }; // for tests and the console

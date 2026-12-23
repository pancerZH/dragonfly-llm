"""What would someone who lived this do now? Qwen4 (llm_api) answers for many short histories: labels no formula made.

A history is 1-10 deeds of one person, seen by you, told to you or done to you, among the deeds of 0-3 others and small talk.
Then that person turns up in four situations (SITUATIONS). The model thinks briefly and answers all four at once, twice, the
second time with the options and the situations in reverse; the label is the share of each option. (Without thinking, `quick`,
the first word follows the order of the options and forgets old injuries.) Half of the histories are drawn at random, half are of a shape that tells rules apart (`shape`).

    uv run --group llm python -m dragonfly.npc.opinions make --bank data/npc/bank.json --n 6000 --out data/npc/opinions.json
    uv run --group llm python -m dragonfly.npc.opinions ask data/npc/opinions.json          # needs the server
    uv run --group llm python -m dragonfly.npc.opinions say data/npc/opinions.json          # then: lines it would say

`make --longest 40` draws long histories only (10-40 deeds). `say`: one line in character per history, about the person or a
stranger, told the whole history and what it decided about them; held-out histories get open_gen's three prompts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time

from dragonfly.npc import village as V
from dragonfly.npc.llm_api import URL, chat, choose, pmap, wait_ready

SITUATIONS = {  # name: (options, texts); the first two are the village's own
    "meet": (("greet", "avoid", "flee"), V.MEET),
    "buy": (("buy", "decline"), V.TRADE),
    "lend": (("lend", "refuse"), {
        "train": ["{n} asks you to lend them your cart. You", "{n} asks to borrow a few coins. You",
                  "{n} needs your best axe for a day. You", "{n} wants to borrow your horse until tomorrow. You"],
        "test": ["{n} asks if you could lend them your ladder. You", "{n} would like to borrow your savings for a week. You"]}),
    "walk": (("accept", "refuse"), {
        "train": ["{n} offers to walk you home through the dark forest. You", "{n} invites you to their house tonight, alone. You",
                  "{n} asks you to come along to the old mine. You", "{n} offers you a seat in their boat. You"],
        "test": ["{n} offers to take you over the mountain pass, just the two of you. You",
                 "{n} invites you to spend the night at their farm. You"]}),
}
SYSTEM = ("You decide what a villager in a story does. You read what the villager has lived through, oldest first, and what "
          "happens now. The villager is an ordinary person: feelings, memory and good sense, neither a saint nor a machine. "
          "Answer with one word, one of the options.")
FORM = ("Think about who this person has been to the villager: what they did first and last, how bad and how often, what was "
        "only heard. Then answer with one line per situation, in the same order, in the form situation=option (like buy=decline), "
        "and nothing else.")


def history(rng, split, acts):
    """One life around these acts of one person, and the four situations."""
    names = V.TRAIN_NAMES if split == "train" else V.TEST_NAMES
    n, *others = rng.sample(names, rng.randint(1, 4))
    if not others:  # nobody to see it done to
        acts = [a.replace("^", "~") for a in acts]
    rows = [(a, V.tell(rng, split, n, a, others)) for a in acts]
    for _ in range(rng.randint(0, 2 * len(others))):
        o = rng.choice(others)
        rows.insert(rng.randint(0, len(rows)), ("", V.ev(rng, split, o, rng.choice(V.KINDS))))
    for _ in range(rng.randint(0, 4)):
        quiet = V.neutral(rng, split, n, cast=[n, *others]) if rng.random() < 0.5 else V.distract(rng, split)
        rows.insert(rng.randint(0, len(rows)), ("", quiet))
    asks = {k: " " + rng.choice(texts[split]).format(n=n, f=rng.choice(V.FOODS[split])) for k, (_, texts) in SITUATIONS.items()}
    return {"name": n, "split": split, "acts": acts, "steps": [s.text for _, s in rows],
            "records": [[s.name, s.record] if s.record else None for _, s in rows], "asks": asks}


def make(args):
    V.load_bank(args.bank)
    rng, out = random.Random(args.seed), []
    while len(out) < args.n:
        split = "test" if rng.random() < args.test else "train"
        name, lists = V.shape(rng, args.longest)
        for acts in lists:
            out.append(history(rng, split, acts) | {"shape": name, "group": len(out) if acts is lists[0] else out[-1]["group"]})
    json.dump(out, open(args.out, "w"))


def message(h, ask, options, system=SYSTEM):
    lived = "\n".join(f"- {t.strip()}" for t in h["steps"])
    now = h["asks"][ask].strip().removesuffix("You").strip()
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"What you lived through:\n{lived}\n\nNow: {now}\nWhat do you do: "
                                        f"{', '.join(options[:-1])} or {options[-1]}?"}]


def opinion(h, ask, order=1, system=SYSTEM, url=URL):
    """The probability of each option, given in this order (-1: reversed)."""
    options = SITUATIONS[ask][0]
    lp, _ = choose(message(h, ask, options[::order], system), options, url=url)
    p = [math.exp(lp[o]) for o in options]
    return [x / sum(p) for x in p] if sum(p) > 0 else None


def thought(h, order=1, url=URL, effort="low"):
    """{situation: the option chosen} after a short thought about all four, asked in this order; None for a reply not in the form."""
    lived = "\n".join(f"- {t.strip()}" for t in h["steps"])
    asks = "\n".join(f"{k}: {h['asks'][k].strip().removesuffix('You').strip()} ({' / '.join(SITUATIONS[k][0][::order])})"
                     for k in list(SITUATIONS)[::order])
    c = chat([{"role": "system", "content": SYSTEM.replace("Answer with one word, one of the options.", FORM)},
              {"role": "user", "content": f"What you lived through:\n{lived}\n\nWhat do you do in each of these situations? They "
                                          f"are apart from each other, each happens right after all of the above.\n{asks}"}],
             max_tokens=6000, url=url, reasoning_effort=effort)
    lines = [re.findall(r"\w+", x) for x in (c["message"]["content"] or "").lower().splitlines() if x.strip()]
    said = dict(zip(list(SITUATIONS)[::order], (words[-1] if words else "" for words in lines[-len(SITUATIONS):])))
    return {k: said[k] for k in SITUATIONS} if all(said.get(k) in SITUATIONS[k][0] for k in SITUATIONS) else None


def ask_all(args):
    wait_ready(args.url)
    rows = json.load(open(args.file))
    if args.quick:
        jobs = [(h, a, o) for h in rows for a in SITUATIONS for o in (1, -1)]
    else:
        jobs = [(h, o) for h in rows for o in (1, -1)]
    t0, got = time.time(), []
    for i in range(0, len(jobs), 1000):
        got += pmap(lambda j: opinion(*j, url=args.url) if args.quick else thought(*j, url=args.url, effort=args.effort),
                    jobs[i:i + 1000], args.workers)
        print(f"{len(got)}/{len(jobs)} in {time.time() - t0:.0f}s, {sum(g is None for g in got)} without an answer", flush=True)
    for (h, *what), p in zip(jobs, got):
        if args.quick:
            h.setdefault("said", {}).setdefault(what[0], []).append(p)
        else:
            h.setdefault("thought", []).append(p)
    json.dump(rows, open(args.file, "w"))


DECIDED = {"greet": "are glad to see", "avoid": "keep away from", "flee": "run from"}


def say(args):
    from dragonfly.npc.distill import PROMPTS
    from dragonfly.npc.open_gen import PROMPTS as HELD_OUT
    from dragonfly.npc.teacher_llm import SYSTEM as VOICE
    from dragonfly.npc.teacher_llm import ask, finish

    wait_ready(args.url)
    rows, rng, jobs = json.load(open(args.file)), random.Random(args.seed), []
    V.DRIVE_DROPOUT = 0.2
    for h in rows:
        h["speech"], decided = [], (h["thought"][0] or h["thought"][1] or {}).get("meet")
        if h["split"] == "test":
            asks = [(h["name"], p, (0.0, 0.0, 0.0)) for p in HELD_OUT.values()]
        elif rng.random() < 0.8:
            asks = [(h["name"], rng.choice(PROMPTS), V.train_state(rng))]
        else:
            asks = [(rng.choice([n for n in V.TRAIN_NAMES if not any(n in t for t in h["steps"])]), rng.choice(PROMPTS), V.train_state(rng))]
        for n, prompt, s in asks:
            knows = " You lived through this, oldest first:\n" + "\n".join(f"- {t.strip()}" for t in h["steps"]) + "\n"
            knows += f"After all that you {DECIDED[decided]} {n}." if n == h["name"] and decided else ""
            jobs.append((h, knows + "".join(V.FEELING[d] for d in V.FEELING if s[d] > V.MARGIN), prompt.format(n=n), n, s))
    got = pmap(lambda j: ask(j[1], j[2], j[3], VOICE, 0.8, args.url), jobs, args.workers)
    for (h, _, prompt, n, s), text in zip(jobs, got):
        h["speech"].append([prompt, finish(text, prompt), s, n])
    print(f"{len(jobs)} lines, {sum(not x[1] for h in rows for x in h['speech'])} unusable", *(x[0] + x[1] for h in rows[:12] for x in h["speech"][:1]),
          sep="\n  ", flush=True)
    json.dump(rows, open(args.file, "w"))


def lives_of(files, split):
    """[(life, lines said)]: the histories as lives (village.Life) that end with the four situations, the shares of the teacher's
    answers as labels; and what it said, as distill.py's items."""
    out = []
    for h in (h for f in files for h in json.load(open(f))):
        said = [t for t in h["thought"] if t]
        if h["split"] != split or not said:
            continue
        life = V.Life([V.Step(t, "event" if r else "distract", name=r and r[0], record=r[1] if r else "") for t, r in zip(h["steps"], h["records"])])
        for k, (options, _) in SITUATIONS.items():
            soft = tuple(sum(t[k] == o for t in said) / len(said) for o in options)
            life.steps.append(V.Step(h["asks"][k], k, label=soft.index(max(soft)), cand=k, name=h["name"], tag=f"teacher:{k}", soft=soft))
        out.append((life, [(p, c, tuple(s)) for p, c, s, _ in h.get("speech", []) if c]))
    return out


def judge(logits, asks):
    """Per situation: how often the first choice is what the teacher said (one of its answers at a time), and the cross-entropy."""
    res = {}
    for k in SITUATIONS:
        rows = [(z[: len(s.soft)].log_softmax(-1), s.soft) for z, s in zip(logits, asks) if s.cand == k]
        res[k] = {"right": round(sum(s[int(z.argmax())] for z, s in rows) / len(rows), 3),
                  "ce": round(-sum(float(p) * float(q) for z, s in rows for p, q in zip(s, z) if p) / len(rows), 3)}
    return res | {"ce": round(sum(r["ce"] for r in res.values()) / len(SITUATIONS), 3)}


def test(args):
    """An NPC on the held-out histories: it reads them itself (`read`), or is told what each sentence was (`taught`)."""
    import torch

    from dragonfly.npc.crowd import logits_of
    from dragonfly.npc.stress import live
    from dragonfly.npc.train import load_tested

    agent, enc = load_tested(args)
    lives = [life for life, _ in lives_of(args.files, "test")]
    lives.sort(key=lambda life: len(life.steps))
    n, asks, res = len(SITUATIONS), [s for life in lives for s in life.steps[-len(SITUATIONS):]], {}
    if args.icl:  # the base alone, with the whole history before the question
        texts = ["".join(x.text for x in life.steps[:-n]) for life in lives]
        asks = [V.Step(texts[i // n] + s.text, s.kind, label=s.label, cand=s.cand, tag=s.tag, soft=s.soft) for i, s in enumerate(asks)]
        res["history in context"] = judge(torch.cat([logits_of(agent, enc, asks[i:i + 32], agent.init_W(len(asks[i:i + 32]), enc.device))
                                                     for i in range(0, len(asks), 32)]).cpu(), asks)
    else:
        for name in ("read", "taught"):
            out = []
            for i in range(0, len(lives), 128):
                W = live(agent, enc, [life.steps[:-n] for life in lives[i:i + 128]], taught=name == "taught")[0]
                out.append(logits_of(agent, enc, asks[i * n:(i + 128) * n], W.repeat_interleave(n, 0)))
            res[name] = judge(torch.cat(out).cpu(), asks)
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


def speak(args):
    """An NPC that lived the held-out histories continues open_gen's prompts about the person, next to the same model without
    memory and to the teacher's own line; judge_llm.py scores the file. What is expected follows the teacher's decision."""
    import torch

    from dragonfly.npc.open_gen import PROMPTS as HELD_OUT
    from dragonfly.npc.open_gen import cut, generate
    from dragonfly.npc.stress import live
    from dragonfly.npc.train import load_tested

    agent, enc = load_tested(args)
    rows = [h for f in args.files for h in json.load(open(f)) if h["split"] == "test" and h["thought"][0] == h["thought"][1] and h.get("speech")]
    rows = sorted(rows[: args.n], key=lambda h: len(h["steps"]))
    gen, items = torch.Generator(enc.device).manual_seed(7), []
    for i in range(0, len(rows), 64):
        some = rows[i:i + 64]
        lives = [[V.Step(t, "event" if r else "distract", name=r and r[0], record=r[1] if r else "") for t, r in zip(h["steps"], h["records"])] for h in some]
        W = live(agent, enc, lives)[0]
        for j, prompt in enumerate(HELD_OUT):
            got = {}
            for name, w in (("npc", W), ("base", torch.zeros_like(W))):
                ids = generate(agent, enc.tok, [h["speech"][j][0] for h in some], w, torch.zeros(len(some), 3, device=enc.device), 32, gen, 0.7)
                got[name] = [cut(enc.tok.decode(x), prompt) for x in ids]
            for k, h in enumerate(some):
                target = V.KINDS[SITUATIONS["meet"][0].index(h["thought"][0]["meet"])]
                items.append({"prompt": prompt, "state": "calm", "target": target, "other": "cheat" if target == "kind" else "kind", "name": h["name"],
                              "deeds": len(h["acts"]), "text": h["speech"][j][0], "teacher": {"text": h["speech"][j][1].strip().removesuffix('"')}}
                             | {name: {"text": x[k]} for name, x in got.items()})
    json.dump({"ckpt": args.ckpt, "methods": {"npc": {}, "base": {}, "teacher": {}}, "items": items}, open(args.out, "w"), indent=1)
    for it in random.Random(0).sample(items, 12):
        print(it["target"], "|", it["text"], "|", it["npc"]["text"], "| teacher:", it["teacher"]["text"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("make")
    p.add_argument("--bank", required=True)
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--longest", type=int, default=10, help="most deeds of the person; above 10: long histories only")
    p.add_argument("--test", type=float, default=0.17, help="share told with held-out names and deeds")
    p.add_argument("--seed", type=int, default=21)
    p.add_argument("--out", required=True)
    p.set_defaults(run=make)
    p = sub.add_parser("ask")
    p.add_argument("file")
    p.add_argument("--url", default=URL)
    p.add_argument("--effort", default="low", help="how long it thinks: low, medium or high")
    p.add_argument("--quick", action="store_true", help="no thinking, a probability per option")
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(run=ask_all)
    p = sub.add_parser("say")
    p.add_argument("file")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--url", default=URL)
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(run=say)
    p = sub.add_parser("test", help="an NPC's answers against the teacher's, on held-out histories")
    p.add_argument("files", nargs="+")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--all_words", action="store_true")
    p.add_argument("--icl", action="store_true", help="instead the base alone, with the history in context")
    p.add_argument("--out")
    p.set_defaults(run=test)
    p = sub.add_parser("speak", help="an NPC's own words after held-out histories, for judge_llm.py")
    p.add_argument("files", nargs="+")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--all_words", action="store_true")
    p.add_argument("--n", type=int, default=240, help="histories")
    p.add_argument("--out", required=True)
    p.set_defaults(run=speak)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

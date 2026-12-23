"""Step 0 of the village demo: can the model carry a village whose people act on each other? No graphics.

  life      12 NPCs, each with its own memory, live --days of 25 sentences. What one does to another is lived by
            the other. Each deals with a few neighbours and only hears the names of the rest. Every evening the
            whole table (who makes what of whom, stance.py) is compared with the rule the model was trained on.
  told      (--bank) one sentence into an empty memory: hearsay, and a deed seen done to someone else, in both
            word orders. The stance should go to the person it is about, and the other person in the sentence should
            stay a stranger. Models not trained on these are at chance here, so the life leaves them out.
  speed     one tick of the village (everyone lives a sentence, everyone decides) and one full table.

Passes when every state of the life is read right at least 85% of the time, a tick takes at most 100 ms and a
table at most 500 ms.

    uv run --group llm python -m dragonfly.npc.village_check --ckpt ckpt/npc-....pt --bank data/npc/bank.json --out ...
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch

from dragonfly.npc import village as V
from dragonfly.npc.stance import OF_KIND, STATES, read_stances

SP = "test"
PER_DAY, P_DEED, P_MENTION, P_CHANGE = 25, 0.15, 0.2, 0.15
NEIGHBOURS = 7  # of the 11 others; the rest stay strangers
PASS = {"recall": 0.85, "tick_ms": 100, "table_ms": 500}


def make_village(rng, n_people, days):
    """(people, ticks, acts): ticks[t] = {npc: Step}, acts[day][npc] = {person: kinds of deeds so far}."""
    people = rng.sample(V.TEST_NAMES, n_people)
    temper = {n: rng.choice(V.KINDS) for n in people}
    near = {n: rng.sample([m for m in people if m != n], min(NEIGHBOURS, n_people - 1)) for n in people}
    ticks, acts, so_far = [], [], {n: {} for n in people}
    for _ in range(days):
        for _ in range(PER_DAY):
            tick = {}
            for n in people:
                r = rng.random()
                if r < P_DEED:
                    doer = rng.choice(near[n])
                    kind = temper[doer] if rng.random() > P_CHANGE else rng.choice(V.KINDS)
                    tick[n] = V.ev(rng, SP, doer, kind)
                    so_far[n].setdefault(doer, []).append(kind)
                elif r < P_DEED + P_MENTION:
                    tick[n] = V.neutral(rng, SP, rng.choice([m for m in people if m != n]))
                else:
                    tick[n] = V.distract(rng, SP)
            ticks.append(tick)
        acts.append({n: {m: list(k) for m, k in a.items()} for n, a in so_far.items()})
    return people, ticks, acts


def confusion(truth, read):
    table = {t: dict.fromkeys(STATES, 0) for t in STATES}
    for t, r in zip(truth, read):
        table[t][r] += 1
    return table


def recall(table):
    return {t: round(row[t] / sum(row.values()), 3) if sum(row.values()) else None for t, row in table.items()}


def life(pool, people, ticks, acts):
    pairs = [(n, m) for n in people for m in people if n != m]
    for n in people:
        pool.add(n)
    truth, read, by_day = [], [], []
    for d, seen in enumerate(acts):
        for tick in ticks[d * PER_DAY:(d + 1) * PER_DAY]:
            pool.observe({n: s.text for n, s in tick.items()})
        t = [OF_KIND[V.attitude(seen[n].get(m))] for n, m in pairs]
        r = [x["state"] for x in read_stances(pool, pairs)]
        by_day.append(round(sum(a == b for a, b in zip(t, r)) / len(t), 3))
        truth += t
        read += r
    table = confusion(truth, read)
    return {"recall": recall(table), "by_day": by_day, "table": table}


def told(pool, rng, make, n_lives):
    """make(rng, kind, n, m) -> one sentence about n that also names m. Fresh memories, one sentence each."""
    lives = [(f"told-{i}", rng.choice(V.KINDS), *rng.sample(V.TEST_NAMES, 2)) for i in range(n_lives)]
    for npc, *_ in lives:
        pool.add(npc)
    pool.observe({npc: make(rng, kind, n, m) for npc, kind, n, m in lives})
    about = read_stances(pool, [(npc, n) for npc, _, n, _ in lives])
    other = read_stances(pool, [(npc, m) for npc, _, _, m in lives])
    for npc, *_ in lives:
        pool.remove(npc)
    table = confusion([OF_KIND[kind] for _, kind, _, _ in lives], [x["state"] for x in about])
    return {"about": recall(table), "other_stays_stranger": round(sum(x["state"] == "stranger" for x in other) / n_lives, 3)}


def speed(pool, people, tick, reps=20):
    pairs = [(n, m) for n in people for m in people if n != m]
    meet = {n: (f" {people[i - 1]} walks up to you. You", V.CANDS["meet"]) for i, n in enumerate(people)}

    def ms(f):
        f()  # warm-up
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
        return round((time.perf_counter() - t0) / reps * 1000, 1)

    def one_tick():
        pool.observe({n: s.text for n, s in tick.items()})
        pool.choose(meet)  # brings its answer to the CPU, so the GPU has finished

    return {"tick_ms": ms(one_tick), "table_ms": ms(lambda: read_stances(pool, pairs))}


def main():
    from dragonfly.npc.runtime import NPCPool

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--all_words", action="store_true", help="no list of names: every word reads memory (milestone 1)")
    ap.add_argument("--bank", help="bank.py's file: adds the hearsay and witness tests")
    ap.add_argument("--people", type=int, default=12)
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--n", type=int, default=240, help="lives per 'told' test")
    ap.add_argument("--label_rule", default="0.5,2,0.5", help="the rule the checkpoint was trained on")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    args = ap.parse_args()
    V.set_rule(args.label_rule)
    rng = random.Random(args.seed)
    pool = NPCPool.load(args.ckpt, args.device)
    if not args.all_words:
        pool.know(V.everybody())
    people, ticks, acts = make_village(rng, args.people, args.days)
    res = {"ckpt": args.ckpt, "args": vars(args), "life": life(pool, people, ticks, acts)}
    if args.bank:
        V.load_bank(args.bank)
        res["hearsay"] = told(pool, rng, lambda r, kind, n, m: V.heard(r, SP, n, kind, teller=m).text, args.n)
        if V.WITNESS_TEXTS:  # a bank written before witnessed deeds has none
            for order, first in (("doer first", False), ("other first", True)):
                res[f"seen, {order}"] = told(
                    pool, rng, lambda r, kind, n, m, first=first: V.seen(r, SP, n, kind, m, other_first=first).text, args.n)
    res["speed"] = speed(pool, people, ticks[0])  # last: it writes to the memories
    if args.device == "cuda":
        res["speed"]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    rec = res["life"]["recall"]
    res["pass"] = {"recall": all(v is not None and v >= PASS["recall"] for v in rec.values()),
                   **{k: res["speed"][k] <= PASS[k] for k in ("tick_ms", "table_ms")}}
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

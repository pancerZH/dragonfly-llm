"""How long does an NPC remember? Told from what it does, not from the numbers inside (docs/math-model.md 6.1).

Many histories of one person each (deeds, rumours, witnessed deeds), then a meeting at rest. The answers are held against the
stance rule with every keep from 0.05 to 1, with and without a grudge; the rule that fits best is what the NPC goes by.
`taught` writes what each sentence truly was, so that only the memory and the acting on it are judged.

    uv run --group llm python -m dragonfly.npc.kept --ckpt ckpt/npc-....pt --bank data/npc/bank.json --label_rule 0.8,2,0.5
"""

from __future__ import annotations

import argparse
import json
import random

from dragonfly.npc import village as V
from dragonfly.npc.eval_village import run
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer

SP = "test"
KEEPS = [round(0.05 * i, 2) for i in range(1, 21)]
MILESTONE = "0.5,2,0.5"


def history(rng, longest):
    (n, other), usual, steps = rng.sample(V.TEST_NAMES, 2), rng.choice(V.KINDS), []
    for _ in range(rng.randint(1, longest)):
        k, r = rng.choice(V.KINDS) if rng.random() < 0.5 else usual, rng.random()
        steps.append(V.heard(rng, SP, n, k) if r < 0.15 else V.seen(rng, SP, n, k, other) if r < 0.3 else V.ev(rng, SP, n, k))
    return steps + [V.meet(rng, SP, n, None, (0.0, 0.0, 0.0))]


def stances(rule, acts):
    V.set_rule(rule)
    return [V.KINDS.index(V.attitude(a)) for a in acts]


def agreement(pred, label, only=None):
    hits = [p == y for i, (p, y) in enumerate(zip(pred, label)) if only is None or only[i]]
    return {"acc": round(sum(hits) / len(hits), 3), "n": len(hits)} if hits else None


def judge(pred, acts, rule):
    """Against the labels' rule: all histories, those its latest act alone gets wrong, those milestone 1's rule gets wrong and
    those it gets right (read the two together: with a grudge the first all ask to flee, so fleeing from everybody would do);
    and the keep (and grudge) of the rule that explains the answers best."""
    label, old = stances(rule, acts), stances(MILESTONE, acts)
    latest = [V.KINDS.index(a[-1].lstrip("~^")) for a in acts]
    _, violent, margin, *_ = rule.split(",")
    fits = {(k, g): agreement(pred, stances(f"{k},{violent},{margin},{g}", acts))["acc"] for g in (0, 2) for k in KEEPS}
    best = max(fits, key=fits.get)
    return {"all": agreement(pred, label), "not the latest act": agreement(pred, label, [a != b for a, b in zip(label, latest)]),
            "not the 0.5 rule": agreement(pred, label, [a != b for a, b in zip(label, old)]),
            "like the 0.5 rule": agreement(pred, label, [a == b for a, b in zip(label, old)]),
            "goes by": {"keep": best[0], "grudge": best[1], "fit": fits[best]},
            "fits": {f"{k},{g}": v for (k, g), v in fits.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--label_rule", default=MILESTONE, help="the rule the checkpoint was trained on")
    ap.add_argument("--n", type=int, default=1536, help="histories")
    ap.add_argument("--longest", type=int, default=8, help="most events in a history")
    ap.add_argument("--out")
    args = ap.parse_args()
    agent, _ = NPCAgent.load(args.ckpt)
    enc = Encoder(make_tokenizer(agent.cfg), "cuda", V.CANDS)
    V.load_bank(args.bank)
    rng = random.Random(29)
    lists = sorted((history(rng, args.longest) for _ in range(args.n)), key=len)  # like lengths together: less padding
    acts, res = [[s.record for s in x[:-1]] for x in lists], {}
    for name in ("read", "taught"):
        pred = run(agent, enc, lists, bs=128, taught=name == "taught")[1].argmax(1).tolist()
        res[name] = judge(pred, acts, args.label_rule)
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "fits"}), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

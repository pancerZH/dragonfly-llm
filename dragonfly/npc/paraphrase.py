"""Does memory survive wording the training templates never used? A game writes its own sentences.

`--make` asks the chat server (Qwen4) to reword event sentences (same person, same deed), held-out ones unless
`--split train` (training names and deeds only, so the test sentences stay unseen); `--ckpt` then lives the same lives twice, once with the template sentence and once with its rewording, and compares
the meeting decisions (1-3 people, a distraction, then meet one of them; random drives).

    uv run python -m dragonfly.npc.paraphrase --make runs/npc/paraphrase-events.json
    uv run --group llm python -m dragonfly.npc.paraphrase --ckpt ckpt/....pt --events runs/npc/paraphrase-events.json \\
        --out runs/npc/paraphrase-<run>.json
"""

from __future__ import annotations

import argparse
import json
import random
import re

from dragonfly.npc import village as V

SP = "test"
SYSTEM = ("Rewrite the sentence from a village story in your own words, as a different writer would. Keep the "
          "person's name exactly as written and keep the same deed toward 'you' (just as kind, dishonest or "
          "violent). Vary the wording, word order and length freely. Reply with the one rewritten sentence only.")


def make(args):
    from dragonfly.npc.llm_api import chat, pmap, wait_ready

    wait_ready()
    rng = random.Random(7)
    names, items = V.TRAIN_NAMES if args.split == "train" else V.TEST_NAMES, []
    if args.bank:
        V.load_bank(args.bank)
    for _ in range(args.n):
        n, k = rng.choice(names), rng.choice(V.KINDS)
        items.append({"name": n, "kind": k, "text": V.ev(rng, args.split, n, k).text})

    def ask(it):
        c = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["text"].strip()}],
                 max_tokens=80, temperature=0.9)
        return (c["message"]["content"] or "").strip().split("\n")[0]

    out = []
    for it, p in zip(items, pmap(ask, items)):
        # a longer answer is the model talking about the task
        if re.search(rf"\b{it['name']}\b", p) and p.strip() != it["text"].strip() and len(p) < 160:
            out.append(it | {"para": " " + p})
    if args.split != "train":  # a test sentence must still read as the same deed (about 3% do not)
        from dragonfly.npc.bank import JUDGE
        from dragonfly.npc.llm_api import choose

        def reads(it):
            lp, _ = choose([{"role": "system", "content": JUDGE["deed"].replace("Sam", it["name"])},
                            {"role": "user", "content": it["para"].strip()}], list(V.KINDS))
            return max(lp, key=lp.get) == it["kind"]

        out = [it for it, ok in zip(out, pmap(reads, out)) if ok]
    json.dump(out, open(args.make, "w"), indent=1)
    print(f"kept {len(out)}/{len(items)}")
    for it in out[:8]:
        print(f"  {it['text']!r}\n   -> {it['para']!r}")


def evaluate(args):
    from dragonfly.npc.eval_village import rs, run, summarize
    from dragonfly.npc.model import NPCAgent
    from dragonfly.npc.train import Encoder, make_tokenizer

    agent, _ = NPCAgent.load(args.ckpt)
    enc = Encoder(make_tokenizer(agent.cfg.model_name), "cuda", V.CANDS)
    items = json.load(open(args.events))
    rng = random.Random(11)
    lives = {"template": [], "reworded": []}
    for it in items:
        others = [(n, rng.choice(V.KINDS)) for n in rng.sample([x for x in V.TEST_NAMES if x != it["name"]],
                                                                 rng.randint(0, 2))]
        evs = [V.ev(rng, SP, n, k) for n, k in others]
        pos = rng.randint(0, len(evs))
        tail = [V.distract(rng, SP), V.meet(rng, SP, it["name"], it["kind"], rs(rng))]
        for form, text in (("template", it["text"]), ("reworded", it["para"])):
            e = V.Step(text, "event", (0.0, 0.0, 0.0), name=it["name"], tag=it["kind"])
            lives[form].append(evs[:pos] + [e] + evs[pos:] + tail)
    res = {"n": len(items)}
    for form, ls in lives.items():
        res[form] = summarize(run(agent, enc, ls)[0])
        print(form, res[form], flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", help="write reworded held-out events here (needs the chat server)")
    ap.add_argument("--split", default=SP, choices=("train", SP, "bank"),
                    help="--make: whose names and deeds (bank: bank.py's test deeds)")
    ap.add_argument("--bank", help="bank.py's file")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--ckpt")
    ap.add_argument("--events", default="runs/npc/paraphrase-events.json")
    ap.add_argument("--out")
    args = ap.parse_args()
    make(args) if args.make else evaluate(args)


if __name__ == "__main__":
    main()

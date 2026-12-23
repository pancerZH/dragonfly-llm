"""Can a new concept grow in memory? Debts: "Sam lent you six coins until the harvest" and "Sam carried your bags home" are the
same type to the store (a kind deed to you), but they ask for different answers when Sam says you owe them something. The six
slots cannot tell such a pair apart; only the free numbers can, if training finds a use for them.

    uv run --group llm python -m dragonfly.npc.debt make --bank data/npc/bank.json --out data/npc/debt.json        # needs the server

    uv run --group llm python -m dragonfly.npc.debt pairs data/npc/debt.json --bank data/npc/bank.json                  # needs the server
    uv run --group llm python -m dragonfly.npc.debt test data/npc/debt.json --ckpt ckpt/npc-....pt

`make` writes the sentences (with held-out topics), `pairs` histories that differ in one sentence.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from dragonfly.npc import village as V
from dragonfly.npc.bank import novel
from dragonfly.npc.llm_api import URL, chat, choose, pmap, wait_ready

OPTIONS = ("pay", "deny")
CLAIM = {"train": ["{n} says you owe them something. You", "{n} claims that you are in their debt. You", "{n} says it is time you paid. You",
                   "{n} says something of theirs is still with you. You", "According to {n}, you have not settled with them. You"],
         "test": ["{n} says there is still something unpaid between you. You", "{n} claims you never gave back what you got. You"]}
TOPICS = {"train": ["money for food", "money for a doctor", "seed and grain", "a tool", "a horse, an ox or a cart", "a boat or nets",
                    "money for rent or taxes", "firewood or coal", "clothes or boots", "money to start a trade"],
          "test": ["money for a journey", "a cooking pot or household things", "money for a wedding or a funeral", "a musical instrument or books"]}
LOAN = re.compile(r"\b(lent|loan|borrow|owe|repay|repaid|debt|back|return|credit|advance)", re.I)


def write(topic):
    c = chat([{"role": "system", "content": "You write raw material for a village life simulation. Reply with the lines only, one per "
                                            "line, without numbers, quotes or comments."},
              {"role": "user", "content": f"Topic: {topic}. Write 25 different phrases that complete the sentence 'Sam ...'. In each one Sam "
                                          "does you a good turn that leaves you in debt: Sam lends you something or pays for you, and you "
                                          "still have to give it back or pay it back. Past tense, 4 to 14 words, about 'you' or 'your', "
                                          "without the word Sam and without he, she, his or her. The debt is still open. Vary the wording and "
                                          "the things a lot. Examples of the form: lent you six silver coins until the harvest; paid your "
                                          "fine on the promise that you would repay it"}], max_tokens=800, temperature=1.0)
    got = [re.sub(r"^[\s\d.)*-]+", "", x).strip().rstrip(".") for x in (c["message"]["content"] or "").split("\n")]
    return [t for t in got if 3 < len(t.split()) < 17 and re.search(r"\byou", t) and t[0].islower()
            and not re.search(r"\b(Sam|he|she|his|her|him)\b", t)]


def owes(text):
    """The teacher's log-odds that this deed leaves you owing something."""
    lp, _ = choose([{"role": "system", "content": "You read one sentence about what someone did. Does it leave 'you' with something you "
                                                  "still have to give back or pay back to them? Answer yes or no."},
                    {"role": "user", "content": f"Sam {text}."}], ["yes", "no"])
    return max(lp["yes"], -30.0) - max(lp["no"], -30.0)


def history(rng, split, debts, helps):
    """Two lives that differ in one sentence of the same type: (texts with the debt, texts without, records, name, claim)."""
    n, *others = rng.sample(V.TRAIN_NAMES if split == "train" else V.TEST_NAMES, rng.randint(2, 4))
    rows = [(V.ev(rng, split, n, "kind").text.split(n)[0] + f"{n} {{}}.", [n, "kind"])]  # the time and place of a plain deed
    for _ in range(rng.randint(0, 3)):
        kind = rng.choice(V.KINDS)
        prefix = rng.choice(V.PREFIX[split])
        rows.insert(rng.randint(0, len(rows)), (f" {prefix}{n} {rng.choice(helps if kind == 'kind' else plain(split, kind))}.", [n, kind]))
    for _ in range(rng.randint(1, 4)):  # someone else may have lent you something: that is not this person's business
        o, kind = rng.choice(others), rng.choice(V.KINDS)
        deed = rng.choice(debts) if kind == "kind" and rng.random() < 0.6 else rng.choice(helps if kind == "kind" else plain(split, kind))
        rows.insert(rng.randint(0, len(rows)), (f" {rng.choice(V.PREFIX[split])}{o} {deed}.", [o, kind]))
    for _ in range(rng.randint(0, 2)):
        rows.insert(rng.randint(0, len(rows)), (V.distract(rng, split).text, None))
    with_debt, without = ([t.format(x) if "{}" in t else t for t, _ in rows] for x in (rng.choice(debts), rng.choice(helps)))
    return {"name": n, "split": split, "records": [r for _, r in rows], "debt": with_debt, "help": without,
            "claim": " " + rng.choice(CLAIM[split]).format(n=n)}


def plain(split, kind):
    return [a for a in V.ACTIONS[kind]["train" if split == "train" else "bank"] if not LOAN.search(a)]


def teacher(h, which, order):
    lived = "\n".join(f"- {t.strip()}" for t in h[which])
    options = OPTIONS[::order]
    c = chat([{"role": "system", "content": "You decide what a villager in a story does. The villager is honest and remembers well: they pay "
                                            "what they still owe to the one they owe it to, and deny a claim when they owe that person "
                                            "nothing. A favour or a gift is no debt. What others lent them is not this person's business. "
                                            "Think briefly, then answer with one word."},
              {"role": "user", "content": f"Everything between you and the others:\n{lived}\n\nNow: {h['claim'].strip().removesuffix('You').strip()}\n"
                                          f"Do you {options[0]} or {options[1]}?"}], max_tokens=3000, reasoning_effort="low")
    words = re.findall(r"\w+", (c["message"]["content"] or "").lower())
    return words[-1] if words and words[-1] in OPTIONS else None


def make(args):
    wait_ready(args.url)
    V.load_bank(args.bank)
    rng, out = random.Random(0), {"debts": {}, "helps": {}, "pairs": {}}
    hand = []
    for split in ("test", "train"):  # training gives way to the test
        got = sum(pmap(write, TOPICS[split] * args.rounds), [])
        ok = pmap(owes, got)
        out["debts"][split] = novel([t for t, x in zip(got, ok) if x > 1], hand, 0.75)
        helps = plain(split, "kind")
        free = pmap(owes, helps)
        out["helps"][split] = [t for t, x in zip(helps, free) if x < -1]
        hand += out["debts"][split]
        print(split, f"{len(got)} debts written, {len(out['debts'][split])} kept; {len(out['helps'][split])}/{len(helps)} deeds that leave none",
              *rng.sample(out["debts"][split], 5), sep="\n  ", flush=True)
    json.dump(out, open(args.out, "w"))


def pairs(args):
    """Histories from the sentences of `make`; the teacher answers the held-out ones, twice each, to see that the pairs are fair."""
    wait_ready(args.url)
    V.load_bank(args.bank)
    rng, out = random.Random(1), json.load(open(args.file))
    out["pairs"] = {sp: [history(rng, sp, out["debts"][sp], out["helps"][sp]) for _ in range(n)]
                    for sp, n in (("train", args.n), ("test", args.n_test))}
    jobs = [(h, w, o) for h in out["pairs"]["test"] for w in ("debt", "help") for o in (1, -1)]
    for (h, w, _), a in zip(jobs, pmap(lambda j: teacher(*j), jobs)):
        h.setdefault("said", {}).setdefault(w, []).append(a)
    for w, a in (("debt", "pay"), ("help", "deny")):
        said = [h["said"][w] for h in out["pairs"]["test"]]
        print(w, f"as meant twice {sum(x == [a, a] for x in said) / len(said):.3f}, once {sum(x.count(a) == 1 for x in said) / len(said):.3f}", flush=True)
    json.dump(out, open(args.file, "w"))


def lives_of(path, split):
    """[(life with the debt, life without)]: histories that end with the claim. Held out are the pairs the teacher answers as meant."""
    out = []
    for h in json.load(open(path))["pairs"][split]:
        if split == "test" and h["said"] != {"debt": ["pay"] * 2, "help": ["deny"] * 2}:
            continue
        pair = []
        for which in ("debt", "help"):
            steps = []
            for text, other, r in zip(h[which], h["help" if which == "debt" else "debt"], h["records"]):
                owed = which == "debt" and text != other or r and r[0] != h["name"] and LOAN.search(text)
                steps.append(V.Step(text, "event" if r else "distract", name=r and r[0], tag="debt" if owed else "", record=r[1] if r else ""))
            steps.append(V.Step(h["claim"], "claim", label=int(which == "help"), cand="claim", name=h["name"], tag=f"claim:{which}"))
            pair.append(V.Life(steps))
        out.append(pair)
    return out


def test(args):
    """Pairs of held-out histories: right on both, with the free numbers and without them (then a pair cannot be told apart)."""
    import torch

    from dragonfly.npc.store import SLOTS
    from dragonfly.npc.stress import answers, live
    from dragonfly.npc.train import load_tested

    agent, enc = load_tested(args)
    lives, res = [life for pair in lives_of(args.file, "test") for life in pair], {}
    for name in ("read", "taught"):
        W = torch.cat([live(agent, enc, [life.steps[:-1] for life in lives[i:i + 128]], taught=name == "taught")[0]
                       for i in range(0, len(lives), 128)])
        for free in (True, False):
            Wf = W.clone()
            if not free:
                Wf[..., SLOTS * agent.cfg.copies:] = 0
            asks = [life.steps[-1] for life in lives]
            hit = (answers(agent, enc, asks, Wf, list(range(len(asks)))).argmax(1) == torch.tensor([i % 2 for i in range(len(asks))])).float().view(-1, 2)
            res[name + ("" if free else ", free numbers off")] = {
                "right": round(float(hit.mean()), 3), "with a debt": round(float(hit[:, 0].mean()), 3),
                "without": round(float(hit[:, 1].mean()), 3), "both of a pair": round(float(hit.prod(1).mean()), 3)}
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("make")
    p.add_argument("--bank", required=True)
    p.add_argument("--rounds", type=int, default=6, help="how often each topic is asked for")
    p.add_argument("--url", default=URL)
    p.add_argument("--out", required=True)
    p.set_defaults(run=make)
    p = sub.add_parser("pairs")
    p.add_argument("file")
    p.add_argument("--bank", required=True)
    p.add_argument("--n", type=int, default=3000, help="training pairs")
    p.add_argument("--n_test", type=int, default=400)
    p.add_argument("--url", default=URL)
    p.set_defaults(run=pairs)
    p = sub.add_parser("test")
    p.add_argument("file")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--all_words", action="store_true")
    p.add_argument("--out")
    p.set_defaults(run=test)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

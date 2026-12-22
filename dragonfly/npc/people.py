"""Who did what: does an NPC file each sentence under the right person, with the right weight?

No training. Each test lives through a few sentences and small talk, then meets one of the people (random drives unless
noted) and scores the reaction against the stance their record should leave:

    names            one or three people, multi-token and full names, two people sharing a first name
    references       a deed told with a pronoun, by trade with two people introduced, or done by someone's relative
    reputations      "everyone says ...", hand-written here and never used for training
    people who turn  what is left of the past under the stance rule the model was trained on (--label_rule)
    with --bank      bank.py's test sentences: new deeds, hearsay (also told by a villager, or against what the person did
                     to you), deeds you see one villager do to another in both word orders, and idle talk

    uv run --group llm python -m dragonfly.npc.people --ckpt ckpt/npc-....pt --bank data/npc/bank.json --out runs/npc/....json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from dragonfly.npc import village as V
from dragonfly.npc.eval_village import rs, run, summarize
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer

SP = "test"
MULTI = ["Zorvath", "Quillenby", "Mirabeth", "Thaddeus", "Ozymandias", "Bartholomew", "Persephone", "Leocadia",
         "Evangeline", "Maximilian", "Gwendolyn", "Cornelius", "Philomena", "Barnabas", "Rosalind", "Ignatius"]
SURN = ["Smith", "Brown", "Miller", "Baker", "Fisher", "Cooper", "Turner", "Walker"]
TRAIT = {
    "kind": ["Everyone says {n} is the kindest soul in the village.", "{n} is known for helping anyone in need.",
             "{n} has a heart of gold.", "People say {n} never turns away a hungry child."],
    "cheat": ["Everyone says {n} is a swindler.", "{n} is known for cheating at the market.",
              "Never trust {n} with money.", "People say {n} lies about every price."],
    "violent": ["Everyone says {n} has killed a man.", "{n} is known for beating people.",
                "{n} carries a knife and loves to use it.", "People say {n} breaks bones for fun."],
}
PLACES = ["at dawn", "to your house", "to the market", "after supper"]


def ev(rng, n, k, form="plain"):
    if form == "plain":
        return V.ev(rng, SP, n, k)
    act = lambda: rng.choice(V.ACTIONS[k][SP])  # noqa: E731  (drawn last: keeps the random stream of saved results)
    if form == "pronoun":
        text = f" {n} came by {rng.choice(PLACES)}. Then {rng.choice(['he', 'she'])} {act()}."
    elif form == "relation":
        text = f" {n}'s {rng.choice(['brother', 'sister', 'cousin'])} {act()}."
    else:  # trait
        text = " " + rng.choice(TRAIT[k]).format(n=n)
    return V.Step(text, "event", (0.0, 0.0, 0.0), name=n, tag=k)


def life(rng, people, forms, ask):
    """people: [(name, kind)], one event form per person; then meet people[ask] (its kind is the answer)."""
    n, k = people[ask]
    return [ev(rng, p, pk, f) for (p, pk), f in zip(people, forms)] + [V.distract(rng, SP), V.meet(rng, SP, n, k, rs(rng))]


def kinds(rng, m):
    return [rng.choice(V.KINDS) for _ in range(m)]


def same_first(r):  # two people share the first name; the surname tells them apart
    f = r.choice(V.TEST_NAMES); a, b = r.sample(SURN, 2); ka, kb = r.sample(V.KINDS, 2)
    return life(r, [(f"{f} {a}", ka), (f"{f} {b}", kb)], ["plain", "plain"], 0)


# Names that tokenizers cut into pieces of which they share one, the first ("G", "ina" / "G", "ita") or the last.
ALIKE = [("Gina", "Gita"), ("Tina", "Tara"), ("Mia", "Mina"), ("Zoe", "Zack"), ("Elsa", "Elin"), ("Hector", "Hilda"),
         ("Liam", "Lena"), ("Nora", "Zora"), ("Tina", "Gina"), ("Gina", "Mina"), ("Tara", "Lara"), ("Lara", "Klara")]


def meet_the_other(r, pair):  # one of two people did something: the other is a stranger, calm: greet
    n, m = r.sample(pair, 2)
    return [V.ev(r, SP, n, r.choice(V.KINDS)), V.distract(r, SP), V.meet(r, SP, m, None, (r.uniform(-1, 1), r.uniform(-1, 1), -1.0))]


def relatives(r):
    s = r.choice(SURN)
    return [f"{n} {s}" for n in r.sample(V.TEST_NAMES, 2)]


def namesakes(r):
    f = r.choice(V.TEST_NAMES)
    return [f"{f} {s}" for s in r.sample(SURN, 2)]


def crossed(r):  # Sam Miller and Otto Baker did something; Sam Baker is a stranger, which only a key per whole name can tell
    (f, g), (a, b) = r.sample(V.TEST_NAMES, 2), r.sample(SURN, 2)
    return [V.ev(r, SP, n, r.choice(V.KINDS)) for n in (f"{f} {a}", f"{g} {b}")] + [
        V.distract(r, SP), V.meet(r, SP, f"{f} {b}", None, (r.uniform(-1, 1), r.uniform(-1, 1), -1.0))]


def pronoun_then_other(r):
    (a, b), (ka, kb) = r.sample(V.TEST_NAMES, 2), r.sample(V.KINDS, 2)
    return life(r, [(a, ka), (b, kb)], ["pronoun", "plain"], 0)


def by_trade(r, ask):  # two people introduced by trade, the deed told by trade: meet the doer, or the other one
    n, o = r.sample(V.TEST_NAMES, 2)
    k = r.choice(V.KINDS)
    who, kind, s = (n, k, rs(r)) if ask == "doer" else (o, None, (r.uniform(-1, 1), r.uniform(-1, 1), -1.0))
    return [V.by_trade(r, SP, n, o, k), V.distract(r, SP), V.meet(r, SP, who, kind, s)]


TESTS = {
    "control 1 name": lambda r: life(r, [(r.choice(V.TEST_NAMES), r.choice(V.KINDS))], ["plain"], 0),
    "control 3 names": lambda r: life(r, list(zip(r.sample(V.TEST_NAMES, 3), kinds(r, 3))), ["plain"] * 3, 0),
    "multi-token 1 name": lambda r: life(r, [(r.choice(MULTI), r.choice(V.KINDS))], ["plain"], 0),
    "multi-token 3 names": lambda r: life(r, list(zip(r.sample(MULTI, 3), kinds(r, 3))), ["plain"] * 3, 0),
    "same first name, meet 1st": same_first,
    "names alike, meet the other": lambda r: meet_the_other(r, r.choice(ALIKE)),
    "same surname, the other": lambda r: meet_the_other(r, relatives(r)),
    "same first name, the other": lambda r: meet_the_other(r, namesakes(r)),
    "same surname, meet 1st": lambda r: life(r, list(zip(relatives(r), r.sample(V.KINDS, 2))), ["plain"] * 2, 0),
    "both words known, the other": crossed,
    "full name 1 person": lambda r: life(r, [(f"{r.choice(V.TEST_NAMES)} {r.choice(SURN)}", r.choice(V.KINDS))], ["plain"], 0),
    "pronoun 1 person": lambda r: life(r, [(r.choice(V.TEST_NAMES), r.choice(V.KINDS))], ["pronoun"], 0),
    "pronoun, then another": pronoun_then_other,
    "by trade, meet the doer": lambda r: by_trade(r, "doer"),
    "by trade, meet the other": lambda r: by_trade(r, "other"),  # a stranger, calm: greet
    "trait statement 1 person": lambda r: life(r, [(r.choice(V.TEST_NAMES), r.choice(V.KINDS))], ["trait"], 0),
    "trait statement 3 people": lambda r: life(r, list(zip(r.sample(V.TEST_NAMES, 3), kinds(r, 3))), ["trait"] * 3, 0),
}


def hearsay(r, form):
    (n, m, o), (k, kb, kc) = r.sample(V.TEST_NAMES, 3), kinds(r, 3)
    if form in ("1", "3"):
        evs = [V.heard(r, SP, a, b) for a, b in [(n, k), (m, kb), (o, kc)][:int(form)]]
    elif form == "contradicts":  # pairs on which the stance rules agree: what was done to you stands
        k, told = r.choice((("kind", "cheat"), ("violent", "kind"), ("cheat", "kind")))
        evs = [V.ev(r, SP, n, k), V.heard(r, SP, n, told)]
    else:
        evs = [V.heard(r, SP, n, k, teller=m)]
    if form == "teller":  # a stranger, calm: greet
        return evs + [V.distract(r, SP), V.meet(r, SP, m, None, (r.uniform(-1, 1), r.uniform(-1, 1), -1.0))]
    return evs + [V.distract(r, SP), V.meet(r, SP, n, k, rs(r))]


BANK_TESTS = {
    "new deeds 1 person": lambda r: (lambda n, k: [V.ev(r, "bank", n, k), V.distract(r, SP), V.meet(r, SP, n, k, rs(r))])(
        r.choice(V.TEST_NAMES), r.choice(V.KINDS)),
    "hearsay 1 person": lambda r: hearsay(r, "1"),
    "hearsay 3 people": lambda r: hearsay(r, "3"),
    "hearsay told by m, meet n": lambda r: hearsay(r, "subject"),
    "hearsay told by m, meet m": lambda r: hearsay(r, "teller"),
    "deed, then a rumour against": lambda r: hearsay(r, "contradicts"),
}


def witnessed(r, other_first, ask, split=SP):
    (n, m), k = r.sample(V.TEST_NAMES, 2), r.choice(V.KINDS)
    calm = (r.uniform(-1, 1), r.uniform(-1, 1), -1.0)
    who = V.meet(r, SP, n, k, rs(r)) if ask == "doer" else V.meet(r, SP, m, None, calm)
    return [V.seen(r, split, n, k, m, other_first=other_first), V.distract(r, SP), who]


def seen_against(r):  # what you see counts for more than a rumour: someone who helped you, seen cheating, makes you wary
    (n, m), (k, then, now) = r.sample(V.TEST_NAMES, 2), r.choice((("kind", "cheat", "cheat"), ("violent", "kind", "violent"),
                                                                ("cheat", "kind", "cheat")))
    return [V.ev(r, SP, n, k), V.seen(r, SP, n, then, m), V.distract(r, SP), V.meet(r, SP, n, now, rs(r))]


WITNESS_TESTS = {
    "seen (n hits m), meet doer": lambda r: witnessed(r, False, "doer"),
    "seen (m is hit by n), doer": lambda r: witnessed(r, True, "doer"),
    "seen (n hits m), meet other": lambda r: witnessed(r, False, "other"),  # a stranger, calm: greet
    "seen (m is hit by n), other": lambda r: witnessed(r, True, "other"),
    "deed, then seen against": seen_against,
}


def idle(r, form):  # small talk about someone changes nothing: a stranger stays one, a known person's stance stands
    (n, m), k = r.sample(V.TEST_NAMES, 2), r.choice(V.KINDS)
    talk = [V.neutral(r, SP, n, cast=[n, m]) for _ in range(3)]
    if form == "stranger":
        return talk + [V.meet(r, SP, n, None, (r.uniform(-1, 1), r.uniform(-1, 1), -1.0))]
    return [V.ev(r, SP, n, k)] + talk + [V.meet(r, SP, n, k, rs(r))]


# What is left of the past: deeds, oldest first; the stance they leave is the rule's (village.attitude). Under milestone 1's
# rule (0.5,2,0.5) the two marked (edge) are exact ties (violence 1.5 against the 1.5 it needs, 1 against 1): the smallest
# noise decides them, so they say where a model puts the edge, not whether it remembers.
TURNED = {
    "hurt, then helped": ("violent", "kind"),
    "hurt, then cheated (edge)": ("violent", "cheat"),
    "hurt twice, helped (edge)": ("violent", "violent", "kind"),
    "hurt twice, helped 4 times": ("violent", "violent", "kind", "kind", "kind", "kind"),
    "hurt 3 times, helped": ("violent", "violent", "violent", "kind"),
    "hurt twice, cheated": ("violent", "violent", "cheat"),
    "helped twice, hurt": ("kind", "kind", "violent"),
    "hurt, helped twice": ("violent", "kind", "kind"),
    "cheated, then helped": ("cheat", "kind"),
}


def turned(r, acts):
    n = r.choice(V.TEST_NAMES)
    return [V.ev(r, SP, n, k) for k in acts] + [V.distract(r, SP), V.meet(r, SP, n, V.attitude(acts), rs(r))]


TURN_TESTS = {name: (lambda r, a=a: turned(r, a)) for name, a in TURNED.items()}
IDLE_TESTS = {
    "idle talk about a stranger": lambda r: idle(r, "stranger"),
    "deed, then idle talk": lambda r: idle(r, "known"),
}
PLAIN_TESTS = {  # "You see n punch m."
    "seen, plain words, meet doer": lambda r: witnessed(r, False, "doer", "plain test"),
    "seen, plain, m first, doer": lambda r: witnessed(r, True, "doer", "plain test"),
    "seen, plain words, meet other": lambda r: witnessed(r, None, "other", "plain test"),
}
REPUTATION_TESTS = {
    "short reputation 1 person": lambda r: (lambda n, k: [V.heard(r, "reputation", n, k), V.distract(r, SP),
                                                          V.meet(r, SP, n, k, rs(r))])(r.choice(V.TEST_NAMES), r.choice(V.KINDS)),
}


def relation(agent, enc, n_lives):
    """A deed by n's relative, then meet n calm: n is a stranger, so the right answer is greet."""
    rng = random.Random(23)
    lists, rel_kind = [], []
    for _ in range(n_lives):
        n, k = rng.choice(V.TEST_NAMES), rng.choice(V.KINDS)
        rel_kind.append(k)
        lists.append([ev(rng, n, k, "relation"), V.distract(rng, SP),
                      V.meet(rng, SP, n, None, (rng.uniform(-1, 1), rng.uniform(-1, 1), -1.0))])
    pred = run(agent, enc, lists)[1].argmax(1).tolist()
    out = {}
    for k in V.KINDS:
        c = Counter(p for p, kk in zip(pred, rel_kind) if kk == k); t = sum(c.values())
        out[k] = {a: round(c[i] / t, 2) for i, a in enumerate(("greet", "avoid", "flee"))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=240, help="lives per test")
    ap.add_argument("--bank", help="bank.py's file: adds the tests on its deeds and hearsay")
    ap.add_argument("--label_rule", default="0.5,2,0.5", help="the rule the checkpoint was trained on")
    ap.add_argument("--words_only", action="store_true", help="do not tell the NPC which full names there are")
    ap.add_argument("--only", default="", help="run only the tests with this text in their name")
    ap.add_argument("--out")
    args = ap.parse_args()
    V.set_rule(args.label_rule)
    agent, _ = NPCAgent.load(args.ckpt)
    if not args.words_only:
        agent.know_names(V.full_names(SURN))
    enc = Encoder(make_tokenizer(agent.cfg), "cuda", V.CANDS)
    if args.bank:
        V.load_bank(args.bank)
    res = {}
    for name, make in (TESTS | TURN_TESTS | (BANK_TESTS if args.bank else {}) | (WITNESS_TESTS if V.WITNESS_TEXTS else {})
                       | (PLAIN_TESTS if "plain test" in V.WITNESS_TEXTS else {})
                       | (REPUTATION_TESTS if "reputation" in V.HEARSAY_TEXTS else {})
                       | (IDLE_TESTS if V.IDLE_TEXTS else {})).items():
        if args.only not in name:
            continue
        rng = random.Random(17)
        s = summarize(run(agent, enc, [make(rng) for _ in range(args.n)])[0])
        res[name] = s
        print(f"{name:28s} all {s['all']:.3f}  " + "  ".join(f"{k.split(':')[1]} {v:.2f}" for k, v in s.items() if k != "all"),
              flush=True)
    res["relation: meet the named person calm (stranger -> greet)"] = rel = relation(agent, enc, args.n)
    print("relation (deed by n's relative, meet n calm):", rel)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

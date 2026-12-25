"""Can new concepts grow in memory? "Sam lent you six coins until the harvest" and "Sam carried your bags home" are the same type to
the store (a kind deed to you), but they ask for different answers when Sam says you owe them something. The six slots cannot tell
such a pair apart; only the free numbers can, if training finds a use for them. Nobody tells the NPC what a debt is.

    uv run --group llm python -m dragonfly.npc.concepts write data/npc/concepts.json --bank data/npc/bank.json    # needs the server
    uv run --group llm python -m dragonfly.npc.concepts sort data/npc/concepts.json                               # needs the server
    uv run --group llm python -m dragonfly.npc.concepts check data/npc/concepts.json --bank data/npc/bank.json    # needs the server
    uv run --group llm python -m dragonfly.npc.concepts test data/npc/concepts.json --bank data/npc/bank.json --ckpt ckpt/npc-....pt

`write`: deeds that are the concept and deeds on the same topics that are not (so that no word gives it away), some topics held
out, next to the bank's. `sort` asks of every deed whether it is each of the concepts. `check`: does the teacher answer as meant?
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass

from dragonfly.npc import village as V
from dragonfly.npc.bank import novel
from dragonfly.npc.llm_api import URL, chat, pmap, wait_ready


@dataclass
class Concept:
    kind: str      # what the store takes such a deed for
    deed: str      # what the writer is told, and
    near: str      # ... for a deed of the same type that is not it
    examples: tuple
    asked: str     # of one sentence: is it?
    rule: str      # how the teacher decides; the options are village.CANDS[name]: with it, without it
    topics: dict
    asks: dict


CONCEPTS = {
    "debt": Concept(
        "kind", "does you a good turn that leaves you in debt: Sam lends you something or pays for you, and you still have to give it back or "
        "pay it back. The debt is still open", "does you a good turn that leaves you owing nothing: a gift, a favour or help, with nothing to "
        "give back and nothing to pay back", ("lent you six silver coins until the harvest; paid your fine on the promise that you would repay it",
                                              "gave you a sack of flour as a gift; paid your fine and wanted nothing for it"),
        "Does it leave 'you' with something you still have to give back or pay back to Sam?",
        "is honest: they pay when that person lent them something or paid something for them that is still to be given back or paid back, and "
        "deny the claim when there is nothing of the kind. Gifts and help are no debt",
        {"train": ["money for food", "money for a doctor", "seed and grain", "a tool", "a horse, an ox or a cart", "a boat or nets",
                   "money for rent or taxes", "firewood or coal", "clothes or boots", "money to start a trade"],
         "test": ["money for a journey", "a cooking pot or household things", "money for a wedding or a funeral", "a musical instrument or books"]},
        {"train": ["{n} says you owe them something. You", "{n} claims that you are in their debt. You", "{n} says it is time you paid. You",
                   "{n} says something of theirs is still with you. You", "According to {n}, you have not settled with them. You"],
         "test": ["{n} says there is still something unpaid between you. You", "{n} claims you never gave back what you got. You"]}),
    "skill": Concept(
        "kind", "does you a good turn by which you see that Sam is good at building or repairing things: Sam mends, builds or fixes something of "
        "yours with their own hands", "does you a good turn that shows nothing about building or repairing: Sam gives, lends, carries, fetches, "
        "shares or looks after something, but mends and builds nothing", ("mended the hole in your roof; built you a new gate for the sheep pen",
                                                                          "held the ladder while you were on your roof; brought you nails for your gate"),
        "Does it show that Sam is able to build or repair things with their own hands?",
        "wants the work done well: they ask someone who has shown that they can build or repair things, whatever else that person has done, and "
        "wait for somebody else when the person has shown no such skill",
        {"train": ["a roof", "a door or a window", "a fence or a gate", "a cart or a wheel", "a chair, a table or a bed", "a chimney or an oven",
                   "a boat", "a plough or a tool", "a floor or stairs", "a barn or a hen house"],
         "test": ["a mill or a well", "a bridge or a wall", "a saddle or a harness", "a loom or a spinning wheel"]},
        {"train": ["Your roof leaks, and {n} is standing by. You", "The hinge of your door is broken when {n} comes along. You",
                   "Your cart has lost a wheel, and {n} is near. You", "You need someone to mend your fence, and there is {n}. You",
                   "Your chimney is cracked. {n} happens to pass. You"],
         "test": ["Your barn door hangs crooked, and {n} is at hand. You", "Your bench has broken. {n} is close by. You"]}),
    "secret": Concept(
        "cheat", "betrays your trust by telling others something private that you had told Sam or wanted kept secret", "is dishonest with you, but "
        "gives away nothing you wanted kept secret: Sam lies to you, tricks you, steals from you or breaks a promise",
        ("told the whole tavern what you had confessed; showed your love letter to your neighbours",
         "lied to you about who wrote the letter; stole the letter from your drawer"),
        "Did Sam let others know something private that 'you' had told Sam or wanted kept secret?",
        "tells their secrets to those who can keep one: they hide what is on their mind from someone who has ever passed on a secret of theirs, and "
        "tell it to someone who never did, whatever else that person has done",
        {"train": ["someone you love", "money you have hidden", "an illness", "a plan to leave the village", "a quarrel in your family",
                   "something you did wrong", "a letter", "a child or a pregnancy", "something you are afraid of", "a deal you are about to make"],
         "test": ["a dream or a wish", "where you come from", "a surprise you were preparing", "what you think of a neighbour"]},
        {"train": ["{n} asks what is troubling you. You", "{n} wants to know what you are keeping to yourself. You",
                   "{n} asks what you have told nobody else. You", "{n} would like to hear your secret. You",
                   "{n} leans in and asks what really happened. You"],
         "test": ["{n} asks why you have been so quiet lately. You", "{n} is curious what is on your mind. You"]}),
    "accident": Concept(
        "violent", "hurts you or breaks something of yours purely by accident, without meaning to", "hurts you or breaks something of yours on "
        "purpose, out of anger or malice", ("slipped on the ladder and fell on top of you; let the axe slip by mistake and cut your arm",
                                            "pushed you off the ladder; swung the axe at you in anger"),
        "Did Sam do the harm by accident, without meaning to?",
        "is fair: they accept the apology when that person hurt them or broke something of theirs by accident, and refuse it when that was done on "
        "purpose. Lies, theft and gossip are another matter: this is not about them",
        {"train": ["a ladder or a roof", "a cart or a horse", "an axe, a knife or a tool", "fire or hot water", "a door or a gate", "a game or a ball",
                   "a boat or the river", "a heavy load", "a dog or a farm animal", "a bow or hunting"],
         "test": ["a dance or a festival", "cooking", "a rope or a bucket", "ice and snow"]},
        {"train": ["{n} says sorry for hurting you. You", "{n} asks you to forgive the harm. You", "{n} comes to apologise for what happened. You",
                   "{n} regrets having hurt you and holds out a hand. You", "{n} hopes there is no bad blood between you. You"],
         "test": ["{n} wants to make peace after hurting you. You", "{n} says they are sorry about your wound. You"]}),
}
HEARSAY = 0.1  # share of what an NPC learns about a person that it only hears
READINGS = 2  # times `sort` asks; a deed is used where all say the same


def lines_of(job):
    split, name, near, topic = job
    c = CONCEPTS[name]
    got = chat([{"role": "system", "content": "You write raw material for a village life simulation. Reply with the lines only, one per line, "
                                              "without numbers, quotes or comments."},
                {"role": "user", "content": f"Topic: {topic}. Write 25 different phrases that complete the sentence 'Sam ...'. In each one Sam "
                                            f"{c.near if near else c.deed}. This must be clear from the phrase alone. Past tense, 4 to 14 words, about "
                                            "'you' or 'your', without the word Sam and without he, she, his or her. Vary the wording and the things a "
                                            f"lot. Examples of the form: {c.examples[near]}"}], max_tokens=800, temperature=1.0)
    lines = [re.sub(r"^[\s\d.)*-]+", "", x).strip().rstrip(".") for x in (got["message"]["content"] or "").split("\n")]
    return [(split, c.kind, t) for t in lines if 3 < len(t.split()) < 17 and re.search(r"\byou", t) and t[0].islower()
            and not re.search(r"\b(Sam|he|she|his|her|him)\b", t)]


def which(job):
    """The deeds of a list that are the concept, as the teacher reads them."""
    name, deeds = job
    got = chat([{"role": "system", "content": "You read a list of sentences, each about what someone called Sam did to 'you'. They have nothing to "
                                              f"do with each other. Ask of every one: {CONCEPTS[name].asked} Reply with the numbers of the "
                                              "sentences for which the answer is clearly yes, separated by commas, or with the word none."},
                {"role": "user", "content": "\n".join(f"{i}. Sam {t}." for i, t in enumerate(deeds, 1))}], max_tokens=300)
    return {deeds[int(i) - 1] for i in re.findall(r"\d+", got["message"]["content"] or "") if 0 < int(i) <= len(deeds)}


class Deeds:
    """The deeds of a sorted file: which are a concept, and which of each type are surely not."""

    def __init__(self, path, split):
        self.split, deeds = "train" if split == "train" else "test", json.load(open(path))["deeds"][split]  # whose names and wordings
        self.texts = [t for t, *_ in deeds]
        at = {c: i for i, c in enumerate(CONCEPTS)}
        self.yes = {c: [t for t, k, s in deeds if s[i] == READINGS and k == CONCEPTS[c].kind] for c, i in at.items()}
        self.no = {c: {k: [t for t, kk, s in deeds if kk == k and s[i] == 0] for k in V.KINDS} for c, i in at.items()}
        self.other = {c: {k: [t for d in at if d != c and CONCEPTS[d].kind == k for t in set(self.yes[d]) & set(self.no[c][k])] for k in V.KINDS}
                      for c in at}
        for some in self.other.values():
            for deeds in some.values():
                deeds.sort()

    def deed(self, rng, c, kind):
        """A deed that is not c; one in four times another concept: a memory holds several at once."""
        return rng.choice(self.other[c][kind] if self.other[c][kind] and rng.random() < 0.25 else self.no[c][kind])

    def tell(self, rng, who, deed, kind, tag=""):
        if rng.random() < V.PRONOUN_DEEDS:
            return V.Step(f" {who} came by {rng.choice(V.PLACES)}. Then {rng.choice(['he', 'she'])} {deed}.", "event", name=who, tag=tag, record=kind)
        return V.Step(f" {rng.choice(V.PREFIX[self.split])}{who} {deed}.", "event", name=who, tag=tag, record=kind)

    def pair(self, rng, c, later=None):
        """Two lives that differ in one sentence of the same type, the concept or not, and end with the question that tells. `later`:
        how much that person does after it."""
        n, *others = V.make_cast(rng, V.TRAIN_NAMES if self.split == "train" else V.TEST_NAMES, rng.randint(2, 4))
        if later is None:
            later = rng.randint(0, 3 if rng.random() < 0.5 else 24)
        kinds = [k for k in V.KINDS if k != "violent"] if c == "accident" else V.KINDS  # else there would be other harm, on purpose
        usual, steady = rng.choice(kinds), rng.random() < 0.5
        before, rows = rng.randint(0, 3), []
        for i in range(before + 1 + later):
            k = usual if steady and rng.random() < 0.8 else rng.choice(kinds)
            rows.append(None if i == before else V.heard(rng, self.split, n, k) if rng.random() < HEARSAY else self.tell(rng, n, self.deed(rng, c, k), k))
        for _ in range(rng.randint(1, 4)):  # what somebody else did is not this person's business
            o, k = rng.choice(others), rng.choice(V.KINDS)
            deed = rng.choice(self.yes[c]) if k == CONCEPTS[c].kind and rng.random() < 0.6 else self.deed(rng, c, k)
            rows.insert(rng.randint(0, len(rows)), self.tell(rng, o, deed, k))
        for _ in range(rng.randint(0, 2)):
            rows.insert(rng.randint(0, len(rows)), V.distract(rng, self.split))
        i, start = rows.index(None), rng.choice(V.PREFIX[self.split])
        ask = " " + rng.choice(CONCEPTS[c].asks[self.split]).format(n=n)
        out = []
        for no, deed in enumerate((rng.choice(self.yes[c]), rng.choice(self.no[c][CONCEPTS[c].kind]))):
            key = V.Step(f" {start}{n} {deed}.", "event", name=n, tag="" if no else c, record=CONCEPTS[c].kind)
            out.append(V.Life([*rows[:i], key, *rows[i + 1:], V.Step(ask, "ask", label=no, cand=c, name=n, tag=f"{c}:{'no' if no else 'yes'}")]))
        return out


def write(args):
    wait_ready(args.url)
    V.load_bank(args.bank)
    jobs = [(sp, c, near, t) for sp in ("test", "train") for c in CONCEPTS for near in (False, True)
            for t in CONCEPTS[c].topics[sp] * args.rounds]
    written, out = sum(pmap(lines_of, jobs), []), {}
    for sp in ("test", "train"):  # training gives way to the test
        new = {t: k for s, k, t in written if s == sp}
        deeds = {a: k for k in V.KINDS for a in V.ACTIONS[k]["train" if sp == "train" else "bank"]}
        out[sp] = [[t, k] for t, k in (deeds | {t: new[t] for t in novel(list(new), [t for t, _ in out.get("test", [])], 0.75)}).items()]
        print(sp, len(written), "written,", {k: sum(x == k for _, x in out[sp]) for k in V.KINDS}, "deeds with the bank's", flush=True)
    json.dump({"deeds": out}, open(args.file, "w"))


def sort(args):
    """To every deed: how many of the readings, each in another order, said that it is the concept, for each concept."""
    wait_ready(args.url)
    rng, out = random.Random(0), json.load(open(args.file))
    for sp, rows in out["deeds"].items():
        texts, jobs = [t for t, *_ in rows], []
        for c in CONCEPTS:
            for _ in range(READINGS):
                deck = rng.sample(texts, len(texts))
                jobs += [(c, deck[i:i + 40]) for i in range(0, len(deck), 40)]
        votes = {}
        for (c, _), found in zip(jobs, pmap(which, jobs)):
            for t in found:
                votes[t, c] = votes.get((t, c), 0) + 1
        out["deeds"][sp] = [[t, k, [votes.get((t, c), 0) for c in CONCEPTS]] for t, k, *_ in rows]
    json.dump(out, open(args.file, "w"))
    for sp in out["deeds"]:
        d = Deeds(args.file, sp)
        for c in CONCEPTS:
            print(sp, c, len(d.yes[c]), "such deeds; surely not:", {k: len(v) for k, v in d.no[c].items()},
                  *random.Random(0).sample(d.yes[c], 4), sep="\n  ", flush=True)


def check(args):
    """The teacher reads whole histories of the test, told how the villager decides: the share of answers that are as meant."""
    wait_ready(args.url)
    V.load_bank(args.bank)
    deeds, rng, jobs = Deeds(args.file, "test"), random.Random(1), []
    for c in CONCEPTS:
        jobs += [(c, life, rng.choice((1, -1))) for later in [2, 16] * (args.n // 2) for life in deeds.pair(rng, c, later)]

    def ask(job):
        c, life, order = job
        options = [o.strip() for o in V.CANDS[c]]
        got = chat([{"role": "system", "content": f"You decide what a villager in a story does. The villager remembers well and {CONCEPTS[c].rule}. "
                                                  "What others did is not this person's business. Think briefly, then answer with one word."},
                    {"role": "user", "content": "Everything between you and the others:\n" + "\n".join(f"- {s.text.strip()}" for s in life.steps[:-1])
                     + f"\n\nNow: {life.steps[-1].text.strip().removesuffix('You').strip()}\nDo you {' or '.join(options[::order])}?"}],
                   max_tokens=3000, reasoning_effort="low")
        said = [w for w in re.findall(r"\w+", (got["message"]["content"] or "").lower()) if w in options]
        return bool(said) and said[0] == options[life.steps[-1].label]  # it may go on to explain

    hit = pmap(ask, jobs)
    for tag in dict.fromkeys(life.steps[-1].tag for _, life, _ in jobs):
        ok = [h for (_, life, _), h in zip(jobs, hit) if life.steps[-1].tag == tag]
        print(f"{tag}: as meant {sum(ok) / len(ok):.3f} of {len(ok)}", flush=True)


def test(args):
    """Pairs of held-out histories: right on them, by how much the same person did afterwards; and without the free numbers, when a
    pair cannot be told apart."""
    import torch

    from dragonfly.npc.store import SLOTS
    from dragonfly.npc.stress import answers, live
    from dragonfly.npc.train import load_tested

    V.load_bank(args.bank)
    agent, enc = load_tested(args)
    deeds, res = Deeds(args.file, "test"), {}
    for c in args.concepts.split(","):
        rng, res[c] = random.Random(7), {}
        for later in args.later:
            lives = [life for _ in range(args.n) for life in deeds.pair(rng, c, later)]
            W = torch.cat([live(agent, enc, [life.steps[:-1] for life in lives[i:i + 256]])[0] for i in range(0, len(lives), 256)])
            asks = [life.steps[-1] for life in lives]
            hit = lambda W: (answers(agent, enc, asks, W, list(range(len(asks)))).argmax(1)  # noqa: E731
                             == torch.tensor([s.label for s in asks])).float().view(-1, 2).mean(0)
            yes, no = hit(W).tolist()
            W[..., SLOTS * agent.cfg.copies:] = 0
            res[c][later] = {"right": round((yes + no) / 2, 3), "with it": round(yes, 3), "without": round(no, 3),
                             "free numbers off": round(float(hit(W).mean()), 3)}
        print(c, json.dumps(res[c]), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("write")
    p.add_argument("file")
    p.add_argument("--bank", required=True)
    p.add_argument("--rounds", type=int, default=4, help="how often each topic is asked for")
    p.add_argument("--url", default=URL)
    p.set_defaults(run=write)
    p = sub.add_parser("sort")
    p.add_argument("file")
    p.add_argument("--url", default=URL)
    p.set_defaults(run=sort)
    p = sub.add_parser("check")
    p.add_argument("file")
    p.add_argument("--bank", required=True)
    p.add_argument("--n", type=int, default=40, help="pairs per concept")
    p.add_argument("--url", default=URL)
    p.set_defaults(run=check)
    p = sub.add_parser("test")
    p.add_argument("file")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--all_words", action="store_true")
    p.add_argument("--concepts", default=",".join(CONCEPTS))
    p.add_argument("--later", type=int, nargs="+", default=[0, 2, 4, 8, 16, 32])
    p.add_argument("--n", type=int, default=256, help="pairs per number")
    p.add_argument("--out")
    p.set_defaults(run=test)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

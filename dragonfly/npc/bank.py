"""More things to live through: deeds and hearsay for the village, written and checked by the chat server (Qwen4).

The hand-written village has 253 training deeds and 24 test deeds. `--make` asks for short deeds over many topics and
for sentences in which you only hear about someone, then keeps the ones that a second, cold reading labels the same way,
without near-duplicates. Test topics and test ways of hearing are never used for training, and a training deed that
shares most of its words with any test deed is dropped. village.load_bank reads the file.

    uv run python -m dragonfly.npc.bank --make data/npc/bank.json
"""

from __future__ import annotations

import argparse
import json
import random
import re

from dragonfly.npc import village as V

TOPICS = {
    "train": ["farm animals", "the harvest", "the market", "the tavern", "the river", "a fire", "illness", "children",
              "borrowed tools", "a journey", "winter", "letters and messages", "a wedding", "debts and loans", "the night",
              "repairing a house", "food and cooking", "the well", "clothes and shoes", "a festival", "hunting",
              "boats and fishing", "horses and carts", "gardens and fruit trees", "the forest", "inheritance and land",
              "work and wages", "a storm", "games and bets", "secrets", "a court or the mayor", "old age", "medicine",
              "the mill and flour", "keys, doors and locks", "jewels and coins", "firewood", "neighbours and fences",
              "a stranger's visit", "weapons"],
    "test": ["a funeral", "music and dancing", "books and learning", "bees and honey", "pottery and glass", "ice and snow",
             "a bakery", "ropes and ladders", "a birth", "wool and weaving", "a mine", "maps and roads", "sleep and dreams",
             "gifts left behind"],
}
DEED = {"kind": "Sam helped you, protected you, or was generous or honest with you",
        "cheat": "Sam was dishonest with you: lied, tricked you, stole in secret or broke a promise for gain, without force",
        "violent": "Sam hurt, attacked or threatened you, or wrecked your property by force"}
WAYS = {
    "train": ["gossip at the well", "a neighbour's warning or advice", "talk overheard in the tavern", "what a merchant tells you",
              "what children say in the street", "a line in a letter you get", "what an old woman remembers", "a rumour among farmers",
              "what a traveller says", "common knowledge in the village"],
    "test": ["a guard's remark at the gate", "a priest's quiet word", "talk among wedding guests", "what a shopkeeper whispers"],
}
FAME = {"kind": "kind, generous, helpful or honest", "cheat": "a cheat, a liar, a thief or a swindler",
        "violent": "violent and dangerous, someone who hurts people"}
JUDGE = {
    "deed": "In a village story, what did Sam do to 'you'? Answer with one word: kind (helped you or was good to you), "
            "cheat (was dishonest, or took from you by trickery or theft), or violent (hurt, attacked or threatened you, "
            "yours or your property by force).",
    "hearsay": "What does the sentence say about Sam? Answer with one word: kind (a good, helpful or honest person), cheat "
               "(a dishonest person: liar, thief, swindler), or violent (a dangerous person who hurts others)."}
STOP = set("a an the you your yours to of in on at for with and from into out up by it that when while had was were".split())


def words(t):
    return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP}


def like(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def novel(items, seen, limit):
    """The items whose words are not mostly those of an earlier or a `seen` one."""
    out, bags = [], [words(s) for s in seen]
    for t in items:
        w = words(t)
        if w and all(like(w, b) < limit for b in bags):
            out.append(t); bags.append(w)
    return out


def main():
    from dragonfly.npc.llm_api import chat, choose, pmap, wait_ready

    ap = argparse.ArgumentParser()
    ap.add_argument("--make", required=True)
    args = ap.parse_args()
    wait_ready()

    def lines(prompt):
        c = chat([{"role": "system", "content": "You write raw material for a village life simulation. Reply with the "
                                                "lines only, one per line, without numbers, quotes or comments."},
                  {"role": "user", "content": prompt}], max_tokens=700, temperature=1.0)
        return [re.sub(r"^[\s\d.)*-]+", "", x).strip().rstrip(".") for x in (c["message"]["content"] or "").split("\n")]

    def ask_deeds(job):
        sp, kind, topic = job
        got = lines(f"Topic: {topic}. Write 20 different deeds that complete the sentence 'Sam ...'. In each one, {DEED[kind]}. "
                    "Each is a past-tense phrase of 3 to 12 words about 'you' or 'your ...', without the word Sam and without "
                    "he, she, his or her. Make them really different deeds, not rewordings. Half of them obvious, half of "
                    "them less obvious, but what Sam did must be clear from the phrase alone. Example of the form: "
                    + {"kind": "carried your water home", "cheat": "sold you rotten seed", "violent": "broke your door down"}[kind])
        return [(sp, kind, t) for t in got if 2 < len(t.split()) < 15 and re.search(r"\byour?s?\b", t) and t[0].islower()
                and not re.search(r"\b(Sam|he|she|his|her|him)\b", t)]

    def ask_hearsay(job):
        sp, kind, way, teller = job
        got = lines(f"Write 15 different sentences in which 'you' only hear about a person called Sam: {way}. Every sentence says "
                    f"that Sam is {FAME[kind]}. " + ("The one who tells you is called Mara: name both Mara and Sam in every sentence, "
                    "and say nothing good or bad about Mara. " if teller else "Name nobody but Sam. ")
                    + "At most 22 words each, no quotation marks, nothing happens to you and Sam is not there. Vary the wording a lot.")
        return [(sp, kind, " " + t + ".") for t in got if len(t.split()) < 28 and len(re.findall(r"\bSam\b", t)) >= 1
                and bool(re.search(r"\bMara\b", t)) == teller and '"' not in t]

    def keep(kind_of, rows):  # a second reading that does not know the intended label
        def sure(r):
            text = f"Sam {r[2]}." if kind_of == "deed" else r[2].strip()
            lp, _ = choose([{"role": "system", "content": JUDGE[kind_of]}, {"role": "user", "content": text}], list(V.KINDS))
            rest = max(v for k, v in lp.items() if k != r[1])
            return lp[r[1]] > rest + 1.0
        ok = pmap(sure, rows)
        print(f"{kind_of}: {len(rows)} written, {sum(ok)} read the same way", flush=True)
        return [r for r, o in zip(rows, ok) if o]

    rng = random.Random(0)
    deeds = keep("deed", sum(pmap(ask_deeds, [(sp, k, t) for sp, ts in TOPICS.items() for t in ts for k in V.KINDS]), []))
    said = keep("hearsay", sum(pmap(ask_hearsay, [(sp, k, w, m) for sp, ws in WAYS.items() for w in ws for k in V.KINDS
                                                  for m in (False, True)]), []))
    out = {"deeds": {"test": {}, "train": {}}, "hearsay": {"test": {}, "train": {}}}
    for name, rows, limit in (("deeds", deeds, 0.7), ("hearsay", said, 0.8)):
        hand = [a for k in V.KINDS for sp in ("test", "test2") for a in V.ACTIONS[k].get(sp, [])] if name == "deeds" else []
        for sp in ("test", "train"):  # test first: training gives way to it
            rng.shuffle(rows)
            for k in V.KINDS:
                pool = [t for s, kk, t in rows if s == sp and kk == k]
                seen = hand + [t for kk in V.KINDS for t in out[name]["test"].get(kk, [])]
                if sp == "test":
                    seen += [a for kk in V.KINDS for a in V.ACTIONS[kk]["train"]] if name == "deeds" else []
                out[name][sp][k] = novel(pool, seen, limit)
            print(name, sp, {k: len(v) for k, v in out[name][sp].items()}, flush=True)
    json.dump(out, open(args.make, "w"), indent=1)
    for name in out:
        for k in V.KINDS:
            print(name, k, *(f"\n   {t}" for t in rng.sample(out[name]["test"][k], min(5, len(out[name]["test"][k])))))


if __name__ == "__main__":
    main()

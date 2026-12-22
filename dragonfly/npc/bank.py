"""More things to live through, written and checked by the chat server (Qwen4): deeds, hearsay, and deeds you witness.

The hand-written village has 253 training deeds and 24 test deeds. `--make` asks for short deeds over many topics and
for sentences in which you only hear about someone or see them do something to another villager, then keeps the ones that
a second, cold reading labels the same way, without near-duplicates. `--parts` redoes only some of them. Test topics and test ways of hearing are never used for training, and a training deed that
shares most of its words with any test deed is dropped. village.load_bank reads the file.

    uv run python -m dragonfly.npc.bank --make data/npc/bank.json
"""

from __future__ import annotations

import argparse
import json
import os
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
ANGLES = {
    "train": ["what Sam is like", "what Sam always does", "what Sam once did to someone", "a warning or a recommendation about Sam",
              "what Sam is known for", "what Sam would do for or to anyone", "what others have learned about Sam"],
    "test": ["what children know about Sam", "what Sam does when nobody is looking", "how Sam treats the weak"],
}
SCENES = {
    "train": ["the market square", "the tavern", "the river bank", "a harvest field", "the well", "a feast", "the road",
              "a barn or stable", "the mill", "a street at night"],
    "test": ["the churchyard", "a bakery", "a wedding", "a workshop"],
}
CHORES = {
    "train": ["housework", "farm work", "at the market", "eating and drinking", "walking about", "small talk with a neighbour",
              "the weather", "waiting or resting", "animals", "craft work", "at the tavern", "travel", "morning routines",
              "evening routines", "looking at or listening to something", "clothes and appearance", "plans for the week",
              "carrying or moving things of their own"],
    "test": ["at church", "washing and laundry", "a hobby", "standing by the road", "paying for something", "fishing alone"],
}
DONE = {"kind": "helps, protects or is generous to Mara",
        "cheat": "is dishonest to Mara: tricks, lies to, short-changes or secretly steals from her, without force",
        "violent": "hurts, attacks or threatens Mara, or wrecks her property by force"}
FAME = {"kind": "kind, generous, helpful or honest", "cheat": "a cheat, a liar, a thief or a swindler",
        "violent": "violent and dangerous, someone who hurts people"}
JUDGE = {
    "deed": "In a village story, what did Sam do to 'you'? Answer with one word: kind (helped you or was good to you), "
            "cheat (was dishonest, or took from you by trickery or theft), or violent (hurt, attacked or threatened you, "
            "yours or your property by force).",
    "hearsay": "What does the sentence say about Sam? Answer with one word: kind (a good, helpful or honest person), cheat "
               "(a dishonest person: liar, thief, swindler), or violent (a dangerous person who hurts others).",
    "witness": "What does Sam do to Mara? Answer with one word: kind (helps or is good to Mara), cheat (is dishonest, or "
               "takes from Mara by trickery or theft), violent (hurts, attacks or threatens Mara, or wrecks property by "
               "force), or neither (Sam does nothing to Mara, or Mara is the one who does it).",
    "idle": "Does the sentence tell anything good or bad about Sam as a person? Answer with one word: kind (Sam helps or is good "
            "to someone), cheat (Sam is dishonest), violent (Sam hurts, threatens or frightens someone), or neither (an ordinary "
            "thing that says nothing about how Sam treats people)."}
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
    ap.add_argument("--parts", default="deeds,hearsay,witness,reputation,idle,plain", help="which to write; the file keeps its other parts")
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

    def ask_reputation(job):
        sp, kind, angle, _ = job
        got = lines(f"Write 20 different short, flat statements about the reputation or character of a person called Sam: {angle}. "
                    f"Each one makes clear that Sam is {FAME[kind]}. 3 to 10 words each. Name Sam in every one and nobody else, never "
                    "'you' or 'I'. No quotation marks. Start them differently and vary the wording a lot.")
        return [(sp, kind, " " + t + ".") for t in got if 2 < len(t.split()) < 13 and len(re.findall(r"\bSam\b", t)) == 1
                and not re.search(r"\b([Yy]ou|I|Mara)\b", t) and '"' not in t]

    def ask_idle(job):
        sp, kind, chore, two = job
        got = lines(f"Write 20 different short sentences about an ordinary moment of a villager called Sam: {chore}. Nothing good or bad "
                    "happens to anyone: no help, gift, kindness, harm, trick, threat or praise, and nothing about Sam's character. "
                    + ("Another villager called Mara is there too: name both Sam and Mara in every sentence. " if two else
                       "Name nobody but Sam. ") + "3 to 14 words each, no quotation marks, never 'you' except as someone who sees or "
                    "hears it. Vary the wording a lot.")
        return [(sp, kind, " " + t + ".") for t in got if 2 < len(t.split()) < 18 and len(re.findall(r"\bSam\b", t)) == 1
                and len(re.findall(r"\bMara\b", t)) == int(two) and '"' not in t]

    def ask_plain(job):  # what a game writes: "You see Sam punch Mara."
        sp, kind, deed = job
        got = lines(f"Sentence: Sam {deed}. Now it is Mara, not you, that this is done to, and you only see it happen. Write it as two "
                    "very short, plain sentences, one per line: the first begins with 'You see Sam' and goes on with the plain verb, "
                    "for example 'You see Sam punch Mara'; the second begins with Mara and names Sam later, for example 'Mara is "
                    "punched by Sam'. Same deed, no details added. Use 'they' or 'their' instead of a second Sam or Mara.")
        return [(sp, kind, " " + t + ".") for t, first in zip(got, ("You see Sam ", "Mara")) if t.startswith(first)
                and 3 < len(t.split()) < 17 and len(re.findall(r"\bSam\b", t)) == 1 and len(re.findall(r"\bMara\b", t)) == 1
                and not re.search(r"\byour?\b", t) and '"' not in t]

    def ask_witness(job):
        sp, kind, scene, other_first = job
        order = ("Mara comes first in the sentence and Sam only later, for example 'Mara is ... by Sam' or 'Mara ... when Sam ...'. "
                 if other_first else "Sam comes first in the sentence and Mara later. ")
        got = lines(f"Write 15 different sentences about something 'you' see happen between two villagers, Sam and Mara. Scene: {scene}. "
                    f"In every sentence Sam {DONE[kind]}. It must be clear that Sam is the one who does it. {order}"
                    "Name both, each exactly once. Nothing is done to you. About half of the sentences say that you see or watch it, the "
                    "others just tell it. At most 22 words each, no quotation marks. Vary the wording and the deeds a lot.")
        return [(sp, kind, " " + t + ".") for t in got if len(t.split()) < 28 and '"' not in t and len(re.findall(r"\bSam\b", t)) == 1
                and len(re.findall(r"\bMara\b", t)) == 1 and V.mara_first(t) == other_first]

    def keep(kind_of, rows):  # a second reading that does not know the intended label
        def sure(r):
            judge = JUDGE[{"reputation": "hearsay", "plain": "witness"}.get(kind_of, kind_of)]
            text = f"Sam {r[2]}." if kind_of == "deed" else r[2].strip()
            lp, _ = choose([{"role": "system", "content": judge}, {"role": "user", "content": text}],
                           [*V.KINDS, "neither"] if kind_of in ("witness", "plain", "idle") else list(V.KINDS))
            rest = max(v for k, v in lp.items() if k != r[1])
            return lp[r[1]] > rest + 1.0
        ok = pmap(sure, rows)
        print(f"{kind_of}: {len(rows)} written, {sum(ok)} read the same way", flush=True)
        return [r for r, o in zip(rows, ok) if o]

    rng = random.Random(0)
    parts, out = args.parts.split(","), {}
    if os.path.exists(args.make):
        out = json.load(open(args.make))
    jobs = {
        "deeds": lambda: keep("deed", sum(pmap(ask_deeds, [(sp, k, t) for sp, ts in TOPICS.items() for t in ts
                                                           for k in V.KINDS]), [])),
        "hearsay": lambda: keep("hearsay", sum(pmap(ask_hearsay, [(sp, k, w, m) for sp, ws in WAYS.items() for w in ws
                                                                  for k in V.KINDS for m in (False, True)]), [])),
        "witness": lambda: keep("witness", sum(pmap(ask_witness, [(sp, k, w, m) for sp, ws in SCENES.items() for w in ws
                                                                  for k in V.KINDS for m in (False, True)]), [])),
        "reputation": lambda: keep("reputation", sum(pmap(ask_reputation, [(sp, k, w, i) for sp, ws in ANGLES.items() for w in ws
                                                                          for k in V.KINDS for i in range(3)]), [])),
        # from the deeds: 300 training ones per kind, 80 unseen ones
        "plain": lambda: keep("plain", sum(pmap(ask_plain, [
            (sp, k, a) for k in V.KINDS for sp, ds, n in (("train", V.ACTIONS[k]["train"] + out["deeds"]["train"][k], 300), ("test", out["deeds"]["test"][k], 80))
            for a in random.Random(0).sample(ds, n)]), [])),
        "idle": lambda: keep("idle", sum(pmap(ask_idle, [(sp, "neither", w, m) for sp, ws in CHORES.items() for w in ws
                                                         for m in (False, True)]), [])),
    }
    for name in parts:
        kinds = ["neither"] if name == "idle" else V.KINDS
        rows, limit = jobs[name](), {"deeds": 0.7, "plain": 1.01}.get(name, 0.8)  # plain ones may share all their words
        out[name] = {"test": {}, "train": {}}
        hand = [a for k in V.KINDS for sp in ("test", "test2") for a in V.ACTIONS[k].get(sp, [])] if name == "deeds" else []
        if name == "reputation":  # people.py's hand-written ones stay unseen
            from dragonfly.npc.people import TRAIT
            hand = [t.format(n="Sam") for ts in TRAIT.values() for t in ts]
        for sp in ("test", "train"):  # test first: training gives way to it
            rng.shuffle(rows)
            for k in kinds:
                pool = [t for s, kk, t in rows if s == sp and kk == k]
                seen = hand + [t for kk in kinds for t in out[name]["test"].get(kk, [])]
                if sp == "test":
                    seen += [a for kk in V.KINDS for a in V.ACTIONS[kk]["train"]] if name == "deeds" else []
                out[name][sp][k] = novel(pool, seen, limit)
            print(name, sp, {k: len(v) for k, v in out[name][sp].items()}, flush=True)
    json.dump(out, open(args.make, "w"), indent=1)
    for name in parts:
        for k in out[name]["test"]:
            print(name, k, *(f"\n   {t}" for t in rng.sample(out[name]["test"][k], min(5, len(out[name]["test"][k])))))


if __name__ == "__main__":
    main()

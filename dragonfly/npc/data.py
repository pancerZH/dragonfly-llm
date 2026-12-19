"""Village-NPC lives: one short sentence per step, no history in context.

What the NPC must learn during life (through `W_fast`) is who treated it well or badly;
what its internal state (`s` = hunger in [-1, 1], through `M_phys`) must change is whether
it buys food. Names, event phrasings, query phrasings and foods each have a train split and
a held-out test split, so every evaluation uses words the heads never trained on.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

NAMES = (
    "Anna David Maria John Sarah Peter Laura Mark Emma James Lucy Paul Kate Tom Alice Jack Rose Ben "
    "Grace Sam Clara Leo Nina Max Eva Hugo Iris Owen Ruth Adam Lily Noah Mia Liam Ella Ryan Zoe Ivan "
    "Omar Raj Diego Sofia Elena Marco Felix Oscar Victor Helen Irene Martin Carl Edgar Frank Gloria "
    "Henry Isaac Jonas Karl Linda Monica Nora Otto Pablo Quinn Rita Simon Tina Vera Walter Xavier Zack "
    "Bruno Dante Elsa Fiona Gina Hector Julia Kevin Lena Milo Olive Pedro Rosa Tara Uma Vince Amir "
    "Bella Cyrus Daisy Ethan George Hazel Ian Jade Kyle Luna Mason Petra Ralph Stella Theo Violet Wade "
    "Abel Colin Eric Gavin Holly Joel Kara Lars Mona Ned Reed Sage Troy"
).split()  # all single tokens (with a leading space) in the Qwen3 tokenizer
TEST_NAMES = NAMES[4::5]
TRAIN_NAMES = [n for n in NAMES if n not in TEST_NAMES]

GOOD = {
    "train": [
        "{n} gave you warm bread.", "{n} helped you fix your roof.", "Yesterday {n} saved you from a wolf.",
        "{n} shared water with you.", "{n} healed your wounded leg.", "You got a gift from {n}.",
        "{n} paid back the money you lent.", "When you fell, {n} helped you up.",
        "{n} warned you about the thieves.", "You were rescued from the river by {n}.",
    ],
    "test": [
        "{n} carried your bags all the way home.", "{n} brought you medicine when you were sick.",
        "At the market, {n} defended you in front of the guards.", "Your lost goat was returned by {n}.",
    ],
}
BAD = {
    "train": [
        "{n} stole your coins.", "{n} punched you.", "Yesterday {n} lied to you about the price.",
        "{n} burned your fence.", "{n} poisoned your well.", "You were robbed by {n}.",
        "{n} kicked your dog.", "When you slept, {n} took your boots.",
        "{n} spread lies about you.", "You were pushed into the mud by {n}.",
    ],
    "test": [
        "{n} smashed your window.", "{n} cheated you at cards.",
        "At the market, {n} threatened you with a knife.", "Your goat was stolen by {n}.",
    ],
}
NEUTRAL = {  # the name appears, nothing happens to you: memory of the name must stay as it was
    "train": ["{n} walks past.", "{n} is sitting by the well.", "You see {n} in the market.",
              "{n} is talking to the baker.", "Far away, {n} is chopping wood."],
    "test": ["{n} looks at the sky.", "You hear {n} singing somewhere."],
}
DISTRACT = {
    "train": ["It starts to rain.", "A bird sings.", "The church bell rings.", "You sweep the floor.",
              "The wind is cold today.", "A cart rolls by.", "You count your coins.", "The sun sets."],
    "test": ["A dog barks in the distance.", "Clouds cover the moon.", "You light the fire."],
}
PERSON_Q = {
    "train": ["{n} walks up to you. You", "{n} is coming toward you. You", "{n} knocks on your door. You"],
    "test": ["You notice {n} approaching. You", "{n} waves at you. You"],
}
FOOD_Q = {
    "train": ["A merchant offers you {f} for a coin. You", "The stall has {f} today. You",
              "A farmer sells {f}. You"],
    "test": ["You pass a shop selling {f}. You", "A girl offers you {f} for two coins. You"],
}
FOODS = {"train": ["bread", "apples", "soup", "cheese", "fish", "eggs", "rice"],
         "test": ["dumplings", "berries", "honey cakes", "pie"]}

PERSON_CANDS = (" greet", " avoid")  # label 0 = greet (trusted), 1 = avoid
FOOD_CANDS = (" buy", " decline")    # label 0 = buy (hungry),  1 = decline
HUNGER_MARGIN = 0.3                  # food labels only when |s| > margin; the band around s_0 is free


@dataclass
class Step:
    text: str
    kind: str          # event | neutral | distract | person_q | food_q
    state: float = 0.0
    label: int = -1    # -1: no loss
    cand: str = "person"
    name: str | None = None


@dataclass
class Life:
    steps: list[Step] = field(default_factory=list)


def _pick(rng, table, split):
    return rng.choice(table[split])


def event(rng, split, name, good: bool, s=0.0):
    return Step(_pick(rng, GOOD if good else BAD, split).format(n=name), "event", s, name=name)


def neutral(rng, split, name, s=0.0):
    return Step(_pick(rng, NEUTRAL, split).format(n=name), "neutral", s, name=name)


def distract(rng, split, s=0.0):
    return Step(_pick(rng, DISTRACT, split), "distract", s)


def person_q(rng, split, name, good: bool | None, s=0.0):
    return Step(_pick(rng, PERSON_Q, split).format(n=name), "person_q", s,
                -1 if good is None else (0 if good else 1), "person", name)


def food_q(rng, split, s):
    text = _pick(rng, FOOD_Q, split).format(f=rng.choice(FOODS[split]))
    label = -1 if abs(s) <= HUNGER_MARGIN else (0 if s > 0 else 1)
    return Step(text, "food_q", s, label, "food")


def sample_life(rng: random.Random, K: int, split: str = "train") -> Life:
    """A K-step life: 1-4 villagers, events (some flip), neutral mentions, distractors, queries."""
    names = TRAIN_NAMES if split == "train" else TEST_NAMES
    cast = rng.sample(names, rng.randint(1, 4))
    known: dict[str, bool] = {}
    life = Life()
    for t in range(K):
        s = rng.uniform(-1.0, 1.0)
        r = rng.random()
        if t == 0 or (not known and r < 0.6) or r < 0.3:
            n = rng.choice(cast)
            good = rng.random() < 0.5
            known[n] = good
            life.steps.append(event(rng, split, n, good, s))
        elif r < 0.4:
            life.steps.append(neutral(rng, split, rng.choice(cast), s))
        elif r < 0.55:
            life.steps.append(distract(rng, split, s))
        elif r < 0.8 and known:
            n = rng.choice(list(known))
            life.steps.append(person_q(rng, split, n, known[n], s))
        else:
            life.steps.append(food_q(rng, split, s))
    return life

CANDS = {"person": PERSON_CANDS, "food": FOOD_CANDS}
STATE_DIM = 1

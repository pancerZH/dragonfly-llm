"""What an NPC makes of someone, read from its memory alone: trust, stranger, wary or fear, and the numbers behind it.

A meeting asked once calm and once afraid tells a friend from a stranger, whom a calm NPC greets alike: fear
decides about strangers only, people it knows are judged by memory. Each is asked with a few meeting lines and
averaged. Nothing is written.

    read_stances(pool, [("mira", "Sam"), ("otto", "Sam")])   # [{"state", "calm": [3], "afraid": [3]}, ...]
    impressions(pool, [("mira", "Sam")])                     # [[6]]: own kind / cheat / violent, then heard or seen
"""

from __future__ import annotations

import torch

from dragonfly.npc import village as V
from dragonfly.npc.store import SLOTS

STATES = ("trust", "stranger", "wary", "fear")
OF_KIND = {"kind": "trust", None: "stranger", "cheat": "wary", "violent": "fear"}  # village.attitude -> state
LINES = V.MEET["test"][:3]


def state_of(calm, afraid):
    """From P(greet, avoid, flee) when calm and when afraid."""
    answer = max(range(3), key=calm.__getitem__)
    if answer:
        return ("wary", "fear")[answer - 1]
    return "trust" if afraid[0] > 0.5 else "stranger"


@torch.no_grad()
def impressions(pool, pairs):
    """What is kept about each person (store.py), under the word of their name that holds the most."""
    out = []
    for npc, person in pairs:
        ids = pool.tok(" " + person, add_special_tokens=False)["input_ids"]
        r = (pool.agent.key(torch.tensor(ids, device=pool.dev)) @ pool.W[npc])[:, :SLOTS]
        out.append(r[r.abs().sum(1).argmax()])
    return torch.stack(out).tolist() if out else []


@torch.no_grad()
def read_stances(pool, pairs, lines=LINES, chunk=256):
    asks = [(npc, " " + line.format(n=person), fear) for npc, person in pairs for fear in (-1.0, 1.0) for line in lines]
    cand = torch.tensor([pool.tok(o, add_special_tokens=False)["input_ids"][0] for o in V.CANDS["meet"]], device=pool.dev)
    p = []
    for k in range(0, len(asks), chunk):
        npcs, texts, fears = zip(*asks[k:k + chunk])
        ids, mask, last, W, state = pool._encode(npcs, texts)
        state = torch.zeros_like(state)  # the drives the NPC has right now do not matter here
        state[:, V.A] = torch.tensor(fears, device=pool.dev)
        logits, _, _ = pool.agent.step(ids, mask, last, cand.expand(len(npcs), -1), state, W, write=False)
        p.append(logits.float().softmax(-1))
    if not p:
        return []
    p = torch.cat(p).view(len(pairs), 2, len(lines), 3).mean(2).tolist()
    return [{"state": state_of(c, a), "calm": c, "afraid": a} for c, a in p]

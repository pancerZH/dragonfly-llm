"""Two quick tests of the memory alone, in seconds, for every model before it is called good.

    small  3-6 people, 200 steps, six in ten of them small talk, read by the model itself. Asked at the end about everyone.
           The same lives without the small talk, and with every sentence written as what it truly was, tell what the talk and
           what the misreading cost. Also how much small talk was written down.
    old    90 residents with 60 deeds each, written straight into the store (the types are given): what so many people and so
           much history do to residents, strangers and people met once. `noise`: what a stranger's name reads by chance
           (rms per number, a deed is 1), all zero where every listed name has a row of its own.

    uv run --group llm python -m dragonfly.npc.stress --ckpt ckpt/npc-....pt --bank data/npc/bank.json --label_rule 0.8,2,0.5
"""

from __future__ import annotations

import argparse
import json
import random

import torch
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.crowd import logits_of
from dragonfly.npc.opinion_ladder import Judge
from dragonfly.npc.store import NOTHING, SLOTS
from dragonfly.npc.train import load_tested, model_args

SP, Z = "test", (0.0, 0.0, 0.0)


def small_world(rng, T, talk):
    """(steps, acts per person) of one life; a person mostly stays what they are."""
    cast = rng.sample(V.TEST_NAMES, rng.randint(3, 6))
    usual, acts, steps = {n: rng.choice(V.KINDS) for n in cast}, {}, []
    for _ in range(T):
        if rng.random() < talk:
            steps.append(V.neutral(rng, SP, rng.choice(cast), cast=cast) if rng.random() < 0.6 else V.distract(rng, SP))
            continue
        n = rng.choice(cast)
        if rng.random() < 0.15:
            usual[n] = rng.choice(V.KINDS)
        steps.append(V.deed(rng, SP, n, usual[n] if rng.random() < 0.8 else rng.choice(V.KINDS), acts, Z, cast))
    return steps, acts


@torch.no_grad()
def live(agent, enc, lives, taught=False):
    """The memories after these lives of any lengths, and how many quiet sentences there were and were written."""
    W, quiet, wrong = agent.init_W(len(lives), enc.device), 0, 0
    for t in range(max(map(len, lives))):
        rows = [i for i, steps in enumerate(lives) if t < len(steps)]
        b = enc.batch([lives[i][t] for i in rows])
        at = torch.tensor(rows, device=enc.device)
        _, W[at], g = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W[at],
                                 record=b["record"] if taught else None)
        still = b["record"][:, 1] == NOTHING
        quiet, wrong = quiet + int(still.sum()), wrong + int((g.amax(1)[still] > 0).sum())
    return W, quiet, wrong


def answers(agent, enc, steps, W, own, bs=128):
    own = torch.tensor(own, device=enc.device)
    return torch.cat([logits_of(agent, enc, steps[i:i + bs], W[own[i:i + bs]]) for i in range(0, len(steps), bs)])


def small(agent, enc, n=96, T=200, talk=0.6, seed=31):
    rng = random.Random(seed)
    lives = [small_world(rng, T, talk) for _ in range(n)]
    asks = [(i, V.judged(V.meet(rng, SP, p, V.attitude(a), Z), a)) for i, (_, acts) in enumerate(lives) for p, a in sorted(acts.items())]
    own, asks = [i for i, _ in asks], [s for _, s in asks]
    label, got = torch.tensor([s.label for s in asks]), {}
    for name, steps, taught in (("read", [s for s, _ in lives], False), ("taught", [s for s, _ in lives], True),
                                ("no small talk", [[x for x in s if x.record] for s, _ in lives], False)):
        W, quiet, wrong = live(agent, enc, steps, taught)
        got[name] = answers(agent, enc, asks, W, own).argmax(1), float(W.abs().max()), (wrong, quiet)
    acc = {k: round(float((v[0] == label).float().mean()), 3) for k, v in got.items()}
    return acc | {"same answer without the talk": round(float((got["read"][0] == got["no small talk"][0]).float().mean()), 3),
                  "talk written": round(got["read"][2][0] / got["read"][2][1], 4), "largest number kept": round(got["read"][1], 2),
                  "n": len(asks)}


@torch.no_grad()
def old(agent, enc, residents=90, deeds=60, B=48, Q=8, seed=60):
    dev, head, rng = enc.device, agent.write_head, random.Random(5)
    names, K = list(V.NAMES), len(V.KINDS)
    U = torch.stack([agent.key(torch.tensor(enc.tok(" " + n, add_special_tokens=False)["input_ids"], device=dev))[-1] for n in names])
    b = enc.batch([V.ev(rng, SP, n, k) for n in names for k in V.KINDS])
    free = torch.cat([head.read(agent.sentence_states(b["ids"][s], b["mask"][s]), b["mask"][s].float(), b["last_idx"][s])[3]
                      for s in (slice(i, i + 128) for i in range(0, len(b["ids"]), 128))]).view(len(names), K, -1)
    g = torch.Generator(device=dev).manual_seed(seed)
    draw = lambda *shape: torch.randint(0, K, shape, generator=g, device=dev)  # noqa: E731
    who = torch.rand(B, len(names), generator=g, device=dev).argsort(1)
    home, rest = who[:, :residents], who[:, residents:residents + 3 * Q].split(Q, 1)
    W, acts = agent.init_W(B, dev), [{} for _ in range(B)]

    def lives(n, kind):
        nonlocal W
        u = U[n][:, None]
        W = W + u.mT * head.change(torch.zeros_like(kind), kind, free[n, kind], u @ W)
        for i, (x, k) in enumerate(zip(n.tolist(), kind.tolist())):
            acts[i].setdefault(x, []).append(V.KINDS[k])

    usual, once = draw(B, residents), draw(B, 2 * Q)
    for q in range(Q):
        lives(rest[1][:, q], once[:, q])
    order = torch.rand(B, residents * deeds, generator=g, device=dev).argsort(1) % residents
    for t in range(residents * deeds):
        at = order[:, t:t + 1]
        lives(home.gather(1, at)[:, 0], torch.where(torch.rand(B, generator=g, device=dev) < 0.2, draw(B), usual.gather(1, at)[:, 0]))
    for q in range(Q):
        lives(rest[2][:, q], once[:, Q + q])
    res = {}
    for group, people in (("resident", home[:, :Q]), ("stranger", rest[0]), ("met once, long ago", rest[1]), ("met once, just now", rest[2])):
        asks = [V.judged(V.meet(rng, SP, names[x], V.attitude(acts[i].get(x)),
                                Z if x in acts[i] else (0.0, 0.0, rng.choice((-1.0, 1.0)))), acts[i].get(x))
                for i, row in enumerate(people.tolist()) for x in row]
        out, label = answers(agent, enc, asks, W, [i for i in range(B) for _ in range(Q)]), torch.tensor([s.label for s in asks])
        pred = out.argmax(1)
        res[group] = round(float((pred == label).float().mean()), 3)
        if group == "resident":
            res["resident: greet / avoid / flee, right and given"] = [[round(float((x == i).float().mean()), 2) for i in range(K)]
                                                                      for x in (label, pred)]
            if V.JUDGE:  # near a tie the likeliest answer says little: how far the shares are from the judge's
                p = torch.tensor([s.soft for s in asks])
                res["resident: from the judge"] = round(float(F.kl_div(out[:, :K].log_softmax(1), p, reduction="batchmean")), 3)
    r = torch.einsum("bqd,bdk->bqk", U[rest[0]], W)[..., : SLOTS * agent.cfg.copies]
    return res | {"noise": [round(float(x.square().mean().sqrt()), 2) for x in r.split(SLOTS, -1)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model_args(ap)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--label_rule", default="0.5,2,0.5", help="the rule the checkpoint was trained on")
    ap.add_argument("--judge", help="labels from opinion_ladder.py --judge's network instead of the rule")
    ap.add_argument("--out")
    args = ap.parse_args()
    agent, enc = load_tested(args)
    V.set_rule(args.label_rule)
    if args.judge:
        V.JUDGE = Judge(args.judge)
    V.load_bank(args.bank)
    V.HEARSAY, V.WITNESS = 0.15, 0.15
    res = {}
    for name, test in (("small", small), ("old", old)):
        res[name] = test(agent, enc)
        print(name, json.dumps(res[name]), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

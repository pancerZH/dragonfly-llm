"""Attitude trajectories: how an NPC's stance toward each person moves as its life goes on.

The crowd test scores one rule ("the latest act counts"); a memory may weigh the past otherwise. Here the
crowd streams (crowd.make_crowd) are lived step by step and the agent's stance toward a person is read as
P(greet / avoid / flee) for a fixed meeting line with the drives at rest:

  event     just before and just after each event about the person (the step one act makes)
  periodic  every --every steps, everyone the agent has seen act (drift and interference over time)

and then described, not graded:

  step      the move one act makes, by its type and by the stance before it
  flip      the stance during a new run of acts of one type after a run of another (1st, 2nd, ... act)
  decay     which recency weighting of the person's past acts explains the stance best (softmax regression
            on decayed counts of the three types, by negative log-likelihood; lambda 0 = the latest act only)
  drift     the change since the person's last act, by the number of other people's events in between

    uv run --group llm python -m dragonfly.npc.trajectory --ckpt ckpt/npc-v1p-L10-lfm3-17b-s1.pt --out runs/npc/traj-v1p.json
"""

from __future__ import annotations

import argparse
import json
import random

import torch
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.crowd import SP, Z, logits_of, make_crowd
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer, writes

OPT = ("greet", "avoid", "flee")  # = KINDS order: kind, cheat, violent
LAMBDAS = (0.0, 0.25, 0.5, 0.7, 0.85, 1.0)


@torch.no_grad()
def record(agent, enc, streams, every, seed=0):
    """Rows {agent, t, name, when: before|after|periodic, p: [3], hist: [(t, kind), ...] up to t}."""
    rng = random.Random(seed)
    line = {}  # one meeting line per (agent, person), the same all life long

    def probe(i, n):
        if (i, n) not in line:
            line[(i, n)] = V.meet(rng, SP, n, "kind", Z)
        return line[(i, n)]

    def read(W, asks):
        if not asks:
            return []
        out = []
        for k in range(0, len(asks), 256):
            chunk = asks[k:k + 256]
            Wp = W[torch.tensor([i for i, _ in chunk], device=W.device)]
            lg = logits_of(agent, enc, [probe(i, n) for i, n in chunk], Wp)
            out += F.softmax(lg[:, :3], -1).tolist()
        return out

    rows, hist = [], [dict() for _ in streams]
    W = agent.init_W(len(streams), enc.device)
    for t in range(len(streams[0])):
        steps = [s[t] for s in streams]
        evs = [(i, s.name) for i, s in enumerate(steps) if s.kind == "event"]
        per = [(i, n) for i in range(len(streams)) for n in sorted(hist[i])] if t % every == 0 else []
        for when, asks in (("before", evs), ("periodic", per)):
            for (i, n), p in zip(asks, read(W, asks)):
                rows.append({"agent": i, "t": t, "name": n, "when": when, "p": [round(x, 4) for x in p],
                             "hist": list(hist[i].get(n, []))})
        b = enc.batch(steps)
        _, W, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W, write=writes(agent, b))
        for i, s in enumerate(steps):
            if s.kind == "event":
                hist[i].setdefault(s.name, []).append((t, s.tag))
        for (i, n), p in zip(evs, read(W, evs)):
            rows.append({"agent": i, "t": t, "name": n, "when": "after", "p": [round(x, 4) for x in p],
                         "hist": list(hist[i][n])})
    return rows


def ix(kind):
    return V.KINDS.index(kind)


def step_moves(rows):
    """Mean move of P(the act's own answer) from just before to just after an act, by act type and by whether
    the stance before already matched it."""
    before = {(r["agent"], r["t"], r["name"]): r for r in rows if r["when"] == "before"}
    acc = {}
    for r in rows:
        if r["when"] != "after":
            continue
        b, k = before[(r["agent"], r["t"], r["name"])], ix(r["hist"][-1][1])
        first = len(r["hist"]) == 1
        same = not first and max(range(3), key=b["p"].__getitem__) == k
        key = f"{r['hist'][-1][1]}:" + ("first" if first else "agrees" if same else "disagrees")
        acc.setdefault(key, []).append((r["p"][k] - b["p"][k], r["p"][k]))
    return {k: {"move": round(sum(d for d, _ in v) / len(v), 3), "p_after": round(sum(a for _, a in v) / len(v), 3),
                "n": len(v)} for k, v in sorted(acc.items())}


def flips(rows, upto=5):
    """P(the new type's answer) after the 1st, 2nd, ... act of a new run that follows a run of another type,
    by the length of the run before (1, 2-3, 4+)."""
    acc = {}
    for r in rows:
        if r["when"] != "after":
            continue
        kinds = [k for _, k in r["hist"]]
        new = kinds[-1]
        j = len(kinds)
        while j > 0 and kinds[j - 1] == new:
            j -= 1
        if j == 0:
            continue  # no earlier run of another type
        pos = len(kinds) - j
        old, m = kinds[j - 1], j
        while m > 0 and kinds[m - 1] == old:
            m -= 1
        prev = j - m
        if pos > upto:
            continue
        key = f"{old}->{new} prev{'1' if prev == 1 else '2-3' if prev <= 3 else '4+'} #{pos}"
        acc.setdefault(key, []).append((r["p"][ix(new)], r["p"][ix(old)]))
    return {k: {"p_new": round(sum(a for a, _ in v) / len(v), 3), "p_old": round(sum(b for _, b in v) / len(v), 3),
                "n": len(v)} for k, v in sorted(acc.items())}


def decay_fit(rows, steps=300):
    """For each lambda: features = the person's acts weighted lambda**(acts after it), as shares of the three
    types (lambda 0: the latest act only; 1: plain shares); a softmax regression to the stance (soft cross-entropy), fit on even agents and scored
    on odd ones. Lower is better; compare lambdas, not values across models."""
    rs = [r for r in rows if r["when"] in ("after", "periodic") and r["hist"]]
    P = torch.tensor([r["p"] for r in rs])
    test = torch.tensor([r["agent"] % 2 == 1 for r in rs])
    out = {}
    for lam in LAMBDAS:
        X = torch.zeros(len(rs), 3)
        for a, r in enumerate(rs):
            n = len(r["hist"])
            for j, (_, k) in enumerate(r["hist"]):
                X[a, ix(k)] += lam ** (n - 1 - j) if lam > 0 else float(j == n - 1)
        X = X / X.sum(1, keepdim=True)
        Wt = torch.zeros(3, 3, requires_grad=True)
        bias = torch.zeros(3, requires_grad=True)
        opt = torch.optim.Adam([Wt, bias], lr=0.1)
        for _ in range(steps):
            opt.zero_grad()
            loss = -(P[~test] * F.log_softmax(X[~test] @ Wt + bias, -1)).sum(-1).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out[str(lam)] = round(float(-(P[test] * F.log_softmax(X[test] @ Wt + bias, -1)).sum(-1).mean()), 4)
    ent = float(-(P[test] * P[test].clamp_min(1e-9).log()).sum(-1).mean())
    return {"soft_ce_by_lambda": out, "floor_entropy": round(ent, 4)}


def drift(rows, streams):
    """Periodic reads vs the read just after the person's last act: total variation distance, by the number
    of other people's events since then."""
    after = {}
    for r in rows:
        if r["when"] == "after":
            after[(r["agent"], r["name"], r["t"])] = r["p"]
    bins = ((0, 10), (10, 30), (30, 60), (60, 10**9))
    acc = {}
    for r in rows:
        if r["when"] != "periodic" or not r["hist"]:
            continue
        t0 = r["hist"][-1][0]
        others = sum(s.kind == "event" and s.name != r["name"] for s in streams[r["agent"]][t0 + 1:r["t"]])
        tv = 0.5 * sum(abs(a - b) for a, b in zip(r["p"], after[(r["agent"], r["name"], t0)]))
        key = next(f"[{lo},{hi if hi < 10**9 else 'inf'})" for lo, hi in bins if lo <= others < hi)
        acc.setdefault(key, []).append(tv)
    return {k: {"tv": round(sum(v) / len(v), 3), "n": len(v)} for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--agents", type=int, default=8)
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--P", type=int, default=20)
    ap.add_argument("--every", type=int, default=100, help="periodic reads of everyone seen act")
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--out")
    args = ap.parse_args()
    agent, _ = NPCAgent.load(args.ckpt, "cuda")
    enc = Encoder(make_tokenizer(agent.cfg.model_name), "cuda", V.CANDS)
    streams, _ = make_crowd(random.Random(args.seed), args.agents, args.T, args.P, 500, 0.1, 0.2, 0.15, 4)
    rows = record(agent, enc, streams, args.every)
    res = {"ckpt": args.ckpt, "args": vars(args), "steps": step_moves(rows), "flips": flips(rows),
           "decay": decay_fit(rows), "drift": drift(rows, streams)}
    for k in ("steps", "flips", "decay", "drift"):
        print(k, json.dumps(res[k]), flush=True)
    if args.out:
        json.dump(res | {"rows": rows}, open(args.out, "w"))


if __name__ == "__main__":
    main()

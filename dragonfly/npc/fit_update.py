"""Fit how memory changes without the LM, in minutes on the CPU: the store's own update (store.py) on the types of deeds
alone, with a small network that answers from the numbers kept.

    uv run --group llm python -m dragonfly.npc.fit_update --label_rule 0.5,2,0.5,0,3 --look 32 --out ckpt/update-betrayal.pt

prints, on unseen histories, how often the answer is right, on all and on those where the rule differs from milestone 1's, the
largest number kept and what is left after 200 deeds of a wrong start. The file holds the table alone: train.py --init takes it.
"""

from __future__ import annotations

import argparse
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.store import NOTHING, SLOTS, ExactWriteHead, record_type

MILESTONE = "0.5,2,0.5"


def random_acts(rng, longest=10, second=0.3, turn=0.5):
    """A person's record: mostly their usual kind of deed, some of it second-hand."""
    usual = rng.choice(V.KINDS)
    return [(rng.choice("~^") if rng.random() < second else "") + (rng.choice(V.KINDS) if rng.random() < turn else usual)
            for _ in range(rng.randint(1, longest))]


def tensors(lists):
    """Records -> (B, T, 2) of (source, kind), "nothing" after the last deed."""
    T = max(map(len, lists))
    return torch.tensor([[record_type(a) for a in x] + [(0, NOTHING)] * (T - len(x)) for x in lists])


def kept(head, types, r=None):
    """The numbers kept after these records (B, T, 2)."""
    r = torch.zeros(len(types), SLOTS * head.copies) if r is None else r
    free = torch.zeros(len(types), 0)
    for source, kind in (t.unbind(-1) for t in types.unbind(1)):
        r = r + head.change(source, kind, free, r[:, None])[:, 0]
    return r


def fit(head, reader, lists, target, steps=4000, batch=256, seed=0):
    """target (N, ...) of `reader`'s loss: labels (N,) or probabilities (N, C)."""
    g = torch.Generator().manual_seed(seed)
    types, update = tensors(lists), [p for n, p in head.named_parameters() if n.startswith("table_")]
    opt = torch.optim.Adam([{"params": reader.parameters(), "lr": 2e-3}, {"params": update, "lr": 1e-2}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
    head.train()
    for _ in range(steps):
        j = torch.randint(len(lists), (batch,), generator=g)
        loss = F.cross_entropy(reader(kept(head, types[j])), target[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return head.eval()


def new_reader(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, n_out))


def labels(lists, rule):
    V.set_rule(rule)
    return torch.tensor([V.KINDS.index(V.attitude(a)) for a in lists])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label_rule", required=True)
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--look", type=int, default=0)
    ap.add_argument("--look_noise", type=float, default=0.0, help="noise on what it sees, if names do not have rows of their own")
    ap.add_argument("--tries", type=int, default=6, help="starts, some get stuck: the best on histories of its own is kept")
    ap.add_argument("--n", type=int, default=100000, help="histories to learn from")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    lists = [random_acts(rng) for _ in range(args.n)]
    target, check = labels(lists, args.label_rule), [random_acts(rng) for _ in range(20000)]
    check, right, best = tensors(check), labels(check, args.label_rule), None
    for i in range(args.tries):
        torch.manual_seed(100 * args.seed + i)
        head = ExactWriteHead(1, SLOTS * args.copies, rank=1, update="table", copies=args.copies, look=args.look,
                              look_noise=args.look_noise)
        reader = new_reader(SLOTS * args.copies, 3)
        fit(head, reader, lists, target, args.steps, seed=100 * args.seed + i)
        with torch.no_grad():
            loss = float(F.cross_entropy(reader(kept(head, check)), right))
        print(f"start {i}: loss {loss:.4f}", flush=True)
        if best is None or loss < best[0]:
            best = loss, head, reader
    _, head, reader = best
    rng = random.Random(99)
    lists = [random_acts(rng) for _ in range(20000)]
    label, old = labels(lists, args.label_rule), labels(lists, MILESTONE)
    with torch.no_grad():
        hit = (reader(kept(head, tensors(lists))).argmax(1) == label).float()
        long = tensors([[rng.choice(V.KINDS) for _ in range(200)] for _ in range(256)])
        r = kept(head, long)
        gap = (r - kept(head, long, torch.randn_like(r))).abs().max()
    print(f"right {hit.mean():.3f}, where the rule is not milestone 1's ({(label != old).float().mean():.3f} of all) "
          f"{hit[label != old].mean():.3f}; largest number {r.abs().max():.2f}, left of a wrong start {gap:.1e}")
    print("keeps", [[[round(x, 2) for x in c] for c in s] for s in head.table_keep.sigmoid().tolist()],
          "hearsay", [round(x, 2) for x in head.table_heard.exp().tolist()])
    if args.out:
        torch.save({"heads": {f"write_head.{k}": v for k, v in head.state_dict().items() if k.startswith("table_")}}, args.out)


if __name__ == "__main__":
    main()

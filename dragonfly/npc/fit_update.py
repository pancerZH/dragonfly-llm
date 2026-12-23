"""Fit how memory changes without the LM, in minutes on the CPU: the store's own update (store.py) on the types of deeds
alone, with a small network that answers from the numbers kept.

    uv run --group llm python -m dragonfly.npc.fit_update --label_rule 0.5,2,0.5,0,3 --look 32 --out ckpt/update-betrayal.pt
    uv run --group llm python -m dragonfly.npc.fit_update --judge ckpt/judge-teacher.pt --look 32 --out ckpt/update-judge.pt

With a rule it prints, on unseen histories, how often the answer is right, on all and on those where the rule differs from milestone 1's, the
largest number kept and what is left after 200 deeds of a wrong start. With a judge (opinion_ladder.py: a network that answers like a big model) half of
the histories are long, and it prints how far the answers are from the judge's (KL) by length. The file holds the table alone: train.py --init takes it.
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


def fit(head, reader, lists, target, steps=4000, batch=256, seed=0, loss_of=F.cross_entropy):
    """target (N, ...) of `loss_of`: labels (N,) or probabilities (N, C)."""
    g = torch.Generator().manual_seed(seed)
    types, update = tensors(lists), [p for n, p in head.named_parameters() if n.startswith("table_")]
    opt = torch.optim.Adam([{"params": reader.parameters(), "lr": 2e-3}, {"params": update, "lr": 1e-2}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
    head.train()
    for _ in range(steps):
        j = torch.randint(len(lists), (batch,), generator=g)
        x = types[j]
        loss = loss_of(reader(kept(head, x[:, : int((x[..., 1] < NOTHING).sum(1).max())])), target[j])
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


def judged(judge, lists):
    """The judge's probabilities, all situations side by side (N, options)."""
    from dragonfly.npc.opinion_ladder import SIZES

    with torch.no_grad():
        logits = torch.cat([judge.net(tensors([a[-judge.LATEST:] for a in lists[i:i + 1000]]), None) for i in range(0, len(lists), 1000)])
    return torch.cat([z.softmax(-1) for z in logits.split(SIZES, -1)], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label_rule")
    ap.add_argument("--judge", help="opinion_ladder.py --judge's file, in place of a rule")
    ap.add_argument("--copies", type=int, default=2)
    ap.add_argument("--look", type=int, default=0)
    ap.add_argument("--look_noise", type=float, default=0.0, help="noise on what it sees, if names do not have rows of their own")
    ap.add_argument("--tries", type=int, default=6, help="starts, some get stuck: the best on histories of its own is kept")
    ap.add_argument("--n", type=int, default=100000, help="histories to learn from")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    assert (args.label_rule is None) != (args.judge is None), "either a rule or a judge"
    if args.judge:
        from dragonfly.npc.opinion_ladder import SIZES, Judge, losses

        judge, n_out = Judge(args.judge), sum(SIZES)
        draw = lambda rng, n: [random_acts(rng, longest=rng.choice((10, 60))) for _ in range(n)]  # noqa: E731
        answers, loss_of = (lambda lists: judged(judge, lists)), (lambda z, y: losses(z, y)[0].mean())
    else:
        n_out, loss_of = 3, F.cross_entropy
        draw = lambda rng, n: [random_acts(rng) for _ in range(n)]  # noqa: E731
        answers = lambda lists: labels(lists, args.label_rule)  # noqa: E731
    rng = random.Random(args.seed)
    lists, check = draw(rng, args.n), draw(rng, 20000)
    target, right, check, best = answers(lists), answers(check), tensors(check), None
    for i in range(args.tries):
        torch.manual_seed(100 * args.seed + i)
        head = ExactWriteHead(1, SLOTS * args.copies, rank=1, update="table", copies=args.copies, look=args.look,
                              look_noise=args.look_noise)
        reader = new_reader(SLOTS * args.copies, n_out)
        fit(head, reader, lists, target, args.steps, seed=100 * args.seed + i, loss_of=loss_of)
        with torch.no_grad():
            loss = float(loss_of(reader(kept(head, check)), right))
        print(f"start {i}: loss {loss:.4f}", flush=True)
        if best is None or loss < best[0]:
            best = loss, head, reader
    _, head, reader = best
    rng = random.Random(99)
    lists = draw(rng, 20000)
    label = answers(lists)
    with torch.no_grad():
        out = reader(kept(head, tensors(lists)))
        long = tensors([[rng.choice(V.KINDS) for _ in range(200)] for _ in range(256)])
        r = kept(head, long)
        gap = (r - kept(head, long, torch.randn_like(r))).abs().max()
    if args.judge:
        kl, n = (losses(out, label)[0] - losses(label.clamp_min(1e-9).log(), label)[0]).mean(1), torch.tensor([len(a) for a in lists])
        print("from the judge, up to 10 / 25 / 60 deeds:", [round(float(kl[x].mean()), 4) for x in (n <= 10, (n > 10) & (n <= 25), n > 25)])
    else:
        hit, new = (out.argmax(1) == label).float(), label != labels(lists, MILESTONE)
        print(f"right {hit.mean():.3f}, where the rule is not milestone 1's ({new.float().mean():.3f} of all) {hit[new].mean():.3f}")
    print(f"largest number {r.abs().max():.2f}, left of a wrong start {gap:.1e}")
    print("keeps", [[[round(x, 2) for x in c] for c in s] for s in head.table_keep.sigmoid().tolist()],
          "hearsay", [round(x, 2) for x in head.table_heard.exp().tolist()])
    if args.out:
        torch.save({"heads": {f"write_head.{k}": v for k, v in head.state_dict().items() if k.startswith("table_")}}, args.out)


if __name__ == "__main__":
    main()

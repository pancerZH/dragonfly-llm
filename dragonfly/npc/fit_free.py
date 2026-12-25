"""Give a trained NPC model new free numbers and find what they should stand for, without the LM, in a minute or two.

    uv run --group llm python -m dragonfly.npc.fit_free ckpt/npc-base.pt data/npc/concepts.json --bank data/npc/bank.json --out ckpt/grown.pt

What a sentence writes depends on the sentence alone (docs/math-model.md 3.5), so the base reads every sentence once. Then a linear map
from its states to 0 or 1 per free number is trained, with a small network that answers the questions of concepts.py from the numbers
kept. It is told the right answers only, never what a debt is. A small price on every 1 keeps ordinary sentences at 0. In training a 1 is
drawn with the map's probability, and the gradient goes through that probability. The best of a few starts is kept.
What is left for train.py --init is to teach the LM to read the new numbers.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.concepts import CONCEPTS, HEARSAY, Deeds
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.store import SLOTS

BEFORE, LATER = 3, 24  # most that a person did before and after the deed that is asked about


@dataclass
class Pools:
    """States of sentences, and which rows are what."""
    names: list          # concepts
    x: torch.Tensor      # (tellings, deeds, D)
    yes: dict            # concept: rows
    no: dict             # concept: rows that are not it, per kind
    other: dict          # concept: rows of the other concepts, per kind
    second: torch.Tensor  # (sentences, D): what is only heard of somebody
    second_kind: torch.Tensor


def write(net, x):
    return (net(x) > 0).float()


def histories(p, c, n, later, g):
    """n pairs of one person's records, the same but for one deed: c or not. -> rows of the deeds (2, n, T), kinds (n, T), rows of `second` or
    -1 (n, T), which are lived (n, T). `later`: exactly so many deeds after it, or None: as in training."""
    dev, T = p.x.device, BEFORE + 1 + (LATER if later is None else later)
    rnd = lambda *shape: torch.rand(*shape, generator=g, device=dev)  # noqa: E731
    pick = lambda rows, r: rows[(r * len(rows)).long()]  # noqa: E731
    k0 = V.KINDS.index(CONCEPTS[c].kind)
    allowed = torch.arange(2 if c == "accident" else 3, device=dev)  # no harm on purpose next to an accident
    kind = pick(allowed, rnd(n, T))
    kind = torch.where((rnd(n, 1) < 0.5) & (rnd(n, T) < 0.8), pick(allowed, rnd(n, 1)).expand(n, T), kind)
    kind[:, BEFORE] = k0
    r = rnd(n, T)
    plain, extra = (torch.stack([pick(rows if len(rows) else p.no[c][k], r) for k, rows in enumerate(pool[c])], -1).gather(-1, kind[..., None])[..., 0]
                    for pool in (p.no, p.other))
    deeds = torch.where(rnd(n, T) < 0.25, extra, plain).expand(2, n, T).clone()
    deeds[0, :, BEFORE], deeds[1, :, BEFORE] = pick(p.yes[c], rnd(n)), pick(p.no[c][k0], rnd(n))
    heard = rnd(n, T) < HEARSAY
    heard[:, BEFORE] = False
    r = rnd(n, T)
    second = torch.stack([pick((p.second_kind == k).nonzero()[:, 0], r) for k in range(3)], -1).gather(-1, kind[..., None])[..., 0]
    second = torch.where(heard, second, -1)
    before = (rnd(n) * (BEFORE + 1)).long()
    after = torch.full((n,), T, device=dev) if later is not None else (rnd(n) * torch.where(rnd(n) < 0.5, 4, LATER + 1)).long()
    t = torch.arange(T, device=dev)
    return deeds, kind, second, (t >= BEFORE - before[:, None]) & (t <= BEFORE + after[:, None])


def kept(bits, bits2, deeds, kind, second, on, keep, own_keep, heard):
    """The numbers of store.py's formula after such records: (2, n, 6 + numbers)."""
    hear, on = (second >= 0)[..., None], on[..., None].float()
    later = lambda x: x.flip(1).cumsum(1).flip(1) - x  # how many come after this one  # noqa: E731
    slot = F.one_hot(kind, 3)
    own = (slot * on * ~hear * own_keep ** later(on * ~hear)).sum(1)
    sec = (slot * on * hear * heard * own_keep ** later(on)).sum(1)
    ones = torch.where(hear, bits2[second.clamp_min(0)], bits[deeds]) * on
    none_since = (1 - ones[:, :, 1:]).flip(2).cumprod(2).flip(2)
    free = (ones * keep ** later(on) * F.pad(none_since, (0, 0, 0, 1), value=1.0)).sum(2)
    return torch.cat([own.expand(2, -1, -1), sec.expand(2, -1, -1), free], -1)


def fit(p, numbers, keep, own_keep, heard, seed, steps=3000, n=128, lr=5e-4, price=0.2, noise=0.1):
    """(the map, its loss on fresh histories)"""
    dev = p.x.device
    torch.manual_seed(seed)
    g = torch.Generator(dev).manual_seed(seed)
    net = nn.Linear(p.x.size(-1), numbers).to(dev)
    nn.init.normal_(net.weight, std=0.002)
    nn.init.constant_(net.bias, -1.0)
    reader = nn.Sequential(nn.Linear(SLOTS + numbers, 64), nn.GELU(), nn.Linear(64, len(p.names))).to(dev)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": lr}, {"params": reader.parameters(), "lr": 3e-3}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.05, 1 - i / steps))
    want = torch.tensor([1.0, 0.0], device=dev)[:, None].expand(2, n)

    def draw(x):  # 1 with the map's probability; the gradient is the probability's
        y = net(x)
        soft = (y + torch.rand_like(y).clamp(1e-6, 1 - 1e-6).logit()).sigmoid()
        return (soft > 0.5).float() + soft - soft.detach()

    def losses(bits, bits2):
        loss = ones = 0.0
        for i, c in enumerate(p.names):
            deeds, kind, second, on = histories(p, c, n, None, g)
            r = kept(bits, bits2, deeds, kind, second, on, keep, own_keep, heard)
            loss = loss + F.binary_cross_entropy_with_logits(reader(r + noise * torch.randn_like(r))[..., i], want) / len(p.names)
            ones = ones + (bits[deeds].sum(-1) * on).sum() / on.sum() / 2 / len(p.names)
        return loss, ones + bits2.sum(-1).mean()

    for i in range(steps):
        loss, ones = losses(draw(p.x[torch.randint(len(p.x), (1,)).item()].float()), draw(p.second.float()))
        opt.zero_grad()
        (loss + price * min(1.0, max(0.0, 4 * i / steps - 1)) / len(p.names) * ones).backward()  # from the start it would leave no 1 at all
        opt.step()
        sched.step()
    with torch.no_grad():
        return net, float(sum(losses(write(net, p.x[0].float()), write(net, p.second.float()))[0] for _ in range(40)) / 40)


def grown(old, new):
    """The weights `old` for a model with more free numbers, the last of concept_dim: these start as in `new`."""
    out = {}
    for k, v in old.items():
        if k in new and new[k].shape != v.shape:
            small, v = v, new[k].cpu().clone()
            v[tuple(map(slice, small.shape))] = small
        out[k] = v
    return out


@torch.no_grad()
def states(agent, enc, steps, bs=512):
    """What write_head.free reads of each sentence."""
    seen, out = agent.write_head.free.register_forward_pre_hook(lambda _, x: out.append(x[0].half())), []
    for i in range(0, len(steps), bs):
        b = enc.batch(steps[i:i + bs])
        agent.write_head.read(agent.sentence_states(b["ids"], b["mask"]), b["mask"].float(), b["last_idx"])
    seen.remove()
    return torch.cat(out)


def pools(agent, enc, path, names, tellings, n_second=3000, seed=0, split="train"):
    rng, d = random.Random(seed), Deeds(path, split)
    people = V.TRAIN_NAMES if d.split == "train" else V.TEST_NAMES
    kind = {t: k for k in V.KINDS for c in CONCEPTS for t in d.no[c][k]} | {t: CONCEPTS[c].kind for c in CONCEPTS for t in d.yes[c]}
    at = {t: i for i, t in enumerate(kind)}
    rows = lambda texts: torch.tensor([at[t] for t in texts], dtype=torch.long, device=enc.device)  # noqa: E731
    who = lambda: V.make_cast(rng, people, 1)[0]  # noqa: E731
    x = torch.stack([states(agent, enc, [d.tell(rng, who(), t, k) for t, k in kind.items()]) for _ in range(tellings)])
    k2 = [rng.choice(V.KINDS) for _ in range(n_second)]
    said = [V.heard(rng, d.split, who(), k) if rng.random() < 0.6 else V.seen(rng, d.split, *rng.sample(people, 1), k, rng.choice(V.LONG_NAMES))
            for k in k2]
    return Pools(names, x, {c: rows(d.yes[c]) for c in names}, {c: [rows(d.no[c][k]) for k in V.KINDS] for c in names},
                 {c: [rows(d.other[c][k]) for k in V.KINDS] for c in names}, states(agent, enc, said),
                 torch.tensor([V.KINDS.index(k) for k in k2], device=enc.device))


def main():
    from dragonfly.npc.train import Encoder, make_tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="a model with the formula's update and no free numbers")
    ap.add_argument("concepts", help="concepts.py's sorted file")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--names", default=",".join(CONCEPTS), help="which concepts")
    ap.add_argument("--numbers", type=int, default=8)
    ap.add_argument("--keep", type=float, default=0.98)
    ap.add_argument("--tellings", type=int, default=3, help="how often each deed is told, in other words around it")
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    V.load_bank(args.bank)
    V.NAME_FORMS, V.PRONOUN_DEEDS = 0.3, 0.15
    agent, _ = NPCAgent.load(args.ckpt)
    assert agent.cfg.update == "fixed" and agent.cfg.concept_dim == SLOTS, "a model with the formula's update and no free numbers"
    p = pools(agent, Encoder(make_tokenizer(agent.cfg), "cuda", V.CANDS), args.concepts, args.names.split(","), args.tellings)
    best = None
    for i in range(args.tries):
        net, loss = fit(p, args.numbers, args.keep, agent.cfg.keep, agent.cfg.heard, 100 * args.seed + i, args.steps)
        print(f"start {i}: loss {loss:.4f}", flush=True)
        if best is None or loss < best[1]:
            best = net, loss
    bits = write(best[0], p.x.flatten(0, 1).float()).view(*p.x.shape[:2], -1).mean(0)
    for c in p.names:
        print(f"{c}: writes a 1 to each number", [round(x, 2) for x in bits[p.yes[c]].mean(0).tolist()],
              "| not it", [round(x, 2) for x in bits[torch.cat(p.no[c])].mean(0).tolist()], flush=True)
    print("only heard:", [round(x, 2) for x in write(best[0], p.second.float()).mean(0).tolist()])
    big = NPCAgent(replace(agent.cfg, concept_dim=SLOTS + args.numbers, free_keep=(args.keep,) * args.numbers, free_bits=True), lm=agent.lm, tok=agent._tok)
    heads = grown(agent.heads_state_dict(), big.state_dict()) | {f"write_head.free.{k}": v.cpu() for k, v in best[0].state_dict().items()}
    torch.save({"cfg": asdict(big.cfg), "heads": heads, "meta": {"args": vars(args), "loss": best[1]}}, args.out)


if __name__ == "__main__":
    main()

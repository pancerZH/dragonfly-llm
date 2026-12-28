"""Find what the marks of a memory without slots stand for (store.py, `update = "marks"`), from answers alone and without the LM.

    uv run --group llm python -m dragonfly.npc.fit_marks data/npc/opinions-*.json --valid data/npc/valid-opinions.json \
        --concepts data/npc/concepts.json --bank data/npc/bank.json --out ckpt/marks.pt

The base reads every sentence once: its state at the end and its mean, nothing trained. Then a linear map from there to n marks is trained
together with a small network that answers from the numbers kept: what a big model would do about somebody after such a history
(opinions.py), and the questions of concepts.py. Nobody is told what kind of deed a sentence is, who it was done to, or that small talk is
nothing. A small price on every mark keeps the idle ones at 0. In training a mark is drawn with the map's probability, and the gradient goes
through that probability. Several starts run side by side, for several weights of the long histories. They are compared on `--valid` and on the
split "valid" of the concepts: sentences that no training has seen, since how new sentences are read is where starts differ. The weight whose
median start does best is taken, and its best start.
What is left for train.py --update marks --init is to teach the LM whose name a sentence is about and how to act on the marks.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.concepts import CONCEPTS
from dragonfly.npc.fit_free import BEFORE, histories, pools, states
from dragonfly.npc.model import NPCAgent, NPCConfig
from dragonfly.npc.opinion_ladder import SIZES, load, shares

LONGEST = 50  # sentences about one person that are looked at, the latest
LONG = 10     # more of them make a long history
TALK = 0.1    # small talk among the deeds of concepts.py's histories


def kept(marks, rows, keep, slow):
    """store.py's numbers after these lives: marks (S, N, n) of all sentences, rows (B, T) of them, -1 for none -> (S, B, 2n). Also
    the mean number of marks per sentence."""
    on = marks[:, rows.clamp_min(0)] * (rows >= 0)[..., None]
    some = 1 - (1 - on).prod(-1)  # whether a sentence says anything
    later = (some.flip(-1).cumsum(-1).flip(-1) - some)[..., None]
    none_since = F.pad((1 - on[:, :, 1:]).flip(2).cumprod(2).flip(2), (0, 0, 0, 1), value=1.0)
    return torch.cat([(on * keep**later).sum(2), (on * slow**later * none_since).sum(2)], -1), on.sum((1, 2, 3)) / (rows >= 0).sum()


class Starts(nn.Module):
    """S maps from sentences to n marks, each with a network that answers from the numbers kept, side by side."""

    def __init__(self, S, D, n, n_out, keep, slow, dropout=0.0, hidden=64):
        super().__init__()
        self.keep, self.slow, self.dropout = keep, slow, dropout
        self.map, self.map_b = nn.Parameter(0.002 * torch.randn(S, D, n)), nn.Parameter(torch.full((S, 1, n), -1.0))
        self.a, self.a_b = nn.Parameter(torch.randn(S, 2 * n, hidden) / (2 * n) ** 0.5), nn.Parameter(0.3 * torch.randn(S, 1, hidden))
        self.b, self.b_b = nn.Parameter(torch.randn(S, hidden, n_out) / hidden**0.5), nn.Parameter(torch.zeros(S, 1, n_out))

    def marks(self, x):
        y = torch.einsum("nd,sdk->snk", F.dropout(x.float(), self.dropout, self.training), self.map) + self.map_b
        if not self.training:
            return (y > 0).float()
        soft = (y + torch.rand_like(y).clamp(1e-6, 1 - 1e-6).logit()).sigmoid()  # 1 with the map's probability; the gradient is that one's
        return (soft > 0.5).float() + soft - soft.detach()

    def forward(self, x, rows, noise=0.0):
        """Logits (S, B, answers) after these lives, and the marks per sentence (S,)."""
        used, at = rows.clamp_min(0).unique(return_inverse=True)
        r, ones = kept(self.marks(x[used]), torch.where(rows >= 0, at, -1), self.keep, self.slow)
        h = F.gelu(torch.einsum("sbn,snh->sbh", r + noise * torch.randn_like(r), self.a) + self.a_b)
        return torch.einsum("sbh,sho->sbo", h, self.b) + self.b_b, ones


def opinion_loss(logits, target):
    """Cross-entropy with the teacher's answers, mean over the situations: (S, B)."""
    return -sum((t * z.log_softmax(-1)).sum(-1) for z, t in zip(logits[..., : sum(SIZES)].split(SIZES, -1), target.split(SIZES, -1))) / len(SIZES)


class ConceptLives:
    """concepts.py's pairs as rows of the sentences `x`: all tellings of the deeds, then what is only heard, then small talk."""

    def __init__(self, p, talk):
        self.p, self.x = p, torch.cat([p.x.flatten(0, 1), p.second, talk])
        self.first = len(self.x) - len(talk) - len(p.second), len(self.x) - len(talk)

    def draw(self, c, n, g, later=None):
        """(2n, T): n lives with the concept, then the same without."""
        deeds, _, second, on = histories(self.p, c, n, later, g)
        shape = second.shape
        pick = lambda hi: torch.randint(hi, shape, generator=g, device=second.device)  # noqa: E731
        rows = torch.where(second >= 0, self.first[0] + second, pick(len(self.p.x)) * self.p.x.size(1) + deeds)
        quiet = torch.rand(shape, generator=g, device=second.device) < TALK
        quiet[:, BEFORE] = False
        rows = torch.where(quiet, self.first[1] + pick(len(self.x) - self.first[1]), rows)
        return torch.where(on, rows, -1).flatten(0, 1)


def loss_of(net, x, rows, target, lives, g, pairs, noise=0.0):
    """(the loss on these judged histories (S, H), on the concepts (S,), marks per sentence (S,)). x (N, D): all sentences, those of `lives` first."""
    names = lives.p.names if lives else []
    drawn = [lives.draw(c, pairs, g) for c in names]
    T = max(r.size(1) for r in (rows, *drawn))
    both = torch.cat([F.pad(r, (0, T - r.size(1)), value=-1) for r in (rows, *drawn)])
    z, ones = net(x, both[:, (both >= 0).any(0)], noise)
    want = (torch.arange(2 * pairs, device=x.device) < pairs).float().expand(len(z), -1)
    concepts = sum(F.binary_cross_entropy_with_logits(zc[..., sum(SIZES) + i], want, reduction="none").mean(1) / len(names)
                   for i, zc in enumerate(z[:, len(rows):].split(2 * pairs, 1) if names else ()))
    return opinion_loss(z[:, : len(rows)], target), concepts, ones


def fit(train, valid, n=16, keep=0.9, slow=0.98, starts=8, seed=0, steps=2500, batch=384, pairs=96, lr=5e-4, price=0.03, noise=0.1, long_share=0.35,
        dropout=0.2):
    """`train`, `valid`: (all sentences (N, D), rows (H, T) of the judged histories, their answers (H, options), ConceptLives or None).
    `long_share`: of the histories in a step, how many are long. -> (the starts, the score of each on `valid`)"""
    x, rows, target, lives = train
    dev = x.device
    torch.manual_seed(seed)
    g = torch.Generator(dev).manual_seed(seed)
    net = Starts(starts, x.size(1), n, sum(SIZES) + (len(lives.p.names) if lives else 0), keep, slow, dropout).to(dev)
    slow_part = [net.map, net.map_b]
    opt = torch.optim.AdamW([{"params": slow_part, "lr": lr, "weight_decay": 0.0},
                             {"params": [p for p in net.parameters() if all(p is not q for q in slow_part)], "lr": 3e-3, "weight_decay": 0.01}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(0.05, 1 - i / steps))
    is_long = (rows >= 0).sum(1) > LONG
    often = torch.where(is_long, long_share / is_long.sum().clamp_min(1), (1 - long_share) / (~is_long).sum().clamp_min(1))
    for i in range(steps):
        j = torch.multinomial(often, batch, replacement=True, generator=g)
        opinions, concepts, ones = loss_of(net, x, rows[j], target[j], lives, g, pairs, noise)
        loss = opinions.mean(1) + concepts
        opt.zero_grad()
        (loss + price * min(1.0, max(0.0, 4 * i / steps - 1)) * ones).sum().backward()  # from the start it would leave no mark at all
        opt.step()
        sched.step()
    net.eval()
    x, rows, target, lives = valid
    with torch.no_grad():
        opinions, concepts, _ = zip(*(loss_of(net, x, r, t, lives, g, 512) for r, t in zip(rows.split(512), target.split(512))))
    opinions, is_long = torch.cat(opinions, 1), (rows >= 0).sum(1) > LONG
    sorts = [opinions[:, m].mean(1) for m in (is_long, ~is_long) if m.any()]
    return net, sum(sorts) / len(sorts) + sum(concepts) / len(concepts)


def judged(agent, enc, rows, lives):
    """What `fit` takes: the sentences of `lives`, then those about the person asked about in opinions.py's histories; where these are; answers."""
    steps, at = [], []
    for h in rows:
        mine = [V.Step(t, "event", name=h["name"]) for t, r in zip(h["steps"], h["records"]) if (r[0] == h["name"] if r else h["name"] in t)][-LONGEST:]
        at.append(torch.arange(len(mine)) + len(lives.x) + len(steps))
        steps += mine
    order = sorted(range(len(steps)), key=lambda i: len(steps[i].text))  # less padding
    x = states(agent, enc, [steps[i] for i in order])
    x = torch.cat([lives.x, x[torch.tensor(order, device=x.device).argsort()]])
    return x, nn.utils.rnn.pad_sequence(at, batch_first=True, padding_value=-1).to(x.device), shares(rows).to(x.device), lives


def main():
    from dragonfly.npc.train import Encoder, make_tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="opinions.py's files, answered; only the training split is used")
    ap.add_argument("--valid", nargs="+", required=True, help="other such files, in unseen sentences, to choose a start by")
    ap.add_argument("--concepts", required=True, help="concepts.py's sorted file, with a split \"valid\" next to \"train\"")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--model", default=NPCConfig.model_name)
    ap.add_argument("--split_layer", type=int, default=NPCConfig.split_layer, help="the layer sentences are read after")
    ap.add_argument("--no_bos", action="store_true", help="the base has no start token")
    ap.add_argument("--marks", type=int, default=16)
    ap.add_argument("--keep", type=float, default=0.9, help="of a mark's count, per later sentence that says something")
    ap.add_argument("--slow", type=float, default=0.98, help="of how long ago it was")
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--long", type=float, nargs="+", default=[0.35], help="shares of long histories to try")
    ap.add_argument("--dropout", type=float, default=0.2, help="of what is read in a sentence, in training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    V.load_bank(args.bank)
    V.NAME_FORMS, V.PRONOUN_DEEDS = 0.3, 0.15
    cfg = NPCConfig(model_name=args.model, split_layer=args.split_layer, bos=not args.no_bos, concept_dim=2 * args.marks, copies=0, update="marks",
                    keep=args.keep, free_keep=(args.slow,) * args.marks)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent = NPCAgent(cfg).to(dev).eval()
    enc, rng = Encoder(make_tokenizer(cfg), dev, V.CANDS), random.Random(args.seed)

    def data(split, hist, people):
        talk = states(agent, enc, [V.neutral(rng, split, n, cast=[n]) for n in rng.choices(people, k=1500)])
        p = pools(agent, enc, args.concepts, list(CONCEPTS), 3, split="train" if split == "train" else "valid")
        return judged(agent, enc, hist, ConceptLives(p, talk))

    train = data("train", [h for h in load(args.files) if h["split"] == "train"], V.TRAIN_NAMES)
    valid = data("test", load(args.valid), V.TEST_NAMES)
    print(len(train[1]), "histories to learn from,", len(valid[1]), "to choose by", flush=True)
    found = []
    for long in args.long:
        net, score = fit(train, valid, args.marks, args.keep, args.slow, args.starts, args.seed, args.steps, long_share=long, dropout=args.dropout)
        found.append((float(score.median()), float(score.min()), int(score.argmin()), net))
        print(f"{long} of them long: score of each start", [round(s, 4) for s in score.tolist()], flush=True)
    _, score, best, net = min(found, key=lambda f: f[0])  # the share by its usual start: the best of all starts is mostly luck
    agent.write_head.free.weight.data = net.map[best].T.detach().clone()
    agent.write_head.free.bias.data = net.map_b[best, 0].detach().clone()
    heads = {k: v for k, v in agent.heads_state_dict().items() if k.startswith("write_head.free.")}
    torch.save({"cfg": asdict(cfg), "heads": heads, "meta": {"args": vars(args), "score": score}}, args.out)


if __name__ == "__main__":
    main()

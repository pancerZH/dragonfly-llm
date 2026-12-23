"""How much of what opinions.py's teacher says can which memory hold? Without the LM: every rung gets the deeds of one person in
order, keeps some numbers, and a small network answers the four situations from them.

    the usual kind      nothing but the shares of the answers
    latest deed         a table by the type of the last deed
    milestone 1         a table by the stance of its rule (keep 0.5, violence twice)
    keep L              the store's formula with every keep, and a network
    keep 0.5, 0.8, 0.97 the formula at three paces at once
    table               the learned update, two copies (store.py)
    table + look        and a write weighed by what is known of the person
    any memory          a recurrent network on the types: what types and order can tell at all
    any memory, words   the same with what the base's early layers make of each sentence: what is lost by keeping only types

`right`: how often the rung's first choice is what the teacher said, one answer of its two at a time; `ce`: its cross-entropy.
Held-out people and sentences. `itself`: how often the teacher's two answers are the same. The rungs run on the CPU; reading the
sentences wants a GPU.

    uv run --group llm python -m dragonfly.npc.opinion_ladder data/npc/opinions-[ab][0-9].json --out runs/npc/teacher/ladder.json
    uv run --group llm python -m dragonfly.npc.opinion_ladder data/npc/opinions-*[0-9g].json --judge ckpt/judge-teacher.pt

`--judge` only fits the network of "any memory" and saves it: train.py --judge labels the village's own decisions with it.
"""

from __future__ import annotations

import argparse
import json
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.fit_update import kept, new_reader, tensors
from dragonfly.npc.opinions import SITUATIONS
from dragonfly.npc.store import NOTHING, SLOTS, ExactWriteHead

SIZES = [len(options) for options, _ in SITUATIONS.values()]


def load(files):
    rows = [h for f in files for h in json.load(open(f))]
    return [h for h in rows if None not in h["thought"]]


def shares(rows):
    """(N, options of all situations): the share of the teacher's answers each option got."""
    return torch.tensor([[sum(t[k] == o for t in h["thought"]) / len(h["thought"]) for k, (options, _) in SITUATIONS.items()
                          for o in options] for h in rows])


def losses(logits, target):
    """Cross-entropy per history and situation, and how often the first choice is right."""
    ce, right = [], []
    for z, t in zip(logits.split(SIZES, -1), target.split(SIZES, -1)):
        ce.append(-(t * z.log_softmax(-1)).sum(-1))
        right.append(t.gather(-1, z.argmax(-1, keepdim=True))[..., 0])
    return torch.stack(ce, 1), torch.stack(right, 1)


class ByStore(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        copies = kw.get("copies", 1)
        self.head = ExactWriteHead(1, SLOTS * copies, rank=1, **kw)
        self.reader = new_reader(SLOTS * copies, sum(SIZES))

    def forward(self, types, words):
        return self.reader(kept(self.head, types))


class Paces(nn.Module):
    """The formula several times over, each with a pace of its own."""

    def __init__(self, keeps):
        super().__init__()
        self.heads = nn.ModuleList(ExactWriteHead(1, SLOTS, rank=1, keep=k) for k in keeps)
        self.reader = new_reader(SLOTS * len(keeps), sum(SIZES))

    def forward(self, types, words):
        return self.reader(torch.cat([kept(h, types) for h in self.heads], -1))


class ByNetwork(nn.Module):
    """Any memory: a recurrent network over the deeds."""

    def __init__(self, n_words=0, hidden=64):
        super().__init__()
        self.words = nn.Linear(n_words, 32) if n_words else None
        self.net = nn.GRU(7 + (32 if n_words else 0), hidden, batch_first=True)
        self.reader = new_reader(hidden, sum(SIZES))

    def forward(self, types, words):
        source, kind = types.unbind(-1)
        x = torch.cat([F.one_hot(source, 3), F.one_hot(kind, NOTHING + 1)], -1).float()
        if self.words is not None:
            x = torch.cat([x, self.words(F.dropout(words, 0.3, self.training))], -1)
        last = (kind < NOTHING).sum(1) - 1
        return self.reader(self.net(x)[0][torch.arange(len(x)), last])


class Judge:
    """What the teacher would do about somebody with this record, for any record: ByNetwork, on the last deeds."""

    LATEST = 40

    def __init__(self, path):
        self.net = ByNetwork()
        self.net.load_state_dict(torch.load(path, weights_only=True))
        self.net.eval()
        self.known = {}

    @torch.no_grad()
    def __call__(self, acts):
        """{situation: the probability of each option}"""
        acts = tuple(acts[-self.LATEST:])
        if acts not in self.known:
            z = self.net(tensors([acts]), None)[0].split(SIZES)
            self.known[acts] = {k: tuple(x.softmax(-1).tolist()) for k, x in zip(SITUATIONS, z)}
        return self.known[acts]


class ByTable(nn.Module):
    """A share of answers per class: `classes` (N,) are looked up."""

    def __init__(self, n):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n, sum(SIZES)))

    def forward(self, classes, words):
        return self.logits[classes]


def fit(model, data, val, steps=3000, batch=256, seed=0):
    """Adam with weight decay; the weights of the best step on `val`."""
    g = torch.Generator().manual_seed(seed)
    slow = [p for n, p in model.named_parameters() if ".table_" in n]
    fast = [p for n, p in model.named_parameters() if ".table_" not in n]
    opt = torch.optim.AdamW([{"params": fast, "lr": 2e-3, "weight_decay": 0.03}, {"params": slow, "lr": 1e-2, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
    x, words, y = data
    best = math.inf, None
    for i in range(steps):
        model.train()
        j = torch.randint(len(x), (batch,), generator=g)
        loss = losses(model(x[j], words[j]), y[j])[0].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % 100 == 99:
            model.eval()
            with torch.no_grad():
                v = float(losses(model(*val[:2]), val[2])[0].mean())
            if v < best[0]:
                best = v, {k: p.detach().clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best[1])
    return model.eval()


@torch.no_grad()
def sentence_vectors(rows, T, n=64):
    """(N, T, n): each deed's sentence as the base's early layers leave it at its end and on average; the first n directions."""
    from dragonfly.npc.model import NPCAgent, NPCConfig
    from dragonfly.npc.train import make_tokenizer

    cfg = NPCConfig()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    agent, tok = NPCAgent(cfg).to(dev).eval(), make_tokenizer(cfg)
    deeds = [[t for t, r in zip(h["steps"], h["records"]) if r and r[0] == h["name"]] for h in rows]
    texts = sorted({t.replace(h["name"], "Sam") for h, x in zip(rows, deeds) for t in x}, key=len)
    out = []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], return_tensors="pt", padding=True)
        mask = enc["attention_mask"].to(dev)
        h = agent.sentence_states(enc["input_ids"].to(dev), mask).float()
        h = F.rms_norm(h, h.shape[-1:])
        out.append(torch.cat([h[torch.arange(len(h)), mask.sum(1) - 1], (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)], 1).cpu())
    x = torch.cat(out)
    x = x - x.mean(0)
    x = x @ torch.pca_lowrank(x, n, center=False)[2]
    x = x / x.std(0)
    at = {t: i for i, t in enumerate(texts)}
    res = torch.zeros(len(rows), T, n)
    for i, (h, d) in enumerate(zip(rows, deeds)):
        assert len(d) == len(h["acts"])
        for j, t in enumerate(d):
            res[i, j] = x[at[t.replace(h["name"], "Sam")]]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--words", action="store_true", help="also the rung that reads the sentences (loads the base)")
    ap.add_argument("--save", help="file for the best table + look, as train.py --init takes it")
    ap.add_argument("--judge", help="only fit the network that answers like the teacher, and save it here")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = load(args.files)
    y, types = shares(rows), tensors([h["acts"] for h in rows])
    words = sentence_vectors(rows, types.size(1)) if args.words else torch.zeros(*types.shape[:2], 1)
    V.set_rule("0.5,2,0.5")
    latest = types[torch.arange(len(types)), (types[..., 1] < NOTHING).sum(1) - 1] @ torch.tensor([3, 1])
    stance = torch.tensor([V.KINDS.index(V.attitude(h["acts"])) for h in rows])
    pick = random.Random(0)
    held = [pick.random() < 0.12 for _ in rows]
    part = {"train": [i for i, h in enumerate(rows) if h["split"] == "train" and not held[i]],
            "val": [i for i, h in enumerate(rows) if h["split"] == "train" and held[i]],
            "test": [i for i, h in enumerate(rows) if h["split"] == "test"]}
    old = stance[part["test"]]  # not needed for the fit: where the teacher leaves milestone 1's rule
    same = torch.tensor([[float(h["thought"][0][k] == h["thought"][1][k]) for k in SITUATIONS] for h in rows])
    print({k: len(v) for k, v in part.items()}, "itself", [round(x, 3) for x in same[part["test"]].mean(0).tolist()], flush=True)
    rungs = {"the usual kind": (lambda: ByTable(1), torch.zeros(len(rows), dtype=torch.long)),
             "latest deed": (lambda: ByTable(9), latest), "milestone 1": (lambda: ByTable(3), stance)}
    rungs |= {f"keep {k}": (lambda k=k: ByStore(keep=k), types) for k in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0)}
    rungs |= {"table": (lambda: ByStore(update="table", copies=2), types),
              "table + look": (lambda: ByStore(update="table", copies=2, look=32, look_noise=0.1), types),
              "keep 0.5, 0.8, 0.97": (lambda: Paces((0.5, 0.8, 0.97)), types), "any memory": (ByNetwork, types)}
    if args.words:
        rungs["any memory, words"] = (lambda: ByNetwork(words.size(-1)), types)
    long = (types[part["test"]][..., 1] < NOTHING).sum(1) > 10
    if args.judge:
        torch.manual_seed(0)
        cut = {k: (types[v], words[v], y[v]) for k, v in part.items()}
        model = fit(ByNetwork(), cut["train"], cut["val"])
        with torch.no_grad():
            ce, right = losses(model(*cut["test"][:2]), cut["test"][2])
        for name, some in (("up to 10 deeds", ~long), ("longer", long)):
            print(f"{name}: ce", [round(x, 3) for x in ce[some].mean(0).tolist()], "right", [round(x, 3) for x in right[some].mean(0).tolist()])
        return torch.save(model.state_dict(), args.judge)
    res = {"itself": same[part["test"]].mean(0).tolist()}
    for name, (new, x) in rungs.items():
        got, best = [], (math.inf, None)
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            cut = {k: (x[v], words[v], y[v]) for k, v in part.items()}
            model = fit(new(), cut["train"], cut["val"], seed=seed)
            with torch.no_grad():
                ce, right = losses(model(*cut["test"][:2]), cut["test"][2])
                seen = losses(model(*cut["val"][:2]), cut["val"][2])[0].mean()
            got.append({"ce": ce.mean().item(), "ce long": ce[long].mean().item() if long.any() else 0.0, "ce short": ce[~long].mean().item(),
                        "ce val": seen.item(), "right": right.mean(0).tolist(),
                        "by stance": [ce[old == i].mean().item() for i in range(3)]})
            best = min(best, (seen.item(), model), key=lambda b: b[0])
        res[name] = got
        mean = lambda k: sum(g[k] for g in got) / len(got)  # noqa: E731
        print(f"{name:18s} ce {mean('ce'):.3f} ({min(g['ce'] for g in got):.3f}-{max(g['ce'] for g in got):.3f})  known sentences "
              f"{mean('ce val'):.3f}  up to 10 deeds {mean('ce short'):.3f}, more {mean('ce long'):.3f}  right", [round(sum(g["right"][i] for g in got) / len(got), 3) for i in range(4)], flush=True)
        if name == "table + look" and args.save:
            torch.save({"heads": {f"write_head.{k}": v for k, v in best[1].head.state_dict().items() if k.startswith("table_")}},
                       args.save)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

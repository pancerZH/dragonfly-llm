"""How well does a frozen base already know a person's type from one sentence? (for picking a base and split layer)

A linear probe (kind / cheat / violent) on last-token and mean-pooled states at relative depths, trained on
training names and actions, scored on held-out names with held-out actions (test, test2). Each cell is
accuracy and, in brackets, how many held-out actions the probe gets wrong more often than right.

    uv run --group llm python -m dragonfly.npc.base_probe --model Qwen/Qwen3.5-2B-Base --out runs/npc/probe-q35-2b.json
"""

from __future__ import annotations

import argparse
import json
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dragonfly.npc import village as V
from dragonfly.npc.data import TEST_NAMES, TRAIN_NAMES
from dragonfly.npc.model import use_torch_conv_if_wide

DEPTHS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]


def sentences(rng, asplit, n):
    psplit = "train" if asplit == "train" else "test"
    names = TRAIN_NAMES if asplit == "train" else TEST_NAMES
    xs, ys, acts = [], [], []
    for _ in range(n):
        k = rng.randrange(3); a = rng.choice(V.ACTIONS[V.KINDS[k]][asplit])
        xs.append(" " + rng.choice(V.PREFIX[psplit]) + f"{rng.choice(names)} {a}.")
        ys.append(k); acts.append(a)
    return xs, torch.tensor(ys), acts


@torch.no_grad()
def features(lm, tok, xs):
    last_o, mean_o = [], []
    for i in range(0, len(xs), 32):
        e = tok(xs[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
        hs = lm(**e, output_hidden_states=True, logits_to_keep=1).hidden_states
        idx = [max(1, round(f * (len(hs) - 1))) for f in DEPTHS]
        m = e["attention_mask"].float()
        last = e["attention_mask"].sum(1) - 1
        hl = torch.stack([F.rms_norm(hs[l].float(), (hs[l].size(-1),)) for l in idx], 1)
        last_o.append(hl[torch.arange(len(last)), :, last].cpu())
        mean_o.append(((hl * m[:, None, :, None]).sum(2) / m.sum(1)[:, None, None]).cpu())
    return torch.cat(last_o), torch.cat(mean_o), idx


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    W = torch.zeros(X.size(1), 3, requires_grad=True); b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(400):
        loss = F.cross_entropy(((X - mu) / sd) @ W + b, y) + 1e-3 * W.pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: (((Z - mu) / sd) @ W + b).argmax(1)


def by_action(acts, hits):
    """action -> (right, seen)"""
    out = {}
    for a, h in zip(acts, hits):
        r, n = out.get(a, (0, 0)); out[a] = (r + h, n + 1)
    return out



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    use_torch_conv_if_wide(lm)
    rng = random.Random(0)
    xtr, ytr, _ = sentences(rng, "train", 3000)
    tr = features(lm, tok, xtr)
    tests = {a: sentences(rng, a, 600) for a in ("test", "test2")}
    te = {a: features(lm, tok, t[0]) for a, t in tests.items()}
    out = {"model": args.model, "layers": tr[2]}
    for pi, pool in enumerate(("last", "mean")):
        row = []
        for li in range(len(DEPTHS)):
            predict = fit(tr[pi][:, li], ytr)
            cell = []
            for a, (_, y, acts) in tests.items():
                pred = predict(te[a][pi][:, li])
                right = by_action(acts, (pred == y).tolist())
                cell.append((round((pred == y).float().mean().item(), 3), sum(r <= n / 2 for r, n in right.values())))
            row.append(cell)
        out[pool] = row
        print(pool, " ".join(f"L{tr[2][i]}:{c[0][0]:.3f}({c[0][1]})/{c[1][0]:.3f}({c[1][1]})" for i, c in enumerate(row)),
              flush=True)
    if args.out:
        json.dump(out, open(args.out, "w"))


if __name__ == "__main__":
    main()

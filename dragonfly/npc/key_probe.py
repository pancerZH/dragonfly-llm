"""Can a contextual key find the right person? A no-training check on the frozen LM's hidden states.

W_fast's key is the token's input embedding (u = normalize(x0)): "he" or "the blacksmith" cannot reach the
memory filed under "Sam". The LM's attention resolves such references; this checks from which layer on its
hidden state at a reference is closest to the hidden state at the right person's name, among three people
introduced in the same text. Two readouts per layer: the raw cosine after centring the layer, and a learned
linear key (d -> 64, a softmax over the three people, the shape a trained key projection would take)
fitted on items with one half of the names and trades and tested on the other half:

    name         a later plain mention of the name (control)
    pronoun      "he", three men in the story, the one meant is the latest one alone in a scene
    description  "the blacksmith", each person introduced with a trade
    kin          "Sam's brother": should not be Sam (rate at which it lands on Sam, vs 1/3 by chance; not fitted)

    uv run --group llm python -m dragonfly.npc.key_probe --device cpu --out runs/npc/key-probe.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MEN = ("David John Peter Mark James Paul Tom Jack Ben Sam Leo Max Hugo Owen Adam Noah Liam Ryan Ivan Omar Raj "
       "Diego Marco Felix Oscar Victor Martin Carl Edgar Frank Henry Isaac Jonas Karl Otto Pablo Simon Walter "
       "Bruno Dante Hector Kevin Milo Pedro Vince Ethan George Ian Kyle Mason Ralph Theo Wade Colin Eric Gavin").split()
TRADES = ("blacksmith baker miller weaver fisherman potter carpenter shepherd tailor butcher "
          "mason hunter farmer brewer cobbler").split()
FILL = (" The sun was low over the hills.", " A dog barked somewhere.", " The market was busy that day.",
        " Rain had fallen in the night.", " Smoke rose from the chimneys.")


def item(rng, kind, men=MEN, trades_pool=TRADES):
    """Text as (segment, tag) pairs: tag ("key", i) marks person i's name in the introduction, "ref" the
    reference; the state at the segment's last token is used. Returns (segments, target index)."""
    a, b, c = rng.sample(men, 3)
    people = [a, b, c]
    trades = rng.sample(trades_pool, 3)
    seg = []
    for i, (n, t) in enumerate(zip(people, trades)):
        seg += [(" " + n, ("key", i)), (f" is the {t}." if kind != "pronoun" else " lives in the village.", None)]
    seg.append((rng.choice(FILL), None))
    tgt = rng.randrange(3)
    others = [p for j, p in enumerate(people) if j != tgt]
    if kind == "name":
        seg += [(" Later,", None), (" " + people[tgt], "ref"), (" walks up to you.", None)]
    elif kind == "description":
        seg += [(" Later, the", None), (" " + trades[tgt], "ref"), (" walks up to you.", None)]
    elif kind == "pronoun":
        seg += [(f" {others[0]} and {others[1]} went to the market.", None),
                (f" {people[tgt]} stayed home alone.", None), (" Later,", None), (" he", "ref"),
                (" walks up to you.", None)]
    elif kind == "kin":
        seg += [(" Later,", None), (f" {people[tgt]}'s", None), (" brother", "ref"), (" walks up to you.", None)]
    return seg, tgt


def positions(tok, seg):
    """Token index of the last token of every tagged segment."""
    text, spans = "", []
    for s, tag in seg:
        spans.append((len(text), len(text) + len(s), tag))
        text += s
    enc = tok(text, return_offsets_mapping=True)
    out = {}
    for lo, hi, tag in spans:
        if tag is not None:
            out[tag] = max(j for j, (a, b) in enumerate(enc["offset_mapping"]) if a < hi and b > lo)
    return enc["input_ids"], out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B-Base")
    ap.add_argument("--n", type=int, default=150, help="items per kind")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", help="save / reuse the collected states here")
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()
    kinds = ("name", "pronoun", "description", "kin")
    half = {"train": (MEN[::2], TRADES[::2]), "test": (MEN[1::2], TRADES[1::2])}
    rows = {sp: [] for sp in half}  # (kind, target, keys [L+1, 3, d], ref [L+1, d])
    if args.cache and os.path.exists(args.cache):
        rows, half = torch.load(args.cache), {}
    for sp, (men, trades) in half.items():
        for kind in kinds:
            for _ in range(args.n):
                seg, tgt = item(rng, kind, men, trades)
                ids, pos = positions(tok, seg)
                hs = lm(torch.tensor([ids], device=args.device), output_hidden_states=True).hidden_states
                H = torch.stack([h[0] for h in hs]).float().cpu()  # [L+1, T, d]
                rows[sp].append((kind, tgt, H[:, [pos[("key", i)] for i in range(3)]], H[:, pos["ref"]]))
    if args.cache and half:
        torch.save(rows, args.cache)
    allr = rows["train"] + rows["test"]
    mean = torch.cat([torch.cat([k, r[:, None]], 1) for _, _, k, r in allr], 1).mean(1, keepdim=True)  # [L+1, 1, d]
    res = {"args": vars(args), "raw": {}, "learned": {}}

    def stack(rs, layer):
        K = torch.stack([k[layer] for _, _, k, _ in rs]) - mean[layer]
        R = torch.stack([r[layer] for _, _, _, r in rs]) - mean[layer]
        return K, R, torch.tensor([t for _, t, _, _ in rs])

    def rates(rs, pred):
        return {k: round(sum(int(p) == t for (kk, t, _, _), p in zip(rs, pred) if kk == k) /
                         sum(kk == k for kk, *_ in rs), 3) for k in kinds}

    for layer in range(mean.size(0)):
        K, R, T = stack(rows["test"], layer)
        res["raw"][layer] = rates(rows["test"], F.cosine_similarity(K, R[:, None], dim=-1).argmax(1))
        if layer % 2 == 0:
            torch.manual_seed(0)
            P = torch.nn.Linear(K.size(-1), 64, bias=False)
            opt = torch.optim.Adam(P.parameters(), lr=1e-3, weight_decay=1e-4)
            fit = [r for r in rows["train"] if r[0] != "kin"]  # a brother is no one of the three: no target
            Kt, Rt, Tt = stack(fit, layer)
            with torch.enable_grad():
                for _ in range(300):
                    opt.zero_grad()
                    logit = F.cosine_similarity(P(Kt), P(Rt)[:, None], dim=-1) / 0.1
                    F.cross_entropy(logit, Tt).backward()
                    opt.step()
            with torch.no_grad():
                res["learned"][layer] = rates(rows["test"], F.cosine_similarity(P(K), P(R)[:, None], dim=-1).argmax(1))
        print(layer, "raw", res["raw"][layer], "learned", res["learned"].get(layer), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

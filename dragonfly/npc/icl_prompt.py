"""Trained ICL baseline: a soft prompt that teaches the frozen base to answer from the life in its context.

Same frozen base, same trained NPC heads (M_phys carries the drives) with W = 0, same training lives
as the memory run; the only new parameters are P learned input embeddings before the text. Each labeled
step becomes one query: every earlier step of its life as text, then the step itself. The crowd test
(crowd.py --prompt) then puts it beside the W_fast memory on the same probes.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from dragonfly.npc import village as V
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer


def queries(life):
    out = []
    for t, st in enumerate(life.steps):
        if st.label >= 0:
            ctx = "".join(s.text for s in life.steps[:t])
            out.append(V.Step(ctx + st.text, st.kind, st.state, st.label, st.cand, st.name, st.tag))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="NPC checkpoint whose base and drive heads are reused (frozen)")
    ap.add_argument("--n_prefix", type=int, default=16)
    ap.add_argument("--k_steps", type=int, default=16)
    ap.add_argument("--lives", type=int, default=16, help="lives sampled per step")
    ap.add_argument("--batch_size", type=int, default=64, help="queries per step")
    ap.add_argument("--micro", type=int, default=16, help="queries per forward pass (gradient accumulation)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min_cast", type=int, default=1)
    ap.add_argument("--drive_dropout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    V.MIN_CAST, V.DRIVE_DROPOUT = args.min_cast, args.drive_dropout
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = "cuda"
    agent, _ = NPCAgent.load(args.ckpt, dev)
    for p in agent.parameters():
        p.requires_grad_(False)
    enc = Encoder(make_tokenizer(agent.cfg.model_name), dev, V.CANDS)
    emb = agent.lm.get_input_embeddings().weight
    prefix = torch.nn.Parameter(emb[torch.randint(0, emb.size(0), (args.n_prefix,))].detach().float().clone())
    opt = torch.optim.AdamW([prefix], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 100) * max(0.1, 1 - i / args.steps))
    log, t0 = [], time.time()
    for it in range(args.steps):
        qs = [q for _ in range(args.lives) for q in queries(V.sample_life(rng, args.k_steps, "train"))]
        qs = rng.sample(qs, min(args.batch_size, len(qs)))
        opt.zero_grad(set_to_none=True)
        loss, hits, tags = 0.0, [], []
        for i in range(0, len(qs), args.micro):
            b = enc.batch(qs[i:i + args.micro])
            logits, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"],
                                      agent.init_W(len(b["label"]), dev), write=False, prefix=prefix)
            logits = logits.masked_fill(~b["cand_mask"], -1e9)
            part = F.cross_entropy(logits, b["label"], reduction="sum") / len(qs)
            part.backward()
            loss += float(part.detach())
            hits += (logits.argmax(1) == b["label"]).tolist(); tags += b["tags"]
        torch.nn.utils.clip_grad_norm_([prefix], 1.0)
        opt.step(); sched.step()
        if it % 50 == 0 or it == args.steps - 1:
            acc = {}
            for tag, hit in zip(tags, hits):
                a = acc.setdefault(tag, [0, 0]); a[0] += hit; a[1] += 1
            row = {"it": it, "ce": round(loss, 4), "acc": {k: round(h / n, 2) for k, (h, n) in sorted(acc.items())},
                   "sec": round(time.time() - t0, 1)}
            log.append(row)
            print(json.dumps(row), flush=True)
    torch.save({"prefix": prefix.detach().cpu(), "ckpt": args.ckpt, "args": vars(args), "log": log}, args.save)


if __name__ == "__main__":
    main()

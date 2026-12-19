"""Recompute a JS tank rollout (web/tools/parity.mjs dump) in PyTorch and compare logits and W."""

from __future__ import annotations

import json
import sys

import numpy as np
import torch

from dragonfly.core import DragonflyAgent

NOVEL_KEY = 1000
ACT_TOK = (4, 5, 6, 7)


@torch.no_grad()
def main() -> None:
    dump = json.load(open(sys.argv[1]))
    agent, _ = DragonflyAgent.load_checkpoint(sys.argv[2] if len(sys.argv) > 2 else "ckpt/starter-v10b-k8-s0.pt", device="cpu")
    agent.float()
    vecs = {int(k): torch.tensor(v) for k, v in dump["vecs"].items()}
    emb = agent.base.tok_emb.weight
    W = agent.init_W(1, "cpu")
    max_dl, agree = 0.0, 0
    for st in dump["steps"]:
        keys = [1] + st["prev"] + [8 if st["act"] is None else ACT_TOK[st["act"]]] + st["curr"] + [3, 2]
        x0 = torch.stack([vecs[k - NOVEL_KEY] if k >= NOVEL_KEY else emb[k] for k in keys])[None].clone()
        x0[0, -2] = agent.fb_proj(torch.tensor(st["fb"], dtype=torch.float32))
        logits, W = agent.forward_embeds(x0, torch.tensor([[st["s"]]]), W, write=True)
        js = np.array(st["logits"])
        max_dl = max(max_dl, float(np.abs(logits[0].numpy() - js).max()))
        agree += int(int(logits.argmax()) == int(js.argmax()))
    dW = float(np.abs(W.numpy().ravel() - np.array(dump["W_final"])).max())
    n = len(dump["steps"])
    print(f"steps={n} argmax_agree={agree}/{n} max|dlogit|={max_dl:.2e} final max|dW|={dW:.2e}")


if __name__ == "__main__":
    main()

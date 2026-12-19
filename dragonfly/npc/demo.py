"""Free-text demo: live through a few sentences, then let the NPC continue prompts in its own words.

    uv run --group llm python -m dragonfly.npc.demo --ckpt ckpt/npc-v1-q06b-s0.pt
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import make_tokenizer

LIFE = [
    " Yesterday, Vera brought you medicine when you were sick.",
    " Otto cheated you at cards.",
    " Late at night, Hugo chased you with an axe.",
    " A dog barks in the distance.",
]
PROMPTS = [" Vera walks up to you. You", " Otto walks up to you. You", " Hugo walks up to you. You",
           " A stranger walks up to you. You", " A merchant offers you bread for a coin. You",
           " The innkeeper offers you a bed for the night. You"]


@torch.no_grad()
def live(agent, tok, sentences, state):
    W = agent.init_W(1, "cuda")
    for text in sentences:
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        mask = torch.ones_like(ids)
        _, W, _ = agent.step(ids, mask, mask.sum(1) - 1, ids[:, -1:], state, W)
    return W


@torch.no_grad()
def generate(agent, tok, prompt, state, W, n_tokens=12):
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    for _ in range(n_tokens):
        x0 = agent.lm.get_input_embeddings()(ids)
        x = x0 + (torch.bmm(F.normalize(x0.float(), dim=-1), W) @ agent.v_concept).to(x0.dtype)
        agent._ctx = {"write": False, "state": state}
        try:
            h = agent.lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1]
        finally:
            agent._ctx = None
        nxt = agent.lm.lm_head(h).argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        if "\n" in tok.decode(nxt[0]) or tok.decode(nxt[0]).strip() in (".", "!", "?"):
            break
    return tok.decode(ids[0, len(tok(prompt).input_ids):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()
    agent, _ = NPCAgent.load(args.ckpt)
    tok = make_tokenizer(agent.cfg.model_name)
    sd = agent.cfg.state_dim
    states = {"calm": [0.0] * sd}
    if sd == 3:
        states |= {"hungry": [1.0, 0.0, 0.0], "full": [-1.0, 0.0, 0.0], "tired": [0.0, 1.0, 0.0],
                   "afraid": [0.0, 0.0, 1.0]}
    for label, s in states.items():
        st = torch.tensor([s], device="cuda")
        W = live(agent, tok, LIFE, st)
        print(f"== {label}")
        for p in PROMPTS:
            plain = generate(agent, tok, p, torch.zeros_like(st), agent.init_W(1, "cuda"))
            print(f"  {p.strip()!r}\n      NPC: {generate(agent, tok, p, st, W)!r}\n      base: {plain!r}")


if __name__ == "__main__":
    main()

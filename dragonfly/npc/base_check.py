"""Checks before training the NPC on a new base: does NPCAgent wrap it correctly, and what does it cost?

    candidate tokens         greet / avoid / flee (etc.) must each be one token
    base_hidden path         NPCAgent's own forward vs the model's input_ids forward: ~0
    identity                 W = 0, s = 0: candidate logits equal the plain LM's
    one BPTT step            16-step lives, eager: seconds, peak memory, every trainable parameter gets a gradient

    uv run --group llm python -m dragonfly.npc.base_check --model LiquidAI/LFM3-1.7B-Base --split_layer 10
"""

from __future__ import annotations

import argparse
import random
import time

import torch
from transformers import AutoModelForCausalLM

from dragonfly.npc import village as V
from dragonfly.npc.model import NPCAgent, NPCConfig, use_torch_conv_if_wide
from dragonfly.npc.train import Encoder, make_tokenizer, train_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split_layer", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=14)
    ap.add_argument("--no_bos", action="store_true", help="the base has no start token")
    args = ap.parse_args()
    cfg = NPCConfig(model_name=args.model, split_layer=args.split_layer, bos=not args.no_bos)
    tok = make_tokenizer(cfg)
    enc = Encoder(tok, "cuda", V.CANDS)
    print("cands", {k: tok.convert_ids_to_tokens(v) for k, v in enc.cands.items()})
    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).eval()
    use_torch_conv_if_wide(lm)
    rng = random.Random(0)
    steps = [s for _ in range(4) for s in V.sample_life(rng, 16, "train").steps][:24]
    b = enc.batch(steps)
    print("first ids", b["ids"][0, :4].tolist(), tok.convert_ids_to_tokens(b["ids"][0, :4].tolist()))
    with torch.no_grad():
        inner = getattr(lm.model, "language_model", lm.model)
        ref = inner.cuda()(input_ids=b["ids"], attention_mask=b["mask"]).last_hidden_state.float().cpu()
        inner.cpu(); torch.cuda.empty_cache()
    agent = NPCAgent(cfg, lm=lm, tok=tok).cuda()
    print("GPU after load %.1f GB" % (torch.cuda.memory_allocated() / 2**30))
    with torch.no_grad():
        h = agent.base_hidden(b["ids"], b["mask"]).float().cpu()
        m = b["mask"].bool().cpu()
        print("base_hidden vs input_ids path max|diff|", float((h - ref)[m].abs().max()))
        lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], torch.zeros_like(b["state"]),
                              agent.init_W(len(steps), "cuda"), write=False)
        hl = agent.base_hidden(b["ids"], b["mask"])[torch.arange(len(steps), device="cuda"), b["last_idx"]]
        plain = torch.einsum("bd,bcd->bc", hl.float(), agent.lm.get_output_embeddings().weight[b["cand_ids"]].float())
        print("identity max|diff|", float((lg - plain).abs().max()))
    torch.cuda.reset_peak_memory_stats()
    lives = [V.sample_life(rng, 16, "train") for _ in range(args.batch_size)]
    t = time.time()
    out, _, read, _ = train_pass(agent, enc, lives, agent.init_W(len(lives), "cuda"), kl_share=0.33)
    (read.sum() + sum(lg.logsumexp(1).mean() + kl for lg, _, kl in out)).backward()
    torch.cuda.synchronize()
    print("eager training step %.2fs  peak %.1f GB  grads ok: %s" % (
        time.time() - t, torch.cuda.max_memory_allocated() / 2**30,
        all(p.grad is not None for p in agent.trainable_parameters())))


if __name__ == "__main__":
    main()

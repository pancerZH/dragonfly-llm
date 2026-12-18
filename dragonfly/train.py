"""Single-stage end-to-end joint BPTT developmental trainer (`dragonfly/train.py`).

Pure downstream action cross-entropy + training-only metabolic write cost (`metabolic_write_weight`):
  - Zero `aux_head`, zero `inj_delta`, zero artificial noise/jitter.
  - Optimizers: `agent.make_optimizers()` (Muon on 2-D Transformer block matrices, AdamW on the rest).
  - Exact `0.0` weight drift on held-out OOD token IDs `32..95`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from dragonfly.core import DragonflyAgent, DragonflyConfig, metabolic_write_weight
from dragonfly.data import generate_dataset
from dragonfly.env import (
    MAX_NOVEL,
    NOVEL_BASE,
    OOD_END,
    OOD_START,
    sample_batch_novel_vecs,
)
from dragonfly.eval import inspect_write_head


def _data_code_hash() -> str:
    """Short content hash of `env.py` + `data.py` so cached datasets auto-invalidate on generator changes."""
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for fname in ("env.py", "data.py"):
        h.update((root / fname).read_bytes())
    return h.hexdigest()[:12]


def _load_or_generate(n_episodes: int, seed_start: int, workers: int, k_steps: int, cache_dir: str | None, split: str):
    if cache_dir:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cpath = cdir / f"{split}_n{n_episodes}_k{k_steps}_s{seed_start}_{_data_code_hash()}.npz"
        if cpath.exists():
            blob = np.load(cpath)
            keys = ("codes", "rphys", "states", "acts", "opts", "flips", "pmeta", "act_probs", "quiet")
            return [blob[k] for k in keys], True
        ds = generate_dataset(n_episodes, seed_start, workers=workers, k_steps=k_steps)
        keys = ("codes", "rphys", "states", "acts", "opts", "flips", "pmeta", "act_probs", "quiet")
        np.savez(cpath, **{k: v for k, v in zip(keys, ds)})
        return ds, False
    return generate_dataset(n_episodes, seed_start, workers=workers, k_steps=k_steps), False


def _embed_chunk_vectorized(
    agent: DragonflyAgent,
    codes: torch.Tensor,
    r_phys: torch.Tensor,
    novel_vecs: torch.Tensor,
    fb_pos: int = -2,
) -> torch.Tensor:
    """Vectorized chunk embedding `(B, C, T, d)` with zero per-step `.any()` CPU-GPU sync or graph breaks."""
    is_nov = codes >= NOVEL_BASE
    safe_ids = torch.where(is_nov, torch.zeros_like(codes), codes)
    x0 = agent.base.tok_emb(safe_ids)
    slot = (codes - NOVEL_BASE).clamp(min=0)
    b_idx = torch.arange(codes.size(0), device=codes.device)[:, None, None].expand_as(slot)
    x0 = torch.where(is_nov.unsqueeze(-1), novel_vecs[b_idx, slot].to(x0.dtype), x0)
    if agent.fb_proj is not None:
        x0 = x0.clone()
        x0[:, :, fb_pos, :] = agent.fb_proj(r_phys.float()).to(x0.dtype)
    return x0


def train_starter(args: argparse.Namespace) -> dict:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    eff_bs = args.batch_size * args.grad_accum
    chunk_k = int(getattr(args, "chunk_k", 16))
    chunk_k = min(chunk_k, args.k_steps)
    quiet_dw_cost = float(getattr(args, "quiet_dw_cost", 0.50))
    bg_w_prob = float(getattr(args, "bg_w_prob", 0.50))
    bg_w_max_norm = float(getattr(args, "bg_w_max_norm", 4.2))
    use_compile = bool(getattr(args, "compile", False)) and device == "cuda"
    cache_dir = getattr(args, "cache_dir", None)
    print(
        f"[dragonfly train] Joint TBPTT (k={args.concept_dim}, K={args.k_steps}, chunk={chunk_k}, steps={args.steps}, "
        f"bs={args.batch_size}x{args.grad_accum}={eff_bs}, n_ep={args.n_episodes}, q_dw={quiet_dw_cost}, "
        f"bg_w={bg_w_prob}@{bg_w_max_norm}, compile={use_compile}, seed={args.seed}, dev={device})...",
        flush=True,
    )

    tr_ds, tr_hit = _load_or_generate(
        args.n_episodes, 100_000 + args.seed * 7_000_000, args.workers, args.k_steps, cache_dir, "train"
    )
    dv_ds, dv_hit = _load_or_generate(
        args.dev_episodes, 90_000_000, args.workers, args.k_steps, cache_dir, "dev"
    )
    tr_codes, tr_rphys, tr_states, tr_acts, _, _, tr_pmeta, tr_act_probs, tr_quiet = tr_ds
    dv_codes, dv_rphys, dv_states, _, dv_opts, dv_flips, dv_pmeta, _, _ = dv_ds
    print(
        f"  Loaded {len(tr_codes)} train ({'cache' if tr_hit else 'gen'}) + {len(dv_codes)} dev ({'cache' if dv_hit else 'gen'}) "
        f"K={args.k_steps} episodes in {time.time() - t0:.1f}s",
        flush=True,
    )

    cfg = DragonflyConfig(
        vocab_size=128,
        n_layer=args.n_layer,
        n_head=6,
        n_kv_head=3,
        d_model=384,
        d_ff=1024,
        max_seq_len=256,
        split_layer=1,
        concept_dim=args.concept_dim,
        key_mode=args.key_mode,
        state_dim=1,
        state_channels=2,
        state_rank=8,
        state_hidden=16,
        fb_dim=2,
        action_dim=4,
        tied_action_ids=None,
    )
    agent = DragonflyAgent(cfg).to(device)
    init_emb = agent.base.tok_emb.weight.detach().clone()
    opt_muon, opt_adam = agent.make_optimizers(
        muon_lr=args.muon_lr, adam_lr=args.adam_lr, momentum=0.95, weight_decay=0.0
    )

    def _run_chunk(
        x_chunk: torch.Tensor,
        s_chunk: torch.Tensor,
        p_chunk: torch.Tensor,
        q_chunk: torch.Tensor,
        W_in: torch.Tensor,
        w_cost_t: torch.Tensor,
        q_cost_t: torch.Tensor,
    ):
        W_cur = W_in
        loss_ce = torch.zeros((), device=x_chunk.device, dtype=torch.float32)
        g_sum = torch.zeros((), device=x_chunk.device, dtype=torch.float32)
        q_loss = torch.zeros((), device=x_chunk.device, dtype=torch.float32)
        q_dw_acc = torch.zeros((), device=x_chunk.device, dtype=torch.float32)
        c_len = x_chunk.size(1)
        for ti in range(c_len):
            lg, W_cur, diag = agent.forward_embeds(x_chunk[:, ti], s_chunk[:, ti], W_cur, write=True, return_diag=True)
            g_sum = g_sum + diag["g_raw_sum"]
            q_mask = q_chunk[:, ti].float()
            q_cnt = q_mask.sum().clamp_min(1.0)
            has_q = (q_mask.sum() > 0.5).float()
            dw_frob = diag["dW"].float().pow(2).sum(dim=(1, 2)).add(1e-8).sqrt()
            g_per = diag["g"].float().sum(dim=1)
            q_dw_mean = ((q_mask * dw_frob).sum() / q_cnt) * has_q
            q_g_mean = ((q_mask * g_per).sum() / q_cnt) * has_q
            q_loss = q_loss + q_dw_mean + 0.15 * q_g_mean
            q_dw_acc = q_dw_acc + q_dw_mean.detach()
            logp = F.log_softmax(lg, dim=-1)
            loss_ce = loss_ce - (p_chunk[:, ti] * logp).sum(dim=-1).mean()
        total = loss_ce + w_cost_t * g_sum + q_cost_t * q_loss
        return total, W_cur, loss_ce.detach(), g_sum.detach(), q_dw_acc.detach()

    chunk_runner = torch.compile(_run_chunk, mode="default") if use_compile else _run_chunk

    rng = np.random.default_rng(args.seed + 17)
    N_ep = len(tr_codes)
    dev_all_opt = dev_recall_opt = dev_flip_opt = 0.0
    history: list[dict] = []

    agent.train()
    for st in range(args.steps):
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        w_cost = metabolic_write_weight(
            st, target_cost=args.write_cost, delay=args.write_cost_delay, ramp=args.write_cost_ramp
        )
        q_cost = metabolic_write_weight(
            st, target_cost=quiet_dw_cost, delay=args.write_cost_delay, ramp=args.write_cost_ramp
        )
        ce_log = 0.0
        g_log = 0.0
        qdw_log = 0.0
        n_chunks = (args.k_steps + chunk_k - 1) // chunk_k

        for _ac in range(args.grad_accum):
            bi = rng.integers(0, N_ep, size=args.batch_size)
            b_codes = torch.from_numpy(tr_codes[bi].astype(np.int64)).to(device)
            b_rphys = torch.from_numpy(tr_rphys[bi]).to(device)
            b_states = torch.from_numpy(tr_states[bi]).to(device)
            b_act_probs = torch.from_numpy(tr_act_probs[bi]).to(device)
            b_quiet = torch.from_numpy(tr_quiet[bi]).to(device)
            b_pmeta = torch.from_numpy(tr_pmeta[bi]).to(device)
            b_vecs = sample_batch_novel_vecs(
                args.batch_size, MAX_NOVEL, cfg.d_model, device, pair_meta=b_pmeta
            )

            W = agent.init_W(args.batch_size, device)
            if bg_w_prob > 0.0:
                # Populate veteran background memory on `bg_w_prob` of episodes (N=16 random concepts,
                # ||W_bg||_F ~ U[1.0, bg_w_max_norm]) so L0-L1 & WriteHead stay invariant to natural
                # O(sqrt(16/d)*||W||) geometric crosstalk on structural tokens in long multi-species lives.
                with torch.no_grad():
                    use_bg = torch.rand((args.batch_size,), device=device) < bg_w_prob
                    if bool(use_bg.any()):
                        nb = int(use_bg.sum().item())
                        U_bg = F.normalize(torch.randn((nb, 16, cfg.d_model), device=device), dim=-1, eps=1e-6)
                        # Mix unbiased & shared-mean concept vectors to cover both balanced and biased multi-species W
                        V_raw = torch.randn((nb, 16, cfg.concept_dim), device=device)
                        bias_dir = F.normalize(torch.randn((nb, 1, cfg.concept_dim), device=device), dim=-1, eps=1e-6)
                        use_bias = (torch.rand((nb, 1, 1), device=device) < 0.5).float()
                        V_bg = F.normalize(V_raw + use_bias * 1.2 * bias_dir, dim=-1, eps=1e-6)
                        W_bg = torch.bmm(U_bg.transpose(1, 2), V_bg)
                        norms = W_bg.pow(2).sum(dim=(1, 2), keepdim=True).add(1e-8).sqrt()
                        target_n = 1.0 + torch.rand((nb, 1, 1), device=device) * max(0.1, bg_w_max_norm - 1.0)
                        W_bg = W_bg * (target_n / norms)
                        # On half of veteran episodes, add mild structural-subspace drift (0.05..0.35)
                        # mimicking residual long-horizon accumulation across structural tokens + fb0
                        add_str = torch.rand((nb,), device=device) < 0.5
                        if bool(add_str.any()):
                            ns = int(add_str.sum().item())
                            fix_u = F.normalize(agent.base.tok_emb.weight[:15].detach().float(), dim=-1, eps=1e-6)
                            coef = torch.randn((ns, 15, cfg.concept_dim), device=device)
                            W_str = torch.einsum("td,ntk->ndk", fix_u, coef)
                            s_norm = W_str.pow(2).sum(dim=(1, 2), keepdim=True).add(1e-8).sqrt()
                            s_tgt = 0.05 + torch.rand((ns, 1, 1), device=device) * 0.30
                            W_bg[add_str] = W_bg[add_str] + W_str * (s_tgt / s_norm)
                        W[use_bg] = W_bg
            w_cost_t = torch.tensor(w_cost, device=device, dtype=torch.float32)
            q_cost_t = torch.tensor(q_cost, device=device, dtype=torch.float32)

            for ci in range(n_chunks):
                t_start = ci * chunk_k
                t_end = min(args.k_steps, t_start + chunk_k)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    x_chunk = _embed_chunk_vectorized(
                        agent, b_codes[:, t_start:t_end], b_rphys[:, t_start:t_end], b_vecs, fb_pos=-2
                    )
                    total_c, W_next, ce_c, g_c, qdw_c = chunk_runner(
                        x_chunk,
                        b_states[:, t_start:t_end],
                        b_act_probs[:, t_start:t_end],
                        b_quiet[:, t_start:t_end],
                        W,
                        w_cost_t,
                        q_cost_t,
                    )
                micro_loss = total_c / float(args.k_steps * args.grad_accum)
                micro_loss.backward()
                W = W_next.detach()
                ce_log += float(ce_c.item()) / float(args.k_steps * args.grad_accum)
                g_log += float(g_c.item()) / float(args.k_steps * args.grad_accum)
                qdw_log += float(qdw_c.item()) / float(args.k_steps * args.grad_accum)

        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)

        if st < args.warmup_steps:
            frac = float(st + 1) / float(max(1, args.warmup_steps))
        else:
            prog = float(st - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps - 1))
            frac = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * frac
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * frac
        opt_muon.step()
        opt_adam.step()

        if (st + 1) % args.log_every == 0 or st + 1 == args.steps:
            agent.eval()
            ok_all = tot_all = ok_rec = ok_fl = tot_fl = 0
            g_dev = torch.Generator(device=device).manual_seed(99)
            with torch.no_grad():
                for i0 in range(0, len(dv_codes), 64):
                    sub_c = torch.from_numpy(dv_codes[i0 : i0 + 64].astype(np.int64)).to(device)
                    sub_r = torch.from_numpy(dv_rphys[i0 : i0 + 64]).to(device)
                    sub_s = torch.from_numpy(dv_states[i0 : i0 + 64]).to(device)
                    sub_pm = torch.from_numpy(dv_pmeta[i0 : i0 + 64]).to(device)
                    vv = sample_batch_novel_vecs(
                        sub_c.size(0), MAX_NOVEL, cfg.d_model, device, pair_meta=sub_pm, rng_torch=g_dev
                    )
                    Wd = agent.init_W(sub_c.size(0), device)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                        for t in range(args.k_steps):
                            x0 = agent.embed_tokens(
                                sub_c[:, t, :],
                                r_phys=sub_r[:, t, :],
                                fb_pos=-2,
                                novel_vecs=vv,
                                novel_base=NOVEL_BASE,
                            )
                            lg_d, Wd = agent.forward_embeds(x0, sub_s[:, t, :], Wd, write=True)
                            pred = lg_d.argmax(-1).cpu().numpy()
                            hits = dv_opts[i0 : i0 + 64, t][np.arange(len(pred)), pred].astype(bool)
                            fl = dv_flips[i0 : i0 + 64, t].astype(bool)
                            ok_all += int(hits.sum())
                            tot_all += len(pred)
                            ok_fl += int((hits & fl).sum())
                            tot_fl += int(fl.sum())
                            if t == args.k_steps - 1:
                                ok_rec += int(hits.sum())
            dev_all_opt = ok_all / float(max(1, tot_all))
            dev_recall_opt = ok_rec / float(max(1, len(dv_codes)))
            dev_flip_opt = ok_fl / float(max(1, tot_fl))
            wb_s = inspect_write_head(agent, device)
            rec = {
                "step": st + 1,
                "ce": round(ce_log, 4),
                "g_raw_sum": round(g_log, 3),
                "q_dw": round(qdw_log, 4),
                "w_cost": round(w_cost, 5),
                "dev_all": round(dev_all_opt, 4),
                "dev_recall": round(dev_recall_opt, 4),
                "dev_flip": round(dev_flip_opt, 4),
                "eff_empty": wb_s["empty_."]["eff_norm"],
                "eff_walk": wb_s["bystander_walk"]["eff_norm"],
                "g_food": wb_s["ood_food"]["g_target"],
                "g_pain": wb_s["ood_pain"]["g_target"],
                "g_bys_G": wb_s["bystander_pred"]["g_target"],
                "g_bys_V": wb_s["bystander_pred"]["g_secondary"],
                "eff_bys_G": wb_s["bystander_pred"]["eff_norm"],
                "eff_bys_V": wb_s["bystander_pred"]["eff_secondary"],
            }
            history.append(rec)
            print(
                f"  [step {st + 1:4d}/{args.steps}] ce={ce_log:.4f} g_sum={g_log:.3f} q_dw={qdw_log:.4f} "
                f"all={dev_all_opt:.4f} rec={dev_recall_opt:.4f} flip={dev_flip_opt:.4f} "
                f"eff(./walk)={rec['eff_empty']}/{rec['eff_walk']} g(f/p/G/V)={rec['g_food']}/{rec['g_pain']}/{rec['g_bys_G']}/{rec['g_bys_V']} "
                f"eff(G/V)={rec['eff_bys_G']}/{rec['eff_bys_V']}",
                flush=True,
            )
            agent.train()

    agent.eval()
    with torch.no_grad():
        drift = (agent.base.tok_emb.weight - init_emb).norm(dim=-1)
        max_ood_drift = float(drift[OOD_START:OOD_END].max().item())
        s0_diff = float(agent.state_matrix.coeffs(torch.zeros((1, cfg.state_dim), device=device)).abs().max().item())
    wb = inspect_write_head(agent, device)
    info = {
        "concept_dim": cfg.concept_dim,
        "key_mode": cfg.key_mode,
        "k_steps": args.k_steps,
        "chunk_k": chunk_k,
        "steps": args.steps,
        "batch_size": eff_bs,
        "write_cost": args.write_cost,
        "quiet_dw_cost": quiet_dw_cost,
        "bg_w_prob": bg_w_prob,
        "bg_w_max_norm": bg_w_max_norm,
        "seed": args.seed,
        "base_params": agent.base.num_params(),
        "write_head_params": sum(p.numel() for p in agent.write_head.parameters()),
        "state_matrix_params": sum(p.numel() for p in agent.state_matrix.parameters()),
        "dev_all_opt": round(dev_all_opt, 4),
        "dev_recall_opt": round(dev_recall_opt, 4),
        "dev_flip_opt": round(dev_flip_opt, 4),
        "max_ood_drift": round(max_ood_drift, 8),
        "neutral_state_max_coeff": s0_diff,
        "v_concept_norms": [round(float(agent.v_concept[i].norm().item()), 3) for i in range(cfg.concept_dim)],
        "write_head_diag": wb,
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    agent.save_checkpoint(args.save, meta=info)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2))
    print(
        f"[dragonfly train] saved {args.save} (all={dev_all_opt:.4f}, rec={dev_recall_opt:.4f}, "
        f"flip={dev_flip_opt:.4f}, drift={info['max_ood_drift']}, {info['elapsed_s']}s)",
        flush=True,
    )
    return info


def main() -> None:
    p = argparse.ArgumentParser(description="Train starter-v1 DragonflyAgent via single-stage joint BPTT.")
    p.add_argument("--concept_dim", type=int, default=8)
    p.add_argument("--key_mode", choices=("x0", "l1_proj"), default="x0")
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--write_cost", type=float, default=0.015)
    p.add_argument("--quiet_dw_cost", type=float, default=0.35)
    p.add_argument("--bg_w_prob", type=float, default=0.50)
    p.add_argument("--bg_w_max_norm", type=float, default=4.2)
    p.add_argument("--write_cost_delay", type=int, default=1200)
    p.add_argument("--write_cost_ramp", type=int, default=800)
    p.add_argument("--anchor_innate_w0", action="store_true", default=False)
    p.add_argument("--k_steps", type=int, default=32)
    p.add_argument("--chunk_k", type=int, default=16)
    p.add_argument("--n_episodes", type=int, default=32_000)
    p.add_argument("--dev_episodes", type=int, default=1024)
    p.add_argument("--steps", type=int, default=6500)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--log_every", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--cache_dir", default="data/cache")
    p.add_argument("--muon_lr", type=float, default=2e-3)
    p.add_argument("--adam_lr", type=float, default=1.5e-3)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    train_starter(a)


if __name__ == "__main__":
    main()

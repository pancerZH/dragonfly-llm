"""Clean-slate Three-Component Foundation (`dragonfly/core.py`).

Environment-agnostic core containing only the three verified components (all frozen during life):
  1. Transformer Base (`GPT`, default 4L `d=384` ~6.5M, split at layer `split_layer = 1`).
  2. Free-`k` Self-Writing Concept Matrix `W_fast ∈ R^(d × k)` (`W_0 = 0`, `k = 4` or `8`):
       - Read uniformly across all `T` tokens:
           `x <- x + (u @ W_t) @ V_concept`
       - Write uniformly across all `T` tokens at `split_layer` strictly BEFORE `M_phys`:
           `v = v_raw / sqrt(1 + ||v_raw||^2)`            (||v||_2 < 1 for any k)
           `g_raw = sigmoid(gate_proj(RMSNorm(h_split)))` (no dead zone)
           `g = g_raw / max(1, sum_j g_raw)`              (sum_j g_j <= 1 contractive)
           `W_{t+1} = W_t + sum_j g_j * u_j (v_j - u_j^T W_t)^T`
  3. Continuous-State Residual Matrix `M_phys` at `split_layer` strictly AFTER `WriteHead`:
       - Input: continuous internal physiological vector `s ∈ R^(state_dim)` (never in token stream)
       - Exact neutral-state identity: `c(s) = phi(s - s_0) ∈ R^M` with `c(s_0) == 0.0`
       - Unconstrained low-rank modulation:
           `h <- h + sum_m c_m(s) * ((h @ R_m) @ L_m^T)`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.model import GPT, GPTConfig
from dragonfly.muon import Muon


@dataclass
class DragonflyConfig:
    vocab_size: int = 128
    n_layer: int = 4
    n_head: int = 6
    n_kv_head: int = 3
    d_model: int = 384
    d_ff: int = 1024
    max_seq_len: int = 256
    split_layer: int = 1
    concept_dim: int = 8           # k=4 (leaner) or k=8 (higher capacity / headroom)
    key_mode: str = "x0"           # "x0" (L0 embedding key) | "l1_proj" (contextual key hook)
    state_dim: int = 1             # internal physiological vector dimension
    state_channels: int = 2        # number of low-rank modulation channels M
    state_rank: int = 8            # rank r per channel
    state_hidden: int = 16
    fb_dim: int = 2                # continuous immediate feedback vector dimension
    action_dim: int = 4            # used when tied_action_ids is None
    tied_action_ids: tuple[int, ...] | None = None  # optional slice of tok_emb for zero-OOD-drift discrete vocabs


def metabolic_write_weight(step: int, target_cost: float = 0.01, delay: int = 500, ramp: int = 500) -> float:
    """Linearly ramp the training-only metabolic write cost after the writer has opened."""
    if target_cost <= 0.0 or step < delay:
        return 0.0
    frac = min(1.0, float(step - delay + 1) / float(max(1, ramp)))
    return float(target_cost) * frac


class ConceptWriteHead(nn.Module):
    """Per-token spherically bounded contractive Delta-rule write head into `W_fast`."""

    def __init__(self, d_model: int, concept_dim: int, key_mode: str = "x0"):
        super().__init__()
        if key_mode not in ("x0", "l1_proj"):
            raise ValueError(f"Unsupported key_mode: {key_mode}")
        self.d_model = int(d_model)
        self.concept_dim = int(concept_dim)
        self.key_mode = key_mode
        self.v_proj = nn.Linear(d_model, concept_dim)
        self.gate_proj = nn.Linear(d_model, 1)
        self.key_proj = nn.Linear(d_model, d_model, bias=False) if key_mode == "l1_proj" else None
        nn.init.normal_(self.v_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.constant_(self.gate_proj.bias, -1.5)
        if self.key_proj is not None:
            nn.init.eye_(self.key_proj.weight)

    def extract_key(self, x0: torch.Tensor, h_split: torch.Tensor | None = None) -> torch.Tensor:
        """Key extraction hook: normalized L0 embedding by default; contextual projection when enabled."""
        if self.key_mode == "x0":
            return F.normalize(x0.float(), dim=-1, eps=1e-6)
        if h_split is None:
            raise ValueError("h_split is required when key_mode == 'l1_proj'")
        return F.normalize(self.key_proj(h_split.float()), dim=-1, eps=1e-6)

    def write(
        self,
        h_split: torch.Tensor,
        x0: torch.Tensor,
        W: torch.Tensor,
        return_diag: bool = False,
    ):
        """Parallel Delta-rule write: `W_next = W + u^T @ (g * (v - u @ W))` with `||v|| < 1`, `sum(g) <= 1`."""
        hf = F.rms_norm(h_split.float(), (self.d_model,))
        u = self.extract_key(x0, h_split)
        v_raw = self.v_proj(hf)
        v = v_raw * torch.rsqrt(1.0 + (v_raw * v_raw).sum(dim=-1, keepdim=True))
        g_raw = torch.sigmoid(self.gate_proj(hf))
        g = g_raw / g_raw.sum(dim=1, keepdim=True).clamp_min(1.0)
        pred = torch.bmm(u, W.float())
        err = v - pred
        dW = torch.bmm(u.transpose(1, 2), g * err)
        W_next = W.float() + dW
        if return_diag:
            return W_next, {"v": v, "g": g.squeeze(-1), "g_raw_sum": g_raw.sum(dim=1).mean(), "dW": dW}
        return W_next


class StateMatrix(nn.Module):
    """Continuous-state unconstrained low-rank residual modulation matrix `M_phys`.

    Exact identity (`upd == 0.0`) when `state == s_0`.
    """

    def __init__(
        self,
        d_model: int,
        state_dim: int = 1,
        channels: int = 2,
        rank: int = 8,
        hidden: int = 16,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.channels = int(channels)
        self.rank = int(rank)
        self.phi = nn.Sequential(
            nn.Linear(state_dim, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, channels, bias=False),
        )
        self.register_buffer("s0", torch.zeros(1, state_dim))
        self.R = nn.Parameter(torch.randn(channels, d_model, rank) * 0.05)
        self.L = nn.Parameter(torch.randn(channels, d_model, rank) * 0.05)

    def coeffs(self, state: torch.Tensor) -> torch.Tensor:
        sf = state.float()
        if sf.ndim == 1:
            sf = sf.unsqueeze(-1)
        return self.phi(sf - self.s0.to(dtype=sf.dtype, device=sf.device))

    def forward(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        c = self.coeffs(state)
        proj = torch.einsum("btd,mdr->bmtr", hf, self.R.float())
        proj = proj * c[:, :, None, None]
        upd = torch.einsum("bmtr,mdr->btd", proj, self.L.float())
        return (hf + upd).to(h.dtype)


class DragonflyAgent(nn.Module):
    """Three-component single-frame architecture: Base + Concept Matrix + State Matrix."""

    def __init__(self, cfg: DragonflyConfig):
        super().__init__()
        self.cfg = cfg
        gpt_cfg = GPTConfig(
            vocab_size=cfg.vocab_size,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_kv_head=cfg.n_kv_head,
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            max_seq_len=cfg.max_seq_len,
        )
        self.base = GPT(gpt_cfg)
        self.fb_proj = nn.Linear(cfg.fb_dim, cfg.d_model) if cfg.fb_dim > 0 else None
        if self.fb_proj is not None:
            nn.init.normal_(self.fb_proj.weight, std=0.05)
            nn.init.zeros_(self.fb_proj.bias)

        self.v_concept = nn.Parameter(torch.randn(cfg.concept_dim, cfg.d_model) * 0.2)
        self.write_head = ConceptWriteHead(cfg.d_model, cfg.concept_dim, key_mode=cfg.key_mode)
        self.state_matrix = StateMatrix(
            d_model=cfg.d_model,
            state_dim=cfg.state_dim,
            channels=cfg.state_channels,
            rank=cfg.state_rank,
            hidden=cfg.state_hidden,
        )
        if cfg.tied_action_ids is None:
            self.action_head = nn.Linear(cfg.d_model, cfg.action_dim, bias=False)
            nn.init.normal_(self.action_head.weight, std=0.02)
        else:
            self.action_head = None

    def init_W(self, batch_size: int, device: str | torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.cfg.d_model, self.cfg.concept_dim), dtype=torch.float32, device=device)

    def embed_tokens(
        self,
        codes: torch.Tensor,
        *,
        r_phys: torch.Tensor | None = None,
        fb_pos: int = -2,
        novel_vecs: torch.Tensor | None = None,
        novel_base: int | None = None,
    ) -> torch.Tensor:
        """Embed discrete token ids, optionally substituting OOD novel placeholders and a continuous feedback slot."""
        if novel_vecs is None or novel_base is None:
            x0 = self.base.tok_emb(codes)
        else:
            is_nov = codes >= novel_base
            safe_ids = torch.where(is_nov, torch.zeros_like(codes), codes)
            x0 = self.base.tok_emb(safe_ids)
            if bool(is_nov.any()):
                slot = (codes - novel_base).clamp(min=0)
                b_idx = torch.arange(codes.size(0), device=codes.device)[:, None].expand_as(slot)
                x0 = torch.where(is_nov.unsqueeze(-1), novel_vecs[b_idx, slot].to(x0.dtype), x0)

        if r_phys is not None:
            if self.fb_proj is None:
                raise ValueError("r_phys provided but cfg.fb_dim == 0")
            x0 = x0.clone()
            x0[:, fb_pos, :] = self.fb_proj(r_phys.float()).to(x0.dtype)
        return x0

    def forward_embeds(
        self,
        x0: torch.Tensor,
        state: torch.Tensor,
        W_fast: torch.Tensor | None = None,
        *,
        mask: str | torch.Tensor = "bidir",
        write: bool = True,
        return_diag: bool = False,
    ):
        """Run one single-frame pass directly on `(B, T, d_model)` embeddings."""
        x = x0
        if W_fast is not None and self.cfg.key_mode == "x0":
            u0 = self.write_head.extract_key(x0)
            x = x + (torch.bmm(u0, W_fast.float()) @ self.v_concept.float()).to(x.dtype)

        T = x.size(1)
        cos, sin = self.base.cos[:T], self.base.sin[:T]
        W_next = W_fast
        diag = None

        for li, blk in enumerate(self.base.blocks):
            x = blk(x, cos, sin, mask)
            if li == self.cfg.split_layer:
                if W_fast is not None and self.cfg.key_mode == "l1_proj":
                    u_ctx = self.write_head.extract_key(x0, x)
                    x = x + (torch.bmm(u_ctx, W_fast.float()) @ self.v_concept.float()).to(x.dtype)
                if write and W_fast is not None:
                    if return_diag:
                        W_next, diag = self.write_head.write(x, x0, W_fast, return_diag=True)
                    else:
                        W_next = self.write_head.write(x, x0, W_fast, return_diag=False)
                x = self.state_matrix(x, state)

        h_out = self.base.norm(x)[:, -1]
        if self.cfg.tied_action_ids is not None:
            logits = F.linear(h_out, self.base.tok_emb.weight[list(self.cfg.tied_action_ids)]).float()
        else:
            logits = self.action_head(h_out).float()

        if return_diag:
            return logits, W_next, diag
        return logits, W_next

    def make_optimizers(
        self,
        muon_lr: float = 2e-3,
        adam_lr: float = 1.5e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
    ) -> tuple[Muon, torch.optim.AdamW]:
        """Standard joint-development optimizer split: Muon for 2-D Transformer matrices, AdamW for the rest."""
        muon_params, adam_params = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("base.blocks.") and p.ndim == 2:
                muon_params.append(p)
            else:
                adam_params.append(p)
        return (
            Muon(muon_params, lr=muon_lr, momentum=momentum, weight_decay=weight_decay),
            torch.optim.AdamW(adam_params, lr=adam_lr, weight_decay=weight_decay),
        )

    def save_checkpoint(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.cfg)
        if cfg_dict["tied_action_ids"] is not None:
            cfg_dict["tied_action_ids"] = list(cfg_dict["tied_action_ids"])
        blob = {
            "dragonfly_cfg": cfg_dict,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": meta or {},
        }
        torch.save(blob, Path(path))

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cuda") -> tuple["DragonflyAgent", dict]:
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg_dict = dict(blob["dragonfly_cfg"])
        if cfg_dict.get("tied_action_ids") is not None:
            cfg_dict["tied_action_ids"] = tuple(cfg_dict["tied_action_ids"])
        agent = cls(DragonflyConfig(**cfg_dict)).to(device)
        agent.load_state_dict(blob["state_dict"])
        agent.eval()
        return agent, blob.get("meta", {})

"""Dragonfly's two lifetime matrices on a frozen pretrained causal LM.

The pretrained LM (`transformers` causal LM, e.g. Qwen3) stays frozen; only these train:
  - `W_fast ∈ R^(d × k)`, read at the embedding layer with the token's own embedding as key:
        `x <- x + (u @ W_t) @ V_concept`,  `u = normalize(x0)`
  - a causal write head at `split_layer`. A causal LM's token cannot see the words after it,
    so the written value comes from the sentence's last token; key and gate stay per token:
        `v = v_raw(h_last) / sqrt(1 + ||v_raw||^2)`
        `g_raw_j = sigmoid(gate_tok(h_j) + gate_sent(h_last))`,  `g = g_raw / max(1, sum_j g_raw)`
        `W_{t+1} = W_t + sum_j g_j u_j (v - u_j^T W_t)^T`
    That gate adds a term per token and a term per sentence, so which of two names gets more is settled before
    the deed is read ("Sam is the smith, Leo the baker. The baker hit you."). With `gate_rank > 0` the finished
    sentence points at the token to write to, and the tokens compete for the one unit of writing:
        `g = g_raw e^p / max(1, sum_j g_raw_j e^p_j)`,  `p_j = q(h_last) . k(h_j) / rank`,  `k = 0` at the start.
    (Inside the sigmoid `p` would not learn: with two names both gates sit near 1, where it has no gradient.)
  - `M_phys` right after the write, on the RMS-normalised hidden state (LLM hidden states carry
    huge outlier activations):  `h <- h + sum_m c_m(s) ((rms(h) @ R_m) @ L_m^T)`, `c(s_0) = 0`.
  - optionally (`style_layer >= 0`) a second read of the same `W` for the way the NPC talks, added after
    that layer (after the write and `M_phys` when it is the split layer):  `h <- h + (u @ W_t) @ V_style`.
    `V_style` starts at 0, so a checkpoint without it reads as before.
  - optionally (`ctx_rank > 0`) a contextual correction of the static key, from the split layer's hidden state:
        `u' = normalize(u + (rms(h) @ A) @ B / sqrt(d))`,  `B = 0` at the start.
    The write uses `u'`; what `u'` finds beyond `u` is read right there, in units of the hidden state's rms:
        `h <- h + rms_of(h) * ((u' - u) @ W_t) @ V_ctx`
    so "he" or a full name can reach the person's key, and a static-key checkpoint starts out unchanged.
With `W = 0` and `s = s_0` the output is bit-identical to the plain LM.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NPCConfig:
    model_name: str = "Qwen/Qwen3-0.6B-Base"
    split_layer: int = 10
    concept_dim: int = 8
    state_dim: int = 1
    state_channels: int = 2
    state_rank: int = 8
    state_hidden: int = 16
    style_layer: int = -1
    key_layer: int = -1  # >= 0: contextual key, from that layer's hidden state (= split_layer); -1: static key
    key_dim: int = 512
    gate_rank: int = 0  # > 0: the write gate gets a pointer term of this rank
    ctx_rank: int = 0  # > 0: static key plus a contextual correction of this rank (not with key_layer)


class CausalWriteHead(nn.Module):
    def __init__(self, d_model: int, concept_dim: int, gate_rank: int = 0):
        super().__init__()
        self.gate_rank = gate_rank
        self.d_model = d_model
        self.v_proj = nn.Linear(d_model, concept_dim)
        self.value_dropout = 0.0  # training-time regulariser only: identity in eval mode
        self.gate_tok = nn.Linear(d_model, 1)
        self.gate_sent = nn.Linear(d_model, 1, bias=False)
        for lin in (self.v_proj, self.gate_tok, self.gate_sent):
            nn.init.normal_(lin.weight, std=0.02)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.constant_(self.gate_tok.bias, -1.5)
        if gate_rank > 0:
            self.point_q = nn.Linear(d_model, gate_rank)
            self.point_k = nn.Linear(d_model, gate_rank, bias=False)
            nn.init.normal_(self.point_q.weight, std=d_model**-0.5)
            nn.init.zeros_(self.point_q.bias)
            nn.init.zeros_(self.point_k.weight)

    def write(self, h, u, mask, last_idx, W):
        """u: the per-token keys (B, T, d_key), unit norm."""
        hf = F.rms_norm(h.float(), (self.d_model,))
        h_last = hf[torch.arange(hf.size(0), device=hf.device), last_idx]
        v_raw = self.v_proj(F.dropout(h_last, self.value_dropout, self.training))
        v = (v_raw * torch.rsqrt(1.0 + (v_raw * v_raw).sum(-1, keepdim=True)))[:, None, :]
        g_raw = torch.sigmoid(self.gate_tok(hf) + self.gate_sent(h_last)[:, None, :]) * mask[..., None]
        g = g_raw
        if self.gate_rank > 0:
            p = torch.einsum("btr,br->bt", self.point_k(hf), self.point_q(h_last))[..., None] / self.gate_rank
            g = g * p.clamp(-10, 10).exp()
        g = g / g.sum(dim=1, keepdim=True).clamp_min(1.0)
        err = v - torch.bmm(u, W)
        dW = torch.bmm(u.transpose(1, 2), g * err)
        return W + dW, g_raw.squeeze(-1)


class NormedStateMatrix(nn.Module):
    def __init__(self, d_model: int, state_dim: int, channels: int, rank: int, hidden: int):
        super().__init__()
        self.d_model = d_model
        self.phi = nn.Sequential(
            nn.Linear(state_dim, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, channels, bias=False)
        )
        self.register_buffer("s0", torch.zeros(1, state_dim))
        self.R = nn.Parameter(torch.randn(channels, d_model, rank) * d_model**-0.5)
        self.L = nn.Parameter(torch.randn(channels, d_model, rank) * 0.01)

    def coeffs(self, state):
        s = state.float()
        if s.ndim == 1:
            s = s[:, None]
        return self.phi(s - self.s0)

    def forward(self, h, state):
        c = self.coeffs(state)
        hn = F.rms_norm(h.float(), (self.d_model,))
        proj = torch.einsum("btd,mdr->bmtr", hn, self.R) * c[:, :, None, None]
        return (h.float() + torch.einsum("bmtr,mdr->btd", proj, self.L)).to(h.dtype)


def _torch_causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    """Depthwise causal conv (B, C, T) -> (B, C, T): the plain-torch path the hub kernels fall back to."""
    T, k = hidden_states.size(-1), weight.size(-1)
    out = F.conv1d(hidden_states.to(weight.dtype), weight[:, None], bias, padding=k - 1, groups=weight.size(0))[..., :T]
    if activation is not None:
        from transformers.activations import ACT2FN

        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def use_torch_conv_if_wide(lm):
    """The causal-conv1d CUDA kernel takes widths 2-4 only (LFM3 uses 7): fall back to plain torch there."""
    modeling = sys.modules[type(lm).__module__]
    if hasattr(modeling, "causal_conv1d_fn") and any(
            isinstance(m, nn.Conv1d) and m.kernel_size[0] > 4 for m in lm.modules()):
        modeling.causal_conv1d_fn = _torch_causal_conv1d_fn


class NPCAgent(nn.Module):
    """Frozen causal LM + `W_fast` + causal write head + `M_phys`."""

    def __init__(self, cfg: NPCConfig, lm: nn.Module | None = None, dtype=torch.bfloat16):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.cfg = cfg
        self.lm = lm if lm is not None else AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype)
        self.lm.requires_grad_(False)
        self.lm.eval()
        for tower in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):  # multimodal wrappers: text only
            if tower in self.lm.model._modules:
                self.lm.model._modules[tower] = None
        # Per-layer embeddings (Gemma 4): a big token lookup table, kept off the module tree so it stays on the CPU
        self._ple = []
        if getattr(self.body, "hidden_size_per_layer_input", 0):
            self._ple.append(self.body.embed_tokens_per_layer)
            del self.body.embed_tokens_per_layer
        use_torch_conv_if_wide(self.lm)
        # Gemma scales its embeddings by sqrt(d) (to rms ~1, vs ~0.02 elsewhere): scale the read alike
        self.read_scale = float(getattr(self.body.embed_tokens, "scalar_embed_scale", 1.0))
        d = getattr(self.lm.config, "text_config", self.lm.config).hidden_size
        self.d_model = d
        self.v_concept = nn.Parameter(torch.randn(cfg.concept_dim, d) * 0.02)
        self.write_head = CausalWriteHead(d, cfg.concept_dim, cfg.gate_rank)
        self.state_matrix = NormedStateMatrix(
            d, cfg.state_dim, cfg.state_channels, cfg.state_rank, cfg.state_hidden
        )
        if cfg.key_layer >= 0:
            assert cfg.key_layer == cfg.split_layer, "the contextual key is taken where the write happens"
            self.key_proj = nn.Linear(d, cfg.key_dim, bias=False)
            nn.init.normal_(self.key_proj.weight, std=d**-0.5)
        if cfg.ctx_rank > 0:
            assert not self.contextual, "ctx_rank corrects the static key"
            self.ctx_a = nn.Parameter(torch.randn(d, cfg.ctx_rank) * d**-0.5)
            self.ctx_b = nn.Parameter(torch.zeros(cfg.ctx_rank, d))
            self.v_ctx = nn.Parameter(torch.randn(cfg.concept_dim, d) * 0.1)
        self._ctx: dict | None = None
        self.body.layers[cfg.split_layer].register_forward_hook(self._split_hook)
        if cfg.style_layer >= 0:
            self.v_style = nn.Parameter(torch.zeros(cfg.concept_dim, d))
            self.body.layers[cfg.style_layer].register_forward_hook(self._style_hook)

    @property
    def body(self) -> nn.Module:
        """The text decoder stack (inside a multimodal wrapper if there is one)."""
        return getattr(self.lm.model, "language_model", self.lm.model)

    def embed(self, ids):
        """Input embeddings, and the extra inputs the decoder needs besides them (Gemma 4 per-layer embeddings)."""
        x0 = self.lm.get_input_embeddings()(ids)
        if not self._ple:
            return x0, {}
        table, body = self._ple[0], self.body
        ple = table(ids.to(table.weight.device)).to(ids.device)
        return x0, {"per_layer_inputs": ple.reshape(*ids.shape, body.config.num_hidden_layers,
                                                    body.hidden_size_per_layer_input)}

    def base_hidden(self, ids, mask):
        """Final hidden states of the plain frozen LM."""
        x0, extra = self.embed(ids)
        return self.body(inputs_embeds=x0, attention_mask=mask, use_cache=False, **extra).last_hidden_state

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("lm.")]

    def train(self, mode: bool = True):
        super().train(mode)
        self.lm.eval()
        return self

    @property
    def contextual(self) -> bool:
        return self.cfg.key_layer >= 0

    def init_W(self, batch_size: int, device) -> torch.Tensor:
        d_key = self.cfg.key_dim if self.contextual else self.d_model
        return torch.zeros(batch_size, d_key, self.cfg.concept_dim, device=device)

    def read_input(self, x0, W, read_keep=None):
        """The static key's read at the input embedding: (x, u, uW). With a contextual key the input is left
        alone (the read happens at the split layer) and u, uW are None."""
        if self.contextual:
            return x0, None, None
        u = F.normalize(x0.float(), dim=-1, eps=1e-6)
        uW = torch.bmm(u, W)
        read = uW @ self.v_concept * self.read_scale
        if read_keep is not None:
            read = read * read_keep[..., None]
        return x0 + read.to(x0.dtype), u, uW

    def _split_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        u = ctx.get("u")
        if self.contextual:  # key, write and read here, from the hidden state in context
            u = F.normalize(self.key_proj(F.rms_norm(h.float(), (self.d_model,))), dim=-1, eps=1e-6)
            ctx["uW"] = torch.bmm(u, ctx["W"])
        elif self.cfg.ctx_rank > 0:
            # / sqrt(d): else Adam's per-entry steps make the correction outgrow the unit static key in a few steps
            corr = F.rms_norm(h.float(), (self.d_model,)) @ self.ctx_a @ self.ctx_b * self.d_model**-0.5
            u = F.normalize(u + corr, dim=-1, eps=1e-6)
            found = torch.bmm(u, ctx["W"]) - ctx["uW"]
            ctx["uW"] = ctx["uW"] + found
        if ctx["write"]:
            ctx["W_next"], ctx["g_raw"] = self.write_head.write(h, u, ctx["mask"], ctx["last_idx"], ctx["W"])
        if self.contextual:
            read = ctx["uW"] @ self.v_concept
            if ctx.get("read_keep") is not None:
                read = read * ctx["read_keep"][..., None]
            h = h + read.to(h.dtype)
        elif self.cfg.ctx_rank > 0:
            read = found @ self.v_ctx * h.detach().float().square().mean(-1, keepdim=True).sqrt()
            if ctx.get("read_keep") is not None:
                read = read * ctx["read_keep"][..., None]
            h = h + read.to(h.dtype)
        h = self.state_matrix(h, ctx["state"])
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def _style_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None or ctx.get("uW") is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h + (ctx["uW"] @ self.v_style * self.read_scale).to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def step(self, ids, mask, last_idx, cand_ids, state, W, write: bool = True, return_hidden: bool = False,
             read_keep=None, prefix=None):
        """One single-frame pass. Returns candidate logits `(B, n_cand)`, `W_next`, per-token `g_raw`
        (and the final hidden states of every position when `return_hidden`). `read_keep` (B, T) scales
        the memory read per token (diagnostics: read only at the name, or everywhere but there). `prefix`
        (P, d): learned input embeddings put before the text (the trained-prompt ICL baseline)."""
        x0, extra = self.embed(ids)
        if prefix is not None:
            assert not self._ple, "per-layer embeddings have no rows for a soft prompt"
            B, P = ids.size(0), prefix.size(0)
            x0 = torch.cat([prefix.to(x0.dtype).expand(B, -1, -1), x0], 1)
            mask, last_idx = torch.cat([mask.new_ones(B, P), mask], 1), last_idx + P
        x, u, uW = self.read_input(x0, W, read_keep)
        self._ctx = {"u": u, "mask": mask.float(), "last_idx": last_idx, "W": W, "state": state, "read_keep": read_keep,
                     "write": write, "W_next": W, "g_raw": None, "uW": uW}
        try:
            out = self.body(inputs_embeds=x, attention_mask=mask, use_cache=False, **extra)
        finally:
            ctx, self._ctx = self._ctx, None
        h = out.last_hidden_state[torch.arange(ids.size(0), device=ids.device), last_idx]
        head = self.lm.get_output_embeddings().weight[cand_ids]  # (B, n_cand, d)
        logits = torch.einsum("bd,bcd->bc", h.float(), head.float())
        if return_hidden:
            return logits, ctx["W_next"], ctx["g_raw"], out.last_hidden_state
        return logits, ctx["W_next"], ctx["g_raw"]

    def heads_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("lm.")}

    def save(self, path, meta=None):
        torch.save({"cfg": asdict(self.cfg), "heads": self.heads_state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(NPCConfig(**blob["cfg"])).to(device)
        agent.load_state_dict(blob["heads"], strict=False)
        return agent.eval(), blob.get("meta", {})

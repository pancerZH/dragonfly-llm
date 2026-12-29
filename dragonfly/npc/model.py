"""Dragonfly's two lifetime matrices on a frozen pretrained causal LM.

The pretrained LM (a `transformers` causal LM, e.g. LFM3) stays frozen. An NPC is a memory `W` (code_dim x k) and its
drives `s`; everything trained is shared by all NPCs.
  - Keys: every word has a fixed random code `u`, the same with and without a leading space and however the tokenizer
    cuts it: all pieces of "Gina" carry the code of "Gina", which has nothing to do with that of "Gita". A key only has to
    tell people apart; the meaning in an embedding is what makes keys overlap, and in a village of 100 strangers then stop
    being strangers. A name of several words is one key too, if it is on the list given to `know_names`: words alone cannot
    tell Sam Baker from Otto Baker. With that list every name on it has a row of `W` to itself and no other word reads or is
    written, so nobody blurs into anybody, however many people there are and however much they did (docs/math-model.md 2.2);
    `know_names(..., only=False)` keeps the random codes and lets every word read.
  - A sentence is either lived through or decided on. Lived through, it is written without reading memory: at the split
    layer it is read for whose name, what source and what kind of deed, and `W` changes by a formula (store.py). So what is
    written depends on the text alone, however much the NPC remembers.
  - Decided on, nothing is written and every token reads its own row at the input embedding:
        `x <- x + phi(u @ W) @ V_concept`,   `phi(r) = r + B (gelu(A r + b) - gelu(b))`,  `B = 0` at the start:
    a small network, because the stance rule is not linear in the numbers kept.
  - `M_phys` right after the split layer, on the RMS-normalised hidden state (LLM hidden states carry huge outlier
    activations):  `h <- h + sum_m c_m(s) ((rms(h) @ R_m) @ L_m^T)`,  `c(s_0) = 0`.
    Or (`drive_layer >= 0`) one vector for each drive behind an earlier layer, `h <- h + s @ V_drive`: beside a memory it was
    never trained with it disturbs less than M_phys (docs/math-model-checks.md 11.8). Drives never touch what is written.
  - optionally (`style_layer >= 0`) a second read of the same `W` for the way the NPC talks, added after that layer:
    `h <- h + (u @ W) @ V_style`,  `V_style = 0` at the start.
With `W = 0` and `s = s_0` the output is bit-identical to the plain LM.

Earlier versions learned how memory changes (gates, an erase gate, other keys); they are at the git tag npc-learned-store.
"""

from __future__ import annotations

import copy
import sys
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.npc.store import ExactWriteHead


@dataclass
class NPCConfig:
    model_name: str = "LiquidAI/LFM3-1.7B-Base"
    split_layer: int = 10
    concept_dim: int = 8
    state_dim: int = 3
    state_channels: int = 4  # at least one per drive, else they mix
    state_rank: int = 8
    state_hidden: int = 16
    style_layer: int = -1
    bos: bool = True  # sentences begin with the base's start token (train.make_tokenizer); it reads them better so
    code_dim: int = 8192  # length of the word codes: the longer, the less people blur into each other
    gate_rank: int = 64  # rank of the pointer from the finished sentence to the name it is about
    read_hidden: int = 64  # width of phi
    keep: float = 0.5  # store.py: what is left of an older deed after a new one
    heard: float = 5 / 7  # store.py: size of hearsay next to something seen
    caution: float = 2.0  # store.py: how clearly a sentence must be more than small talk to be written (logits)
    update: str = "fixed"  # store.py: "fixed" = the formula, "table" = how long things are kept is trained, "marks" = no slots
    look: int = 0  # store.py, table: width of the net that weighs a sentence by what is known of the person (0: off)
    look_noise: float = 0.0  # training: noise on what that net sees
    free_keep: tuple = ()  # store.py: what each free number keeps (default: `keep`)
    free_bits: bool = False  # store.py: a sentence sets each free number to 1 or lets it fade (fit_free.py), nothing in between
    sure: float = 0.5  # store.py, marks: how probable a mark must be to be kept for long; from 1/2 on it counts
    chat: bool = False  # decisions are asked in the base's chat format (chat.py), not as bare text
    drive_layer: int = -1  # >= 0: each drive is one vector added behind this layer, instead of M_phys
    copies: int = 1  # store.py, table: how many paces of forgetting there are; concept_dim is 6 for each and the free rest. 0 with marks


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


WORD_MOD, WORD_BASE = 2**31 - 1, 1_000_003


def word_pieces(tok, size):
    """What each token adds to the word it is in: (hash of its letters, base^length) to chain the hashes of pieces, and
    whether it can go on a word and can be gone on from. Only scripts with capitals: the others do not space their words."""
    def cased(c):
        return c.lower() != c.upper()

    chain, joins = torch.tensor([[i, 1] for i in range(size)]), torch.zeros(size, 2, dtype=torch.bool)
    for i, t in enumerate(tok.convert_ids_to_tokens(range(min(size, len(tok))))):
        w = tok.decode([i]).strip()
        if not w:
            continue
        h = 0
        for c in t if "\ufffd" in w else w:  # part of a character: its bytes, as the tokenizer writes them
            h = (h * WORD_BASE + ord(c)) % WORD_MOD
        chain[i] = torch.tensor([h, pow(WORD_BASE, len(w), WORD_MOD)])
        spaced = t[:1] in "\u0120\u2581 "  # the markers GPT-2-style and SentencePiece tokenizers use for a space
        joins[i] = torch.tensor([cased(w[0]) and not spaced, cased(w[-1])])
    return chain, joins


def _torch_causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    """Depthwise causal conv (B, C, T) -> (B, C, T): the plain-torch path the hub kernels fall back to."""
    T, k = hidden_states.size(-1), weight.size(-1)
    out = F.conv1d(hidden_states.to(weight.dtype), weight[:, None], bias, padding=k - 1, groups=weight.size(0))[..., :T]
    if activation is not None:
        from transformers.activations import ACT2FN

        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def _torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    """The same for new positions after `conv_state` (B, C, k - 1), the inputs just before them; updates it in place."""
    x = torch.cat([conv_state, hidden_states], -1)
    conv_state.copy_(x[..., -conv_state.size(-1):])
    return _torch_causal_conv1d_fn(x, weight, bias, activation)[..., -hidden_states.size(-1):]


def use_torch_conv_if_wide(lm):
    """The causal-conv1d CUDA kernel takes widths 2-4 only (LFM3 uses 7): fall back to plain torch there."""
    modeling = sys.modules[type(lm).__module__]
    if hasattr(modeling, "causal_conv1d_fn") and any(
            isinstance(m, nn.Conv1d) and m.kernel_size[0] > 4 for m in lm.modules()):
        modeling.causal_conv1d_fn = _torch_causal_conv1d_fn
        modeling.causal_conv1d_update = _torch_causal_conv1d_update


class NPCAgent(nn.Module):
    """Frozen causal LM + the store's write head + the read of `W` + `M_phys`."""

    def __init__(self, cfg: NPCConfig, lm: nn.Module | None = None, dtype=torch.bfloat16, tok=None):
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
        self.write_head = ExactWriteHead(d, cfg.concept_dim, cfg.gate_rank, cfg.keep, cfg.heard, skip=int(cfg.bos),
                                         caution=cfg.caution, update=cfg.update, copies=cfg.copies, look=cfg.look,
                                         look_noise=cfg.look_noise, free_keep=tuple(cfg.free_keep), free_bits=cfg.free_bits, sure=cfg.sure)
        self.read_a = nn.Linear(cfg.concept_dim, cfg.read_hidden)
        self.read_b = nn.Parameter(torch.zeros(cfg.read_hidden, cfg.concept_dim))
        if cfg.drive_layer >= 0:
            self.v_drive = nn.Parameter(torch.zeros(cfg.state_dim, d))
        else:
            self.state_matrix = NormedStateMatrix(d, cfg.state_dim, cfg.state_channels, cfg.state_rank, cfg.state_hidden)
        if tok is None and lm is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(cfg.model_name)
        V = self.lm.get_input_embeddings().weight.size(0)
        chain, joins = word_pieces(tok, V) if tok else (torch.tensor([[i, 1] for i in range(V)]), torch.zeros(V, 2, dtype=torch.bool))
        self.register_buffer("key_chain", chain, persistent=False)
        self.register_buffer("key_joins", joins, persistent=False)
        signs = torch.randint(0, 2, (3, 257, cfg.code_dim), generator=torch.Generator().manual_seed(0)) * 2.0 - 1.0
        self.register_buffer("key_signs", signs, persistent=False)
        self.register_buffer("name_joins", torch.zeros(0, dtype=torch.long), persistent=False)  # pieces of a listed name: Jean|-Luc
        self.register_buffer("name_pairs", torch.zeros(0, dtype=torch.long), persistent=False)  # words of a listed name: Sam|Miller
        self.register_buffer("name_words", torch.zeros(0, dtype=torch.long), persistent=False)  # i-th: whose row of W is i
        self._tok = tok
        self._front: list = []
        self._ctx: dict | None = None
        self.body.layers[cfg.split_layer].register_forward_hook(self._split_hook)
        if cfg.drive_layer >= 0:
            self.body.layers[cfg.drive_layer].register_forward_hook(self._drive_hook)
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

    def init_W(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(batch_size, self.cfg.code_dim, self.cfg.concept_dim, device=device)

    def know_names(self, names, only=True):
        """The list of characters: each name is one key, however many words it has. Words of it that stand alone keep their own.
        `only`: these names alone have a place in memory, a row of `W` each. More names can be added at any time."""
        names = list(names)
        self.name_joins = torch.cat([self.name_joins, self.cuts({w for name in names for w in name.split()})]).unique()
        pairs = {tuple(two) for name in names for two in zip(name.split(), name.split()[1:])}
        if pairs:
            code = self.name_hashes(sorted({w for two in pairs for w in two}))
            new = torch.tensor([self.pair_code(code[a], code[b]) for a, b in pairs], device=self.name_pairs.device)
            self.name_pairs = torch.cat([self.name_pairs, new]).unique()
        if only:
            known = set(self.name_words.tolist())
            new = [h for h in dict.fromkeys(self.name_hashes(names).values()) if h not in known]
            self.name_words = torch.cat([self.name_words, torch.tensor(new, dtype=torch.long, device=self.name_words.device)])
            assert len(self.name_words) <= self.cfg.code_dim, "more names than rows of W (code_dim)"

    def cuts(self, words):
        """Where the tokenizer cuts these words and `key_joins` does not mend it (Jean|-Luc, O|'Brien, 李|雷): the pairs to join."""
        out = set()
        for text in {t for w in words for t in (w, " " + w)}:
            ids = torch.tensor(self._tok(text, add_special_tokens=False)["input_ids"], device=self.key_chain.device)
            h, p = self.key_chain[ids].unbind(-1)
            ids, h, p = ids[p > 1], h[p > 1], p[p > 1]  # a space alone is no piece
            goes_on = self.key_joins[ids[1:], 0] & self.key_joins[ids[:-1], 1]
            h = self.chain(h[None], p[None], goes_on[None])[0]
            out |= {self.pair_code(a, b) for a, b, on in zip(h.tolist(), h[1:].tolist(), goes_on.tolist()) if not on}
        return torch.tensor(sorted(out), dtype=torch.long, device=self.name_joins.device)

    def name_hashes(self, names):
        """{name: the hash of the word it is}, all names of as many tokens at once."""
        ids = {n: tuple(self._tok(" " + n, add_special_tokens=False)["input_ids"]) for n in names}
        out = {}
        for size in {len(x) for x in ids.values()}:
            some = [n for n in names if len(ids[n]) == size]
            out |= zip(some, self.words(torch.tensor([ids[n] for n in some], device=self.name_pairs.device))[:, -1].tolist())
        return {n: out[n] for n in names}

    @staticmethod
    def pair_code(a, b):
        return a * WORD_MOD + b  # exact: both are below 2^31

    def words(self, ids):
        """(..., T) token ids -> the hash of the word each token is in, the same for all its pieces and all words of a known
        name."""
        letters, p = self.key_chain[ids].unbind(-1)
        goes_on = self.key_joins[ids[..., 1:], 0] & self.key_joins[ids[..., :-1], 1]
        h = self.chain(letters, p, goes_on)
        if len(self.name_joins):
            cut = torch.isin(self.pair_code(h[..., :-1], h[..., 1:]), self.name_joins) & ~goes_on
            if cut.any():
                goes_on = goes_on | cut
                h = self.chain(letters, p, goes_on)
        if len(self.name_pairs):
            known = torch.isin(self.pair_code(h[..., :-1], h[..., 1:]), self.name_pairs) & ~goes_on
            if known.any():  # a word counts once in the name, at its first piece
                later = torch.zeros_like(h, dtype=torch.bool)
                later[..., 1:] = goes_on
                h = self.chain(h.masked_fill(later, 0), torch.where(later, 1, WORD_BASE), goes_on | known)
        return h

    @staticmethod
    def chain(h, p, goes_on):
        """Where t goes on from t - 1, both get the hash of the whole."""
        h = list(h.unbind(-1))
        for t in range(1, len(h)):
            h[t] = torch.where(goes_on[..., t - 1], (h[t - 1] * p[..., t] + h[t]) % WORD_MOD, h[t])
        for t in range(len(h) - 1, 0, -1):
            h[t - 1] = torch.where(goes_on[..., t - 1], h[t], h[t - 1])
        return torch.stack(h, -1)

    def key(self, ids):
        """(..., T) token ids of whole sentences or names -> (..., T, code_dim). With a list of characters: the row that is this
        name's, zeros for any other word. Else the product of three random sign rows picked by the word's hash, unrelated for
        any two words, from small tables."""
        w = self.words(ids)
        if len(self.name_words):
            known, row = self.name_words.sort()
            at = torch.searchsorted(known, w).clamp_max(len(known) - 1)
            return F.one_hot(row[at], self.cfg.code_dim).float() * (known[at] == w)[..., None]
        n = self.key_signs.size(1)
        a, b, c = self.key_signs
        return a[w % n] * b[w // n % n] * c[w // n**2 % n] * self.cfg.code_dim**-0.5

    def impression(self, uW):
        """phi: what the numbers kept amount to, as the decisions read them."""
        return uW + (F.gelu(self.read_a(uW)) - F.gelu(self.read_a.bias)) @ self.read_b

    def read_input(self, ids, x0, W, read_keep=None, u=None):
        """The memory read at the input embedding: (x, u, uW). `u`: the keys, where `ids` is only a part of the text."""
        u = self.key(ids) if u is None else u
        uW = torch.bmm(u, W)
        read = self.impression(uW) @ self.v_concept * self.read_scale
        if read_keep is not None:
            read = read * read_keep[..., None]
        return x0 + read.to(x0.dtype), u, uW

    def _split_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        if "keep_state" in ctx:
            ctx["keep_state"] = h
            return output
        if ctx["write"]:
            ctx["W_next"], ctx["g"], ctx["types"] = self.write_head.write(h, ctx["u"], ctx["mask"], ctx["last_idx"],
                                                                          ctx["W"], ctx["record"])
        if self.cfg.drive_layer < 0:
            h = self.state_matrix(h, ctx["state"])
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def _drive_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None or "keep_state" in ctx:
            return output
        h = output[0] if isinstance(output, tuple) else output
        add = (ctx["state"].float() @ self.v_drive)[:, None]
        if ctx.get("live") is not None:  # what is lived through is written the same whatever the NPC feels
            add = add * (1.0 - ctx["live"])[:, None, None]
        h = (h.float() + add).to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    def _style_hook(self, module, args, output):
        ctx = self._ctx
        if ctx is None or ctx.get("uW") is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h + (self.impression(ctx["uW"]) @ self.v_style * self.read_scale).to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    @torch.no_grad()
    def sentence_states(self, ids, mask):
        """The split layer's states of sentences read without memory or drives: all that a blind write needs. Runs only
        the layers up to there."""
        if not self._front:
            front = copy.copy(self.body)
            front._modules = dict(front._modules)
            front._modules["layers"] = nn.ModuleList(self.body.layers[: self.cfg.split_layer + 1])
            self._front.append(front)  # a view of the base's first layers, kept off the module tree
        x0, extra = self.embed(ids)
        self._ctx = {"keep_state": None}
        try:
            self._front[0](inputs_embeds=x0, attention_mask=mask, use_cache=False, **extra)
        finally:
            ctx, self._ctx = self._ctx, None
        return ctx["keep_state"]

    def step(self, ids, mask, last_idx, cand_ids, state, W, write=True, return_hidden: bool = False, read_keep=None,
             record=None, speak=False):
        """One pass over a batch of sentences. Returns the candidate logits `(B, n_cand)`, the new `W`, what each token got
        of the write (B, T) or None, and with `return_hidden` the final hidden states of every position.
        `write`: True = all are lived through, False = all are decisions, or a (B,) bool mask of the lived ones.
        `record` (B, 2): the true source and kind of each sentence (training), else they are read from the text.
        `read_keep` (B, T) scales the memory read per token (diagnostics). `speak`: words are asked for, not a decision: the
        style read (cfg.style_layer) colours them, and leaves every decision as it is."""
        live = None
        if write is not False:
            live = torch.ones(len(ids), device=ids.device) if write is True else write.float()
            keep = (1.0 - live)[:, None].expand(ids.shape)
            read_keep = keep if read_keep is None else read_keep * keep
        x0, extra = self.embed(ids)
        x, u, uW = self.read_input(ids, x0, W, read_keep)
        self._ctx = {"u": u, "mask": mask.float(), "last_idx": last_idx, "W": W, "state": state, "write": live is not None,
                     "live": live, "record": record, "W_next": W, "g": None, "types": None, "uW": uW if speak else None}
        try:
            out = self.body(inputs_embeds=x, attention_mask=mask, use_cache=False, **extra)
        finally:
            ctx, self._ctx = self._ctx, None
        if live is not None:
            ctx["W_next"], ctx["g"] = torch.where(live[:, None, None] > 0, ctx["W_next"], W), ctx["g"] * live[:, None]
        self.last_types = ctx["types"]  # logits of whose name, source and kind (diagnostics)
        h = out.last_hidden_state[torch.arange(ids.size(0), device=ids.device), last_idx]
        head = self.lm.get_output_embeddings().weight[cand_ids]  # (B, n_cand, d)
        res = torch.einsum("bd,bcd->bc", h.float(), head.float()), ctx["W_next"], ctx["g"]
        return (*res, out.last_hidden_state) if return_hidden else res

    def heads_state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("lm.")}

    def save(self, path, meta=None):
        torch.save({"cfg": asdict(self.cfg), "heads": self.heads_state_dict(), "meta": meta or {}}, path)

    @classmethod
    def load(cls, path, device="cuda", **shared):
        """The model saved at `path`, and what was saved with it. `shared`: the `lm` and `tok` of another one, to use the same base."""
        blob = torch.load(path, map_location="cpu", weights_only=True)  # these files get shared: load data, never code
        if "write_head.source.weight" not in blob["heads"] and blob["cfg"].get("update") != "marks":
            raise ValueError(f"{path} learned how its memory changes: load it with the code at the git tag npc-learned-store")
        known = {f.name for f in fields(NPCConfig)}  # the first exact-store models saved settings that are gone since
        agent = cls(NPCConfig(**{k: v for k, v in blob["cfg"].items() if k in known}), **shared).to(device)
        agent.load_state_dict(blob["heads"], strict=False)
        return agent.eval(), blob.get("meta", {})

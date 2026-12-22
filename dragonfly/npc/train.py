"""Train `W_fast` heads and `M_phys` on a frozen causal LM with K-step BPTT over NPC lives."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dragonfly.core import metabolic_write_weight
from dragonfly.npc import village as world
from dragonfly.npc.distill import distill_loss, seq_distill_loss
from dragonfly.npc.model import NPCAgent, NPCConfig
from dragonfly.npc.store import NOTHING, record_type

QUIET = ("neutral", "distract")
LIVED = ("event", *QUIET)  # the other steps are decisions


def by_length(items, length, parts):
    """The items in `parts` groups of like length: less padding."""
    items = sorted(items, key=length)
    n = -(-len(items) // parts)
    return [items[i:i + n] for i in range(0, len(items), n)]


class Encoder:
    def __init__(self, tok, device, cands):
        self.tok, self.device = tok, device
        self.cands = {k: [tok(w, add_special_tokens=False)["input_ids"][0] for w in ws] for k, ws in cands.items()}
        self.n_cand = max(len(v) for v in self.cands.values())

    def batch(self, steps):
        enc = self.tok([s.text for s in steps], return_tensors="pt", padding=True)
        mask = enc["attention_mask"].to(self.device)
        cand = [self.cands[s.cand] for s in steps]
        state = [s.state if isinstance(s.state, tuple) else (s.state,) for s in steps]
        return {
            "ids": enc["input_ids"].to(self.device),
            "mask": mask,
            "last_idx": mask.sum(1) - 1,
            "cand_ids": torch.tensor([c + c[:1] * (self.n_cand - len(c)) for c in cand], device=self.device),
            "cand_mask": torch.tensor([[i < len(c) for i in range(self.n_cand)] for c in cand], device=self.device),
            "state": torch.tensor(state, device=self.device),
            "label": torch.tensor([s.label for s in steps], device=self.device),
            "quiet": torch.tensor([s.kind in QUIET for s in steps], device=self.device),
            "live": torch.tensor([s.kind in LIVED for s in steps], device=self.device),
            "record": torch.tensor([record_type(getattr(s, "record", "")) for s in steps], device=self.device),
            "tags": [getattr(s, "tag", "") or s.kind for s in steps],
        }

    def doer_mask(self, steps, T):
        """(B, T): the tokens of the name an event is recorded for; a row of zeros where nobody's record changes."""
        out = torch.zeros(len(steps), T, device=self.device)
        for i, s in enumerate(steps):
            if s.kind == "event" and s.name:
                spans = [m.span() for m in re.finditer(rf"\b{re.escape(s.name)}\b", s.text)]
                for j, (a, b) in enumerate(self.tok(s.text, return_offsets_mapping=True)["offset_mapping"]):
                    if any(a < hi and b > lo for lo, hi in spans):
                        out[i, j] = 1.0
        return out


def route_loss(g, doer):
    """-log of what the name of the one an event is recorded for gets of the unit of writing: write it down, and at the
    right name. The decisions alone teach both slowly (two people in a sentence; a reputation told in five words, which
    looks like an idle mention). How much it counts against what is already known is left to the value and erase gate."""
    rows = doer.sum(1) > 0
    if not rows.any():
        return g.sum() * 0.0
    g, doer = g[rows].float(), doer[rows]
    return -((g * doer).sum(1) + 1e-3).clamp_max(1.0).log().mean()


def make_tokenizer(cfg):
    """The base's tokenizer for an NPCConfig (or a bare model name); with cfg.bos every sentence begins with the start token."""
    from transformers import AutoTokenizer

    name, bos = (cfg, False) if isinstance(cfg, str) else (cfg.model_name, cfg.bos)
    tok = AutoTokenizer.from_pretrained(name, **({"add_bos_token": True} if bos else {}))
    assert not bos or tok(" a")["input_ids"][0] == tok.bos_token_id, f"{name}: the tokenizer does not add its start token"
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def type_loss(types, b, doer):
    """exact_store: read each lived sentence right. Three losses: whose name (the attention's share on it), where the
    news comes from, and what it was ("nothing" included)."""
    who, source, kind = types
    some, live = b["record"][:, 1] < NOTHING, b["live"]
    zero = who.sum() * 0.0
    name = -(who.log_softmax(1) + (doer + 1e-9).log())[some].logsumexp(1).mean() if some.any() else zero
    src = F.cross_entropy(source[some], b["record"][some, 0]) if some.any() else zero
    return torch.stack([name, src, F.cross_entropy(kind[live], b["record"][live, 1]) if live.any() else zero])


def writes(agent, b):
    """`write` for a batch that mixes lived sentences and decisions."""
    return b["live"] if agent.cfg.write_blind else True


def lm_kl(agent, b, h_mod, W=None, n_pos=4):
    """Training-only language preservation: KL(reference || NPC) of the next-token distribution at a
    few random positions before the last one (the decision stays free). The reference is the plain LM,
    or with `W` the same NPC with that memory and the resting state s0: then only the drives are held
    to the LM's language and memory may still colour the text about the people it knows."""
    B = h_mod.size(0)
    w = b["mask"].float().clone()
    w[torch.arange(B), b["last_idx"]] = 0
    pos = torch.multinomial(w + 1e-9, n_pos, replacement=True)
    rows = torch.arange(B, device=pos.device)[:, None]
    with torch.no_grad():
        if W is None:
            h_ref = agent.base_hidden(b["ids"], b["mask"])
        else:
            h_ref = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], torch.zeros_like(b["state"]),
                               W.detach(), write=writes(agent, b) if agent.cfg.write_blind else False,
                               return_hidden=True)[3]
        ref = F.log_softmax(agent.lm.lm_head(h_ref[rows, pos]).float(), -1)
    mod = F.log_softmax(agent.lm.lm_head(h_mod[rows, pos]).float(), -1)
    keep = (w.sum(1) > 0).float()[:, None]
    kl = (ref.exp() * (ref - mod)).sum(-1) * keep
    return kl.sum() / (keep.sum() * n_pos).clamp_min(1)


def run_lives(agent, enc, lives, W=None, write=True, grad=False, kl=False, kl_ref="plain", route=False):
    """Roll a batch of equal-length lives. Returns per-step (logits, batch, g_raw sum, dW norm, kl); with `route`
    each batch also holds its route_loss."""
    B, K = len(lives), len(lives[0].steps)
    W = agent.init_W(B, enc.device) if W is None else W
    out = []
    with torch.set_grad_enabled(grad):
        for t in range(K):
            b = enc.batch([life.steps[t] for life in lives])
            logits, W_next, g_raw, h = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W,
                                                  write and writes(agent, b), return_hidden=True,
                                                  record=b["record"] if route and agent.cfg.exact_store else None)
            if route:
                doer = enc.doer_mask([life.steps[t] for life in lives], b["ids"].size(1))
                if agent.cfg.exact_store:
                    b["read"] = type_loss(agent.last_types, b, doer)
                b["route"] = b["read"].sum() if agent.cfg.exact_store else route_loss(agent.last_g, doer)
            logits = logits.masked_fill(~b["cand_mask"], -1e9)
            dW = (W_next - W).flatten(1).norm(dim=1)
            out.append((logits, b, g_raw.sum(1) if g_raw is not None else None, dW, lm_kl(agent, b, h, W if kl_ref == "memory" else None) if kl else None))
            W = W_next
    return out, W


def run_lives_exact(agent, enc, lives, W, kl_share=0.0, parts=2):
    """run_lives for training the exact store, the same numbers for about a quarter of the work. A lived sentence is
    written without reading memory, so all of them are read at once, by the first layers only and without gradients
    through the base; the formula then gives every NPC's memory at every step, and all decisions are made at once.
    Decisions without a right answer are left out, and `kl_share` of the others are held to the base's language.
    Returns out as run_lives does (one entry per group of decisions), the memories, and the mean type_loss."""
    T, head = len(lives[0].steps), agent.write_head
    at = [(i, t, life.steps[t]) for i, life in enumerate(lives) for t in range(T)]
    lived = [x for x in at if x[2].kind in LIVED]
    asked = [x for x in at if x[2].kind not in LIVED and x[2].label >= 0]
    length = lambda x: len(x[2].text)  # noqa: E731
    changes, read, n = [[] for _ in range(T)], 0.0, 0
    for group in by_length(lived, length, parts):
        b = enc.batch([s for *_, s in group])
        who, source, kind, free = head.read(agent.sentence_states(b["ids"], b["mask"]), b["mask"].float(), b["last_idx"])
        read = read + type_loss((who, source, kind), b, enc.doer_mask([s for *_, s in group], b["ids"].size(1))) * len(group)
        n += len(group)
        add, forget = head.change(*b["record"].unbind(-1), free)
        g = head.shares(who, b["mask"].float(), b["record"][:, 1])
        u = agent.static_key(b["ids"], None)
        for t in range(T):
            js = [j for j, (_, tt, s) in enumerate(group) if tt == t and s.record]
            if js:
                rows, j = (torch.tensor(x, device=enc.device) for x in ([group[j][0] for j in js], js))
                changes[t].append((rows, u[j], g[j], add[j], forget[j]))
    seen = []  # the memories before each step
    for t in range(T):
        seen.append(W)
        for rows, *change in changes[t]:
            W = W.index_add(0, rows, head.delta(*change, W[rows]))
    out = []
    for group in by_length(asked, length, parts):
        b = enc.batch([s for *_, s in group])
        Wd = torch.stack([seen[t][i] for i, t, _ in group])
        logits, _, _, h = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], Wd, write=False,
                                     return_hidden=True)
        kl = None
        if kl_share > 0:
            pick = torch.randperm(len(group), device=enc.device)[: max(1, round(kl_share * len(group)))]
            kl = lm_kl(agent, {k: v[pick] for k, v in b.items() if torch.is_tensor(v)}, h[pick], Wd[pick])
        none = torch.zeros(len(group), device=enc.device)
        out.append((logits.masked_fill(~b["cand_mask"], -1e9), b, none, none, kl))
    return out, W, read / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--split_layer", type=int, default=10)
    ap.add_argument("--concept_dim", type=int, default=8)
    ap.add_argument("--state_channels", type=int, default=4)
    ap.add_argument("--k_steps", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches of batch_size per optimizer step")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--write_cost", type=float, default=0.01)
    ap.add_argument("--write_cost_delay", type=int, default=300)
    ap.add_argument("--write_cost_ramp", type=int, default=300)
    ap.add_argument("--quiet_dw_cost", type=float, default=0.3)
    ap.add_argument("--value_dropout", type=float, default=0.0, help="dropout on the sentence state before v_proj (training only)")
    ap.add_argument("--lm_kl", type=float, default=0.0, help="weight of the language-preservation KL")
    ap.add_argument("--kl_share", type=float, default=0.33, help="--exact_store: share of the decisions that get the KL")
    ap.add_argument("--lm_kl_delay", type=int, default=0, help="step the KL starts ramping in (over write_cost_ramp)")
    ap.add_argument("--lm_kl_ref", default="plain", choices=("plain", "memory"),
                    help="KL against the plain LM, or against the NPC with the same memory at s0 (drives only)")
    ap.add_argument("--min_cast", type=int, default=2, help="fewest villagers in a life")
    ap.add_argument("--drive_dropout", type=float, default=0.0,
                    help="chance that a step's drives rest at 0 (all, and each one alone)")
    ap.add_argument("--hungry_trade", type=float, default=0.4,
                    help="share of trades with a known person under strong hunger (memory must veto it)")
    ap.add_argument("--no_compile", action="store_true", help="eager base model (compiling is 1.5-2.8x faster on Qwen3; on Qwen3.5 it mainly saves memory for bigger batches)")
    ap.add_argument("--gate_lr_mult", type=float, default=1.0,
                    help="lr multiplier for the write gate (with --exact_store the whole write head): at full lr Adam can drive it shut in ~50 steps, for good")
    ap.add_argument("--distill", type=float, default=0.0,
                    help="weight of open-text distillation from a summary-reading teacher (distill.py)")
    ap.add_argument("--distill_delay", type=int, default=0,
                    help="step the distillation starts ramping in; the heads are also saved just before it (-pre)")
    ap.add_argument("--distill_len", type=int, default=24, help="teacher continuation tokens per probe")
    ap.add_argument("--seq_distill", help="a teacher_llm.py pool: lives are drawn from it and --distill weighs "
                                          "the cross-entropy of its teacher's words (sequence-level)")
    ap.add_argument("--init", help="start from these trained heads (fine-tuning)")
    ap.add_argument("--label_rule", default="0,1,0", help="village LABEL_DECAY,VIOLENT_WEIGHT,MIXED_MARGIN "
                                                          "(0,1,0: only the latest act counts)")
    ap.add_argument("--long_rows", type=int, default=0,
                    help="rows of each batch that are long lives (village.LongLife) carried across steps: W goes "
                         "on from the last window, gradients do not (truncated BPTT)")
    ap.add_argument("--long_len", default="100,3000", help="a long life's length range in steps")
    ap.add_argument("--long_pool", help="a teacher_llm.py --long pool: its rows are the long rows (in order, W reset "
                                        "where a new life starts) and its probes add to the sequence-level distillation")
    ap.add_argument("--style_layer", type=int, default=-1, help="add a style read of W after this layer (model.py)")
    ap.add_argument("--key_layer", type=int, default=-1,
                    help="contextual key from this layer's hidden state (must equal --split_layer); -1 = static key")
    ap.add_argument("--key_dim", type=int, default=512)
    ap.add_argument("--route", type=float, default=0.0, help="weight of route_loss: teach directly to write events down, at the right name")
    ap.add_argument("--bos", action="store_true", help="begin every sentence with the base's start token, as in its pretraining")
    ap.add_argument("--exact_store", action="store_true", help="fixed numbers per person, changed by a formula (store.py); "
                                                              "--route then weighs reading each sentence's type and person")
    ap.add_argument("--read_hidden", type=int, default=0, help="width of a small network between impression and V_concept")
    ap.add_argument("--code_dim", type=int, default=0, help="length of the --key_code codes (0 = the model's width)")
    ap.add_argument("--write_blind", action="store_true", help="events are written without reading memory, decisions "
                                                              "read without writing")
    ap.add_argument("--key_code", action="store_true", help="static key = a random code per word (names do not overlap)")
    ap.add_argument("--key_whiten", action="store_true", help="static key from whitened embeddings (names overlap less)")
    ap.add_argument("--erase_gate", type=int, default=0,
                    help="the sentence sets how much of the old impression a write wipes (hearsay should add, not wipe): "
                         "1 = one number, concept_dim = one per memory dimension")
    ap.add_argument("--turns", type=float, default=0.0,
                    help="share of events in which a known person turns, and of decisions about one who did (village.TURNS)")
    ap.add_argument("--value_pool", action="store_true",
                    help="the written value also reads an attention pool over the sentence, not only its last token")
    ap.add_argument("--gate_rank", type=int, default=0,
                    help="the finished sentence points at the token to write to: a bilinear gate term of this rank")
    ap.add_argument("--ref_forms", default="0,0,0,0,0",
                    help="shares of village NAME_FORMS,SHARED_FIRST,PRONOUN_DEEDS,KIN_DEEDS,TRADE_DEEDS: people with a "
                         "full or long name, casts with a shared first name, deeds told with a pronoun, a relative's "
                         "deeds, deeds told by trade with two people introduced (missing ones are 0)")
    ap.add_argument("--bank", default="", help="FILE,HEARSAY[,WITNESS]: more training deeds, hearsay and witnessed "
                                             "deeds (bank.py), and the shares of the events that are such")
    ap.add_argument("--reworded", default="", help="FILE,SHARE: tell that share of the plain deeds in the words of a "
                                                 "paraphrase.py --make --split train file")
    ap.add_argument("--train_only", default="", help="comma-separated parameter-name prefixes to train; the rest stay frozen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save", required=True)
    ap.add_argument("--save_every", type=int, default=500, help="also save the heads every so many steps")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = "cuda"
    world.MIN_CAST, world.DRIVE_DROPOUT, world.HUNGRY_TRADE = args.min_cast, args.drive_dropout, args.hungry_trade
    world.LABEL_DECAY, world.VIOLENT_WEIGHT, world.MIXED_MARGIN = map(float, args.label_rule.split(","))
    shares = [float(x) for x in args.ref_forms.split(",")]
    (world.NAME_FORMS, world.SHARED_FIRST, world.PRONOUN_DEEDS, world.KIN_DEEDS,
     world.TRADE_DEEDS) = shares + [0.0] * (5 - len(shares))
    world.TURNS = args.turns
    if args.bank:
        path, *shares = args.bank.split(",")
        world.load_bank(path)
        world.HEARSAY, world.WITNESS = ([float(x) for x in shares] + [0.0])[:2]
    if args.reworded:
        path, share = args.reworded.rsplit(",", 1)
        world.load_reworded(path, float(share))
    cfg = NPCConfig(model_name=args.model, split_layer=args.split_layer, concept_dim=args.concept_dim,
                    state_dim=world.STATE_DIM, state_channels=args.state_channels, style_layer=args.style_layer,
                    key_layer=args.key_layer, key_dim=args.key_dim, gate_rank=args.gate_rank, value_pool=args.value_pool,
                    erase_gate=args.erase_gate, key_whiten=args.key_whiten,
                    key_code=args.key_code, write_blind=args.write_blind,
                    exact_store=args.exact_store, read_hidden=args.read_hidden, code_dim=args.code_dim, bos=args.bos)
    agent = NPCAgent(cfg).to(dev)
    agent.write_head.value_dropout = args.value_dropout
    if args.init:
        agent.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["heads"], strict=False)
    if not args.no_compile:
        import torch._inductor.config as inductor_config

        inductor_config.emulate_precision_casts = True  # else bf16 gradients of the read are ~3x noisier
        modeling = sys.modules[type(agent.lm).__module__]
        for fn in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):  # Triton/CUDA kernels: tracing into them hangs
            if hasattr(modeling, fn):
                setattr(modeling, fn, torch.compiler.disable(getattr(modeling, fn)))
        agent.body.compile(dynamic=True)
    enc = Encoder(make_tokenizer(cfg), dev, world.CANDS)
    if args.train_only:
        for n, p in agent.named_parameters():
            p.requires_grad_(not n.startswith("lm.") and n.startswith(tuple(args.train_only.split(","))))
    named = [(n, p) for n, p in agent.named_parameters() if p.requires_grad]
    gate = [p for n, p in named if n.startswith("write_head." if args.exact_store else
                                                ("write_head.gate_tok.", "write_head.gate_sent."))]
    rest = [p for n, p in named if all(p is not q for q in gate)]
    groups = [{"params": rest}] + ([{"params": gate, "lr": args.lr * args.gate_lr_mult}] if gate else [])
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 100) * max(0.1, 1 - i / args.steps)
    )
    pool = torch.load(args.seq_distill, weights_only=False) if args.seq_distill else None
    lo, hi = map(int, args.long_len.split(","))
    lp = torch.load(args.long_pool, weights_only=False) if args.long_pool else None
    longs = [] if lp else [world.LongLife(rng, rng.randint(lo, hi)) for _ in range(args.long_rows)]
    for L in longs:  # stagger the ages so a batch holds young and old lives
        L.left = rng.randint(args.k_steps, L.left)
    n_long = len(lp["windows"]) if lp else len(longs)
    assert not lp or len(lp["windows"][0]) >= args.steps * args.accum, "the long pool has too few windows"
    W_long = agent.init_W(n_long, dev) if n_long else None
    win = 0
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for it in range(args.steps):
        opt.zero_grad(set_to_none=True)
        w_kl = metabolic_write_weight(it, args.lm_kl, args.lm_kl_delay, args.write_cost_ramp) if args.lm_kl_delay else args.lm_kl
        w_d = metabolic_write_weight(it, args.distill, args.distill_delay, args.write_cost_ramp) if args.distill_delay else args.distill
        if args.distill_delay and it == args.distill_delay:
            agent.save(args.save.replace(".pt", "-pre.pt"), {"args": vars(args), "log": log})
        for _ in range(args.accum):
            n_short = args.batch_size - n_long
            if pool:
                pick = rng.sample(range(len(pool["lives"])), n_short)
                lives, items = [pool["lives"][i] for i in pick], [pool["items"][i] for i in pick]
            else:
                lives = [world.sample_life(rng, args.k_steps, "train") for _ in range(n_short)]
                items = [None] * n_short
            if lp:
                for r in range(n_long):
                    if lp["resets"][r][win]:
                        W_long[r] = 0
                lives += [row[win] for row in lp["windows"]]
                items += [row[win] for row in lp["items"]]
                win += 1
            elif longs:
                lives += [L.window(rng, args.k_steps) for L in longs]
            W0 = torch.cat([agent.init_W(n_short, dev), W_long]) if n_long else None
            if args.exact_store:
                out, W_end, read = run_lives_exact(agent, enc, lives, agent.init_W(len(lives), dev) if W0 is None else W0,
                                                   kl_share=args.kl_share if w_kl > 0 else 0.0)
            else:
                out, W_end = run_lives(agent, enc, lives, W=W0, grad=True, kl=w_kl > 0, kl_ref=args.lm_kl_ref,
                                       route=args.route > 0)
            if n_long:
                W_long = W_end[-n_long:].detach().clone()
                for j, L in enumerate(longs):
                    if L.left <= 0:
                        longs[j] = world.LongLife(rng, rng.randint(lo, hi))
                        W_long[j] = 0
            if w_d <= 0:
                dist = torch.zeros(())
            elif pool or lp:  # sequence-level: the rows that have a teacher continuation
                idx = [i for i, x in enumerate(items) if x and x[1]]
                dist = seq_distill_loss(agent, enc.tok, [items[i] for i in idx], W_end[idx])
            else:
                dist = distill_loss(agent, enc.tok, rng, lives, W_end, args.distill_len)
            ce_sum, n_lab, wc, qc, n_q, klv = 0.0, 0, 0.0, 0.0, 0, 0.0
            acc = {}
            for logits, b, gsum, dW, kl in out:
                if kl is not None:
                    klv = klv + kl / len(out)
                lab = b["label"] >= 0
                if lab.any():
                    ce_sum = ce_sum + F.cross_entropy(logits[lab], b["label"][lab], reduction="sum")
                    n_lab += int(lab.sum())
                    hit = (logits.argmax(1) == b["label"]).tolist()
                    for i in lab.nonzero().flatten().tolist():
                        a = acc.setdefault(b["tags"][i], [0, 0]); a[0] += hit[i]; a[1] += 1
                wc = wc + gsum.mean()
                if b["quiet"].any():
                    qc = qc + dW[b["quiet"]].sum(); n_q += int(b["quiet"].sum())
            ce = ce_sum / max(1, n_lab)
            w_wc = metabolic_write_weight(it, args.write_cost, args.write_cost_delay, args.write_cost_ramp)
            w_q = metabolic_write_weight(it, args.quiet_dw_cost, args.write_cost_delay, args.write_cost_ramp)
            rt = (read.sum() if args.exact_store else
                  sum(b["route"] for _, b, *_ in out) / len(out) if args.route > 0 else torch.zeros(()))
            loss = ce + args.route * rt + w_wc * wc / len(out) + w_q * qc / max(1, n_q) + w_kl * klv + w_d * dist
            (loss / args.accum).backward()
        for ps in ([rest, gate] if args.exact_store else [[p for _, p in named]]):  # reading sentences is its own task
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step(); sched.step()
        if it % args.log_every == 0 or it == args.steps - 1:
            row = {"it": it, "ce": round(float(ce.detach()), 4),
                   "acc": {k: round(h / n, 2) for k, (h, n) in sorted(acc.items())},
                   "g_sum": round(float(wc / len(out)), 3), "quiet_dw": round(float(qc / max(1, n_q)), 4), "kl": round(float(klv), 4), "distill": round(float(dist), 4), "route": round(float(rt), 4),
                   "sec": round(time.time() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if args.exact_store:  # per lived sentence: whose name, what source, what kind
                row["read"] = [round(float(x), 3) for x in read.detach()]
            log.append(row)
            print(json.dumps(row), flush=True)
        if args.save_every and it and it % args.save_every == 0:
            agent.save(args.save, {"args": vars(args), "log": log, "it": it})
    agent.save(args.save, {"args": vars(args), "log": log})


if __name__ == "__main__":
    main()

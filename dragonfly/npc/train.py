"""Train an NPC's heads on a frozen causal LM: reading a sentence (whose name, what source, what kind of deed), acting on
an impression, and the drives. How a sentence changes memory is a fixed formula (store.py), so lives need not be stepped
through: train_pass reads all sentences at once, rolls the memories, and makes all decisions at once.

    uv run --group llm python -m dragonfly.npc.train --seed 1 --bank data/npc/bank.json,0.25,0.2 \\
        --reworded data/npc/reworded-bank-train.json,0.5 --save ckpt/npc-....pt        (scripts/npc_train.sh)

The defaults are the milestone 1 recipe."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dragonfly.core import metabolic_write_weight
from dragonfly.npc import village as world
from dragonfly.npc.concepts import CONCEPTS
from dragonfly.npc.distill import seq_distill_loss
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
            "cand": torch.tensor([list(self.cands).index(s.cand) for s in steps], device=self.device),
            "state": torch.tensor(state, device=self.device),
            "label": torch.tensor([s.label for s in steps], device=self.device),
            "target": torch.tensor([(*s.soft, *[0.0] * (self.n_cand - len(s.soft))) if getattr(s, "soft", ()) else
                                    [float(i == s.label) for i in range(self.n_cand)] for s in steps], device=self.device),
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


def model_args(ap, **kw):
    ap.add_argument("--ckpt", **({"required": True} | kw))
    ap.add_argument("--all_words", action="store_true", help="milestone 1's keys: random codes, and every word reads memory; else "
                                                             "only the listed names have a place in it (NPCAgent.know_names)")


def load_tested(args, device="cuda"):
    """The checkpoint of model_args as the tests meet it, told who there is, and its Encoder."""
    agent, _ = NPCAgent.load(args.ckpt, device)
    agent.know_names(world.everybody(), only=not args.all_words)
    return agent, Encoder(make_tokenizer(agent.cfg), device, world.CANDS)


def type_loss(types, b, doer):
    """Read each lived sentence right. Three losses: whose name (the attention's share on it), where the
    news comes from, and what it was ("nothing" included). With marks alone (store.py) only the first."""
    who, source, kind = types
    some, live = b["record"][:, 1] < NOTHING, b["live"]
    zero = who.sum() * 0.0
    name = -(who.log_softmax(1) + (doer + 1e-9).log())[some].logsumexp(1).mean() if some.any() else zero
    if kind is None:
        return name[None]
    src = F.cross_entropy(source[some], b["record"][some, 0]) if some.any() else zero
    return torch.stack([name, src, F.cross_entropy(kind[live], b["record"][live, 1]) if live.any() else zero])


def lm_kl(agent, b, h_mod, W, n_pos=4):
    """Training-only language preservation: KL(reference || NPC) of the next-token distribution at a few random positions
    before the last one (the decision stays free). The reference is the same NPC with the same memory at rest (s_0): the
    drives are held to the LM's language, memory may colour the text about the people it knows."""
    B = h_mod.size(0)
    w = b["mask"].float().clone()
    w[torch.arange(B), b["last_idx"]] = 0
    pos = torch.multinomial(w + 1e-9, n_pos, replacement=True)
    rows = torch.arange(B, device=pos.device)[:, None]
    with torch.no_grad():
        h_ref = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], torch.zeros_like(b["state"]), W.detach(),
                           write=False, return_hidden=True)[3]
        ref = F.log_softmax(agent.lm.lm_head(h_ref[rows, pos]).float(), -1)
    mod = F.log_softmax(agent.lm.lm_head(h_mod[rows, pos]).float(), -1)
    keep = (w.sum(1) > 0).float()[:, None]
    kl = (ref.exp() * (ref - mod)).sum(-1) * keep
    return kl.sum() / (keep.sum() * n_pos).clamp_min(1)


def run_lives(agent, enc, lives, W=None, write=True, grad=False, taught=False):
    """Step through a batch of equal-length lives as an NPC would. Returns (logits, batch) per step and the final memories.
    `taught`: write what each sentence truly was, not what the NPC reads in it."""
    W = agent.init_W(len(lives), enc.device) if W is None else W
    out = []
    with torch.set_grad_enabled(grad):
        for t in range(len(lives[0].steps)):
            b = enc.batch([life.steps[t] for life in lives])
            logits, W, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W,
                                      write=b["live"] if write else False, record=b["record"] if taught else None)
            out.append((logits.masked_fill(~b["cand_mask"], -1e9), b))
    return out, W


class Shortcut(nn.Module):
    """Training only: answers about a person straight from their impression (NPCAgent.impression), one linear map per kind of
    decision, next to the LM. The memory update and the read head learn from it without the noise of a gradient that came
    through the LM, and the impression becomes one that is easy to act on."""

    def __init__(self, concept_dim, state_dim, n_kinds, n_cand):
        super().__init__()
        self.net = nn.Linear(concept_dim + state_dim, n_kinds * n_cand)

    def forward(self, agent, u, W, b):
        """The loss on the decisions about somebody. `u`: with a list of names only the name's tokens have a key."""
        about = u.amax((1, 2)) > 0
        r = torch.einsum("bd,bdk->bk", u[about].amax(1), W[about])
        logits = self.net(torch.cat([agent.impression(r), b["state"][about]], -1)).unflatten(-1, (-1, b["cand_mask"].size(1)))
        logits = logits[torch.arange(len(r)), b["cand"][about]].masked_fill(~b["cand_mask"][about], -1e9)
        return F.cross_entropy(logits, b["target"][about], reduction="sum")


def train_pass(agent, enc, lives, W, kl_share=0.0, parts=2, shortcut=None, before=None):
    """run_lives(taught=True) for training, with the same decisions, gradients and memories for about a quarter of the work.
    A lived sentence is written without reading memory, so all of them are read at once, by the first layers only and
    without gradients through the base; the formula then gives every NPC's memory at every step, and all decisions are
    made at once. Decisions without a right answer are left out, and `kl_share` of the others get lm_kl. `before`: the model this
    one was grown from (fit_free.py), whose answers are the right ones for all but the questions of concepts.py.
    Returns (logits, batch, kl or None) per group of decisions, the final memories, the mean type_loss, and the shortcut's
    mean loss."""
    T, head = max(len(life.steps) for life in lives), agent.write_head
    at = [(i, t, s) for i, life in enumerate(lives) for t, s in enumerate(life.steps)]
    lived = [x for x in at if x[2].kind in LIVED]
    asked = [x for x in at if x[2].kind not in LIVED and x[2].label >= 0]
    length = lambda x: len(x[2].text)  # noqa: E731
    changes, read, n = [[] for _ in range(T)], 0.0, 0
    for group in by_length(lived, length, parts):
        b = enc.batch([s for *_, s in group])
        who, source, kind, free = head.read(agent.sentence_states(b["ids"], b["mask"]), b["mask"].float(), b["last_idx"])
        read = read + type_loss((who, source, kind), b, enc.doer_mask([s for *_, s in group], b["ids"].size(1))) * len(group)
        n += len(group)
        s, k = head.told(b["record"], free)
        g, u, some = head.shares(who, b["mask"].float(), k), agent.key(b["ids"]), (k < NOTHING).tolist()
        for t in range(T):
            js = [j for j, (_, tt, _) in enumerate(group) if tt == t and some[j]]
            if js:
                rows, j = (torch.tensor(x, device=enc.device) for x in ([group[j][0] for j in js], js))
                changes[t].append((rows, u[j], g[j], s[j], k[j], free[j]))
    seen = []  # the memories before each step
    for t in range(T):
        seen.append(W)
        for rows, *change in changes[t]:
            W = W.index_add(0, rows, head.delta(*change, W[rows]))
    out, short = [], torch.zeros((), device=enc.device)
    for group in by_length(asked, length, parts):
        b = enc.batch([s for *_, s in group])
        Wd = torch.stack([seen[t][i] for i, t, _ in group])
        if shortcut is not None:
            short = short + shortcut(agent, agent.key(b["ids"]), Wd, b) / len(asked)
        logits, _, _, h = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], Wd, write=False,
                                     return_hidden=True)
        if before is not None:
            with torch.no_grad():
                was = before.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], Wd[..., : before.cfg.concept_dim], write=False)[0]
            new = torch.tensor([s.cand in CONCEPTS for *_, s in group], device=enc.device)[:, None]
            b["target"] = torch.where(new, b["target"], was.masked_fill(~b["cand_mask"], -1e9).softmax(1))
        kl = None
        if kl_share > 0:
            pick = torch.randperm(len(group), device=enc.device)[: max(1, round(kl_share * len(group)))]
            kl = lm_kl(agent, {k: v[pick] for k, v in b.items() if torch.is_tensor(v)}, h[pick], Wd[pick])
        out.append((logits.masked_fill(~b["cand_mask"], -1e9), b, kl))
    return out, W, read / max(1, n), short


def only_new_numbers(agent, n):
    """Train only what the read has for the last `n` numbers of the memory: how they act, and what the old numbers do through them."""
    old = torch.arange(agent.cfg.concept_dim - n, device=agent.v_concept.device)
    for p in agent.parameters():
        p.requires_grad_(p is agent.v_concept or p is agent.read_a.weight or p is agent.read_b)
    agent.v_concept.register_hook(lambda g: g.index_fill(0, old, 0.0))
    agent.read_a.weight.register_hook(lambda g: g.index_fill(1, old, 0.0))
    agent.read_b.register_hook(lambda g: g.index_fill(1, old, 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B-Base")
    ap.add_argument("--save", required=True)
    ap.add_argument("--save_every", type=int, default=500, help="also save the heads every so many steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="start from these trained heads (fine-tuning)")
    ap.add_argument("--train_only", default="", help="comma-separated parameter-name prefixes to train; the rest stay frozen")
    ap.add_argument("--grown_from", help="the model that fit_free.py gave free numbers (--init): train only the read of those, and "
                                         "keep its answers to all but the questions of --concepts")
    ap.add_argument("--no_compile", action="store_true", help="run the base model eagerly")
    g = ap.add_argument_group("model (NPCConfig)")
    g.add_argument("--split_layer", type=int, default=10)
    g.add_argument("--concept_dim", type=int, default=8)
    g.add_argument("--state_channels", type=int, default=4)
    g.add_argument("--code_dim", type=int, default=8192)
    g.add_argument("--all_words", action="store_true", help="random codes, and every word reads memory (milestone 1); else only "
                                                            "the listed names have a place in it, a row of W each")
    g.add_argument("--gate_rank", type=int, default=64)
    g.add_argument("--read_hidden", type=int, default=64)
    g.add_argument("--update", default="fixed", choices=("fixed", "table", "marks"), help="how memory changes: the formula, a "
                                                                    "trained table, or marks that fit_marks.py found (--init) (store.py)")
    g.add_argument("--copies", type=int, default=1, help="paces of forgetting in the table (concept_dim: 6 for each, and the free rest)")
    g.add_argument("--look", type=int, default=0, help="the table also weighs a sentence by what is known of the person: width "
                                                        "of that net (0: off)")
    g.add_argument("--look_noise", type=float, default=0.1, help="training: noise on the numbers it sees")
    g.add_argument("--free_keep", default="", help="what each free number keeps, e.g. 0.7,0.9,0.97,0.99 (default: as the formula)")
    g.add_argument("--free_bits", action="store_true", help="a sentence writes 0 or 1 to each free number, as fit_free.py found them (--init); "
                                                            "they are not trained here")
    g.add_argument("--sure", type=float, default=0.5, help="how probable a mark must be to be kept for long, too (--update marks)")
    g.add_argument("--keep", type=float, help="what the formula keeps (default: the labels' own LABEL_DECAY)")
    g.add_argument("--no_bos", action="store_true", help="the base has no start token")
    g.add_argument("--style_layer", type=int, default=-1, help="add a style read of W after this layer")
    g = ap.add_argument_group("optimisation")
    g.add_argument("--steps", type=int, default=4000)
    g.add_argument("--batch_size", type=int, default=14, help="lives per step, the long ones included")
    g.add_argument("--k_steps", type=int, default=16, help="steps of each life per training step")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--read_lr_mult", type=float, default=0.3, help="learning rate of reading sentences (the write head), "
                                                                   "relative to --lr: its inputs are wide, so its steps are big")
    g.add_argument("--table_lr_mult", type=float, default=10.0, help="learning rate of the table, relative to --lr")
    g.add_argument("--shortcut", type=float, default=0.0, help="weight of a linear map's answers from the impressions "
                                                              "(Shortcut), so that the update learns without the LM's noise")
    g.add_argument("--lm_kl", type=float, default=0.3, help="weight of the language-preservation KL")
    g.add_argument("--lm_kl_delay", type=int, default=800, help="step the KL starts ramping in, over 300 steps")
    g.add_argument("--kl_share", type=float, default=0.33, help="share of the decisions that get the KL")
    g.add_argument("--log_every", type=int, default=50)
    g = ap.add_argument_group("the village (village.py)")
    g.add_argument("--min_cast", type=int, default=1, help="fewest villagers in a life")
    g.add_argument("--drive_dropout", type=float, default=0.2,
                   help="chance that a step's drives rest at 0 (all, and each one alone)")
    g.add_argument("--hungry_trade", type=float, default=0.4,
                   help="share of trades with a known person under strong hunger (memory must veto it)")
    g.add_argument("--label_rule", default="0.5,2,0.5", help="LABEL_DECAY,VIOLENT_WEIGHT,MIXED_MARGIN[,GRUDGE[,BETRAYAL]]")
    g.add_argument("--long_rows", type=int, default=7, help="lives per step that are windows of long lives (LongLife); their "
                                                            "memory goes on from the last window, gradients do not")
    g.add_argument("--long_len", default="100,3000", help="a long life's length range in steps")
    g.add_argument("--turns", type=float, default=0.3,
                   help="share of events in which a known person turns, and of decisions about one who did")
    g.add_argument("--ref_forms", default="0.3,0.3,0.15,0.15,0.15",
                   help="shares of NAME_FORMS,SHARED_FIRST,PRONOUN_DEEDS,KIN_DEEDS,TRADE_DEEDS: people with a full or long "
                        "name, casts with a shared first name, deeds told with a pronoun, a relative's deeds, deeds told by "
                        "trade with two people introduced (missing ones are 0)")
    g.add_argument("--bank", default="", help="FILE,HEARSAY[,WITNESS]: more training deeds, hearsay and witnessed deeds "
                                              "(bank.py), and the shares of the events that are such")
    g.add_argument("--reworded", default="", help="FILE,SHARE: tell that share of the plain deeds in the words of a "
                                                  "paraphrase.py --make --split train file")
    g.add_argument("--few", type=int, default=0, help="that many of the short lives are about few people with many deeds "
                                                      "(village.few_people): needed for labels that ask for the order of deeds")
    g.add_argument("--opinions", default="", help="SHARE,FILE,...: that share of the short lives are histories a big model judged "
                                                  "(opinions.py), with its answers as labels")
    g.add_argument("--judge", help="opinion_ladder.py --judge's file: the village's own decisions about people get the labels a big "
                                   "model would give, too, not the rule's")
    g.add_argument("--concepts", default="", help="N,FILE[,NAME+...]: that many of the short lives for each of these concepts (default: all) "
                                                  "end with a question that only the free numbers can answer (concepts.py)")
    g.add_argument("--concept_share", type=float, default=0.5, help="how many of these people did such a thing: the rarer, the less an NPC believes "
                                                                    "it of somebody on weak grounds")
    g = ap.add_argument_group("speech (experimental: sequence-level distillation, teacher_llm.py)")
    g.add_argument("--distill", type=float, default=0.0, help="weight of the cross-entropy of the teacher's words")
    g.add_argument("--seq_distill", help="a teacher_llm.py pool: lives are drawn from it")
    g.add_argument("--long_pool", help="a teacher_llm.py --long pool: its rows are the long rows (in order, W reset where a "
                                       "new life starts) and its probes add to the distillation")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = "cuda"
    world.MIN_CAST, world.DRIVE_DROPOUT, world.HUNGRY_TRADE = args.min_cast, args.drive_dropout, args.hungry_trade
    world.set_rule(args.label_rule)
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
                    bos=not args.no_bos, code_dim=args.code_dim, gate_rank=args.gate_rank, read_hidden=args.read_hidden,
                    update=args.update, copies=args.copies if args.update != "marks" else 0, look=args.look, look_noise=args.look_noise,
                    free_keep=tuple(float(x) for x in args.free_keep.split(",") if x), free_bits=args.free_bits, sure=args.sure,
                    keep=args.keep or world.LABEL_DECAY,
                    heard=world.SECONDHAND["~"] / world.SECONDHAND["^"])
    agent = NPCAgent(cfg).to(dev)
    if args.init:
        agent.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["heads"], strict=False)
    agent.know_names(world.everybody(), only=not args.all_words)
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
    before = None
    if args.grown_from:
        before = NPCAgent.load(args.grown_from, dev, lm=agent.lm, tok=agent._tok)[0]
        before.know_names(world.everybody(), only=not args.all_words)
        only_new_numbers(agent, cfg.concept_dim - before.cfg.concept_dim)
    named = [(n, p) for n, p in agent.named_parameters() if p.requires_grad]
    # reading sentences is its own task: its own learning rate, its own gradient clipping
    acting = [p for n, p in named if not n.startswith("write_head.")]
    reading = [p for n, p in named if n.startswith("write_head.") and ".table_" not in n]
    table = [p for n, p in named if ".table_" in n]
    shortcut = Shortcut(cfg.concept_dim, cfg.state_dim, len(world.CANDS), enc.n_cand).to(dev) if args.shortcut else None
    groups = [{"params": acting}] + ([{"params": reading, "lr": args.lr * args.read_lr_mult}] if reading else [])
    groups += [{"params": table, "lr": args.lr * args.table_lr_mult}] if table else []
    groups += [{"params": shortcut.parameters(), "lr": args.lr * 2}] if shortcut else []
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 100) * max(0.1, 1 - i / args.steps)
    )
    pool = torch.load(args.seq_distill, weights_only=False) if args.seq_distill else None
    judged, n_judged, asking = [], 0, []
    if args.judge:
        from dragonfly.npc.opinion_ladder import Judge

        world.JUDGE = Judge(args.judge)
    if args.concepts:
        from dragonfly.npc.concepts import Deeds

        n, path, *names = args.concepts.split(",")
        deeds, asking = Deeds(path, "train"), (names[0].split("+") if names else list(CONCEPTS)) * int(n)
    if args.opinions:
        from dragonfly.npc.opinions import lives_of

        share, *files = args.opinions.split(",")
        judged = lives_of(files, "train")
        n_judged = round(float(share) * (args.batch_size - (args.long_rows if not args.long_pool else 0)))
    lp = torch.load(args.long_pool, weights_only=False) if args.long_pool else None
    lo, hi = map(int, args.long_len.split(","))
    longs = [] if lp else [world.LongLife(rng, rng.randint(lo, hi)) for _ in range(args.long_rows)]
    for L in longs:  # stagger the ages so a batch holds young and old lives
        L.left = rng.randint(args.k_steps, L.left)
    n_long = len(lp["windows"]) if lp else len(longs)
    assert not lp or len(lp["windows"][0]) >= args.steps, "the long pool has too few windows"
    n_short = args.batch_size - n_long
    W_long = agent.init_W(n_long, dev)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for it in range(args.steps):
        w_kl = metabolic_write_weight(it, args.lm_kl, args.lm_kl_delay, 300) if args.lm_kl_delay else args.lm_kl
        if pool:
            pick = rng.sample(range(len(pool["lives"])), n_short)
            lives, items = [pool["lives"][i] for i in pick], [pool["items"][i] for i in pick]
        else:
            pick = rng.sample(judged, n_judged) if judged else []
            odds = (args.concept_share, 1 - args.concept_share)
            lives = [life for life, _ in pick] + [rng.choices(deeds.pair(rng, c), odds)[0] for c in asking]
            lives += [world.few_people(rng) for _ in range(args.few)]
            assert len(lives) <= n_short, "--batch_size is too small for so many lives of a special kind"
            lives += [world.sample_life(rng, args.k_steps, "train") for _ in range(n_short - len(lives))]
            items = [rng.choice(said) if said else None for _, said in pick] + [None] * (n_short - len(pick))
        if lp:
            for r in range(n_long):
                if lp["resets"][r][it]:
                    W_long[r] = 0
            lives += [row[it] for row in lp["windows"]]
            items += [row[it] for row in lp["items"]]
        else:
            lives += [L.window(rng, args.k_steps) for L in longs]
        out, W_end, read, short = train_pass(agent, enc, lives, torch.cat([agent.init_W(n_short, dev), W_long]),
                                             kl_share=args.kl_share if w_kl > 0 else 0.0, shortcut=shortcut, before=before)
        W_long = W_end[n_short:].detach().clone()
        for j, L in enumerate(longs):
            if L.left <= 0:
                longs[j] = world.LongLife(rng, rng.randint(lo, hi))
                W_long[j] = 0
        dist = torch.zeros((), device=dev)
        if args.distill > 0:  # the rows that have a teacher continuation
            idx = [i for i, x in enumerate(items) if x and x[1]]
            dist = seq_distill_loss(agent, enc.tok, [items[i] for i in idx], W_end[idx])
        ce, n_lab, kl, acc = 0.0, sum(len(b["label"]) for _, b, _ in out), 0.0, {}
        for logits, b, k in out:
            ce = ce + F.cross_entropy(logits, b["target"], reduction="sum") / n_lab
            kl = kl + (k / len(out) if k is not None else 0.0)
            for tag, hit in zip(b["tags"], (logits.argmax(1) == b["label"]).tolist()):
                a = acc.setdefault(tag, [0, 0])
                a[0] += hit
                a[1] += 1
        opt.zero_grad(set_to_none=True)
        (ce + read.sum() + w_kl * kl + args.distill * dist + args.shortcut * short).backward()
        for ps in (acting, reading, table):
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        sched.step()
        if it % args.log_every == 0 or it == args.steps - 1:
            row = {"it": it, "ce": round(float(ce.detach()), 4),
                   "acc": {k: round(h / n, 2) for k, (h, n) in sorted(acc.items())},
                   "read": [round(x, 3) for x in read.tolist()],  # per lived sentence: whose name, what source, what kind
                   "kl": round(float(kl), 4), "distill": round(float(dist.detach()), 4),
                   "shortcut": round(float(short.detach()), 4),
                   "sec": round(time.time() - t0, 1), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            if table:  # per copy: what a deed / a rumour / something seen leaves of the deeds, and of the second-hand news
                row["keeps"] = [[[round(x, 2) for x in c] for c in s] for s in agent.write_head.table_keep.sigmoid().tolist()]
                row["heard"] = [round(x, 2) for x in agent.write_head.table_heard.exp().tolist()]
            log.append(row)
            print(json.dumps(row), flush=True)
        if args.save_every and it and it % args.save_every == 0:
            agent.save(args.save, {"args": vars(args), "log": log, "it": it})
    agent.save(args.save, {"args": vars(args), "log": log})


if __name__ == "__main__":
    main()

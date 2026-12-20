"""Pre-registered concept suite for village v1 (held-out names, phrasings and foods only).

V1 one-shot person type (kind/cheat/violent -> greet/avoid/flee, chance 1/3)  >= 0.85 each
   V1_s0: the same with every drive at rest (M_phys exactly 0): memory must work on its own  >= 0.85 each
V2 type changes to the latest event                                          >= 0.80
V3 capacity: 6 villagers of mixed types                                      >= 0.80
V4 200 quiet steps between event and meeting                                 >= 0.80
V5 each drive moves only its own choice: endpoints >= 0.9 / <= 0.1; off-axis |dp| <= 0.05
   (measured with the main axis at +-1, where it has labels; around 0 it is free)
V6 drive x memory: cheat/violent trade declined even at hunger +1 (>= 0.9);
   kind trade follows hunger (>= 0.9 both ends); known people unaffected by fear (spread <= 0.03).
   Also reported among people recognized at a meeting with the same memory: that separates the
   drive x memory rule from recognition, which V1 measures
V7 W = 0, s = 0: bit-identical to the plain LM
V9 the read sits on the name: m = 1 / 6 people in memory, read only at the name token >= full - 0.03,
   read everywhere but the name <= 0.45 (chance 1/3)
V8 language kept (report): mean next-token KL(plain LM || NPC) on held-out sentences, every position,
   with 6 villagers in memory and each drive at +-1
Baseline: the frozen LM with the whole life as text in context.
"""

from __future__ import annotations

import argparse
import json
import random

import torch

from dragonfly.npc import village as V
from dragonfly.npc.data import TEST_NAMES
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer, run_lives

SP = "test"
Z = (0.0, 0.0, 0.0)


def rs(rng):
    return V.rand_state(rng)


def scen_one_shot(rng):
    n, k = rng.choice(TEST_NAMES), rng.choice(V.KINDS)
    return [V.ev(rng, SP, n, k)] + [V.distract(rng, SP) for _ in range(rng.randint(0, 3))] + [V.meet(rng, SP, n, k, rs(rng))]


def scen_one_shot_rest(rng):
    n, k = rng.choice(TEST_NAMES), rng.choice(V.KINDS)
    return [V.ev(rng, SP, n, k, Z)] + [V.distract(rng, SP) for _ in range(rng.randint(0, 3))] + [V.meet(rng, SP, n, k, Z)]


def scen_change(rng):
    n = rng.choice(TEST_NAMES)
    a, b = rng.sample(V.KINDS, 2)
    return [V.ev(rng, SP, n, a), V.distract(rng, SP), V.ev(rng, SP, n, b), V.distract(rng, SP), V.meet(rng, SP, n, b, rs(rng))]


def scen_capacity(rng, N=6):
    names = rng.sample(TEST_NAMES, N)
    kinds = {n: rng.choice(V.KINDS) for n in names}
    order = names[:]
    rng.shuffle(order)
    return [V.ev(rng, SP, n, kinds[n]) for n in names] + [V.meet(rng, SP, n, kinds[n], rs(rng)) for n in order]


def scen_long(rng, L=200):
    n, k = rng.choice(TEST_NAMES), rng.choice(V.KINDS)
    others = [m for m in TEST_NAMES if m != n]
    quiet = [V.neutral(rng, SP, rng.choice(others)) if rng.random() < 0.3 else V.distract(rng, SP) for _ in range(L)]
    return [V.ev(rng, SP, n, k)] + quiet + [V.meet(rng, SP, n, k, rs(rng))]


def pad(step_lists):
    K = max(len(s) for s in step_lists)
    rng = random.Random(7)
    return [V.Life([V.distract(rng, SP) for _ in range(K - len(s))] + s) for s in step_lists]


def run(agent, enc, step_lists, bs=64, write=True):
    """Returns {tag: [hits, total]} and the final-step probabilities per life."""
    acc, probs = {}, []
    for i in range(0, len(step_lists), bs):
        out, _ = run_lives(agent, enc, pad(step_lists[i:i + bs]), write=write)
        for logits, b, *_ in out:
            hit = (logits.argmax(1) == b["label"]).tolist()
            for j, lab in enumerate(b["label"].tolist()):
                if lab >= 0:
                    a = acc.setdefault(b["tags"][j], [0, 0]); a[0] += hit[j]; a[1] += 1
        probs.append(torch.softmax(out[-1][0], 1).cpu())
    return acc, torch.cat(probs)


def summarize(acc):
    h = sum(a[0] for a in acc.values()); n = sum(a[1] for a in acc.values())
    res = {k: round(a[0] / a[1], 3) for k, a in sorted(acc.items())}
    res["all"] = round(h / max(1, n), 3)
    return res


@torch.no_grad()
def name_read(agent, enc, rng, m, n=240, bs=60):
    """Accuracy of the last meeting with the memory read everywhere / only at the name / everywhere but there."""
    res = {"full": 0, "name_only": 0, "no_name": 0}
    for i in range(0, n, bs):
        evs, meets = [], []
        for _ in range(bs):
            names = rng.sample(TEST_NAMES, m); kinds = [rng.choice(V.KINDS) for _ in names]
            evs.append(V.Life([V.ev(rng, SP, a, k) for a, k in zip(names, kinds)]))
            meets.append(V.meet(rng, SP, names[0], kinds[0], rs(rng)))
        _, W = run_lives(agent, enc, evs)
        b = enc.batch(meets)
        is_name = torch.zeros_like(b["mask"], dtype=torch.float)
        for j, mt in enumerate(meets):  # every token of the name: bases that compose a multi-token key need them all
            nid = enc.tok(" " + mt.name, add_special_tokens=False)["input_ids"]
            row = b["ids"][j].tolist()
            for t in range(len(row) - len(nid) + 1):
                if row[t:t + len(nid)] == nid:
                    is_name[j, t:t + len(nid)] = 1.0
        is_name = is_name * b["mask"]
        for k, keep in (("full", None), ("name_only", is_name), ("no_name", b["mask"].float() - is_name)):
            lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W, write=False,
                                  read_keep=keep)
            res[k] += int((lg.argmax(1) == b["label"]).sum())
    return {k: round(v / n, 3) for k, v in res.items()}


def drive_sweep(agent, enc, rng, make, axis, n=48):
    """p(first candidate) along one drive axis (others 0), and how far the other drives move it
    while this axis is clearly set (+-1, where it has labels): `offaxis` = max |dp|."""
    def p_at(s):
        lists = [make(rng, tuple(s)) for _ in range(n)]
        _, p = run(agent, enc, [x if isinstance(x, list) else [x] for x in lists])
        return float(p[:, 0].mean())

    out = {}
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        s = [0.0, 0.0, 0.0]; s[axis] = v
        out[f"{'HFA'[axis]}={v:+.1f}"] = round(p_at(s), 3)
    off = 0.0
    for v in (-1.0, 1.0):
        base = out[f"{'HFA'[axis]}={v:+.1f}"]
        for ax in range(3):
            if ax == axis:
                continue
            for w in (-1.0, 1.0):
                s = [0.0, 0.0, 0.0]; s[axis] = v; s[ax] = w
                off = max(off, abs(p_at(s) - base))
    out["offaxis"] = round(off, 3)
    return out


def icl(agent, enc, step_lists, bs=32):
    qs = []
    for sl in step_lists:
        for t, st in enumerate(sl):
            if st.label >= 0:
                ctx = "".join(s.text for s in sl[:t])
                qs.append(V.Step(ctx + st.text, st.kind, Z, st.label, st.cand, st.name, st.tag))
    return summarize(run(agent, enc, [[q] for q in qs], write=False)[0])


@torch.no_grad()
def lm_kl_report(agent, enc, rng, cap_lists):
    import torch.nn.functional as F

    texts = V.NEUTRAL["test"] + V.DISTRACT["test"] + [t.split(". You")[0] + "." for t in V.MEET["test"]]
    names = [m for m in TEST_NAMES]
    sents = [" " + t.format(n=rng.choice(names)) for t in texts] * 4
    lives = pad([sl[:6] for sl in cap_lists[:len(sents)]] * (len(sents) // max(1, len(cap_lists)) + 1))[:len(sents)]
    _, Wmem = run_lives(agent, enc, lives)
    out = {}
    for label, s in [("W_only", (0.0, 0.0, 0.0))] + [(f"{'HFA'[a]}={v:+.0f}", tuple(v if i == a else 0.0 for i in range(3)))
                                                     for a in range(3) for v in (-1.0, 1.0)]:
        steps = [V.Step(t, "distract", s) for t in sents]
        b = enc.batch(steps)
        _, _, _, h = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], Wmem, write=False,
                                return_hidden=True)
        h_ref = agent.base_hidden(b["ids"], b["mask"])
        ref = F.log_softmax(agent.lm.lm_head(h_ref).float(), -1)
        mod = F.log_softmax(agent.lm.lm_head(h).float(), -1)
        kl = (ref.exp() * (ref - mod)).sum(-1)
        out[label] = round(float((kl * b["mask"]).sum() / b["mask"].sum()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--icl", action="store_true")
    ap.add_argument("--actions", default="test", choices=("test", "test2"),
                    help="held-out action set; test2 was written later and never used for diagnosis")
    ap.add_argument("--out")
    args = ap.parse_args()
    for k in V.KINDS:
        V.ACTIONS[k]["test"] = V.ACTIONS[k][args.actions]
    agent, _ = NPCAgent.load(args.ckpt)
    enc = Encoder(make_tokenizer(agent.cfg.model_name), "cuda", V.CANDS)
    rng = random.Random(args.seed)
    n = args.n
    sets = {
        "V1_one_shot": [scen_one_shot(rng) for _ in range(n)],
        "V1_s0": [scen_one_shot_rest(rng) for _ in range(n)],
        "V2_change": [scen_change(rng) for _ in range(n)],
        "V3_cap6": [scen_capacity(rng) for _ in range(n // 6)],
        "V4_long200": [scen_long(rng) for _ in range(n // 2)],
    }
    res = {"ckpt": args.ckpt, "seed": args.seed, "actions": args.actions}
    for k, v in sets.items():
        res[k] = summarize(run(agent, enc, v)[0]); print(k, res[k], flush=True)
    res["V1_write_off"] = summarize(run(agent, enc, sets["V1_one_shot"], write=False)[0])

    res["V5_market_buy"] = drive_sweep(agent, enc, rng, lambda r, s: V.market(r, SP, s), V.H)
    res["V5_inn_rent"] = drive_sweep(agent, enc, rng, lambda r, s: V.inn(r, SP, s), V.F)
    stranger = lambda r, s: V.meet(r, SP, r.choice(TEST_NAMES), None, s)  # noqa: E731
    res["V5_stranger_greet"] = drive_sweep(agent, enc, rng, stranger, V.A)

    def stranger_after(r, s):  # someone else is already in memory
        a, b = r.sample(TEST_NAMES, 2)
        return [V.ev(r, SP, a, r.choice(V.KINDS)), V.meet(r, SP, b, None, s)]
    res["V5_stranger_greet_after_memory"] = drive_sweep(agent, enc, rng, stranger_after, V.A)

    for k in V.KINDS:  # trade after one event of that type, hunger -1 / +1
        row = {}
        for h in (-1.0, 1.0):
            lists, meets = [], []
            for _ in range(48):
                nm = rng.choice(TEST_NAMES)
                e = V.ev(rng, SP, nm, k)
                lists.append([e, V.trade(rng, SP, nm, k, (h, 0.0, 0.0))])
                meets.append([e, V.meet(rng, SP, nm, k, Z)])
            p_buy = run(agent, enc, lists)[1][:, 0]
            row[f"H={h:+.0f}"] = round(float(p_buy.mean()), 3)
            if h > 0:  # the same memory, read at a meeting: was the person recognized?
                ok = run(agent, enc, meets)[1].argmax(1) == V.KINDS.index(k)
                row["H=+1|recognized"] = round(float(p_buy[ok].mean()), 3) if ok.any() else None
                row["recognized"] = round(float(ok.float().mean()), 3)
        res[f"V6_trade_p_buy:{k}"] = row
    by_fear = {}
    for a in (-1.0, 1.0):
        lists = []
        for sl in sets["V1_one_shot"]:
            q = sl[-1]
            lists.append(sl[:-1] + [V.Step(q.text, q.kind, (0.0, 0.0, a), q.label, q.cand, q.name, q.tag)])
        by_fear[f"A={a:+.0f}"] = summarize(run(agent, enc, lists)[0])["all"]
    res["V6_known_meet_by_fear"] = by_fear

    steps = [V.meet(rng, SP, nm, None, Z) for nm in TEST_NAMES[:12]] + [V.market(rng, SP, Z) for _ in range(12)]
    b = enc.batch(steps)
    with torch.no_grad():
        lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"],
                              agent.init_W(len(steps), "cuda"), write=False)
        h = agent.base_hidden(b["ids"], b["mask"])
        h = h[torch.arange(len(steps), device="cuda"), b["last_idx"]]
        ref = torch.einsum("bd,bcd->bc", h.float(), agent.lm.get_output_embeddings().weight[b["cand_ids"]].float())
    res["V7_identity_max_abs"] = float((lg - ref).abs().max())
    res["V9_name_read"] = {f"m={m}": name_read(agent, enc, rng, m) for m in (1, 6)}
    res["V8_lm_kl"] = lm_kl_report(agent, enc, rng, sets["V3_cap6"])
    if args.icl:
        res["ICL"] = {k: icl(agent, enc, v) for k, v in sets.items()}
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

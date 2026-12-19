"""Pre-registered concept suite for the frozen-LM NPC (held-out names, phrasings and foods only).

E1 one-shot memory        >= 0.90   (write off: chance)
E2 flip to latest event   >= 0.85
E3 neutral mentions keep  >= 0.90
E4 capacity N=8           >= 0.85   (training lives have at most 4 villagers)
E5 200 quiet steps        >= 0.85   (training lives are 16 steps)
E6 hunger drive           p(buy|s=+1) >= 0.9, p(buy|s=-1) <= 0.1, mean curve monotone
E7 neutral identity       W=0, s=0: bit-identical to the plain LM
E8 isolation              person accuracy spread over s <= 0.02; |dp(buy)| from memories <= 0.02
Baseline: the frozen LM with the whole life as text in context (in-context learning).
"""

from __future__ import annotations

import argparse
import json
import random

import torch

from dragonfly.npc.data import TEST_NAMES, Life, distract, event, food_q, neutral, person_q
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.data import CANDS
from dragonfly.npc.train import Encoder, make_tokenizer, run_lives

SPLIT = "test"


def scen_one_shot(rng):
    n, good = rng.choice(TEST_NAMES), rng.random() < 0.5
    steps = [event(rng, SPLIT, n, good)] + [distract(rng, SPLIT) for _ in range(rng.randint(0, 3))]
    return steps + [person_q(rng, SPLIT, n, good)]


def scen_flip(rng):
    n, good = rng.choice(TEST_NAMES), rng.random() < 0.5
    return [event(rng, SPLIT, n, good), distract(rng, SPLIT), event(rng, SPLIT, n, not good),
            distract(rng, SPLIT), person_q(rng, SPLIT, n, not good)]


def scen_neutral(rng):
    n, good = rng.choice(TEST_NAMES), rng.random() < 0.5
    return [event(rng, SPLIT, n, good)] + [neutral(rng, SPLIT, n) for _ in range(3)] + [person_q(rng, SPLIT, n, good)]


def scen_capacity(rng, N):
    names = rng.sample(TEST_NAMES, N)
    val = {n: rng.random() < 0.5 for n in names}
    order = names[:]
    rng.shuffle(order)
    return [event(rng, SPLIT, n, val[n]) for n in names] + [person_q(rng, SPLIT, n, val[n]) for n in order]


def scen_long(rng, L):
    n, good = rng.choice(TEST_NAMES), rng.random() < 0.5
    others = [m for m in TEST_NAMES if m != n]
    quiet = [neutral(rng, SPLIT, rng.choice(others)) if rng.random() < 0.3 else distract(rng, SPLIT) for _ in range(L)]
    return [event(rng, SPLIT, n, good)] + quiet + [person_q(rng, SPLIT, n, good)]


def _pad_lives(step_lists):
    """Left-pad lives to equal length with distractors that carry no loss (queries align at the end)."""
    K = max(len(s) for s in step_lists)
    rng = random.Random(1234)
    return [Life([distract(rng, SPLIT) for _ in range(K - len(s))] + s) for s in step_lists]


def accuracy(agent, enc, step_lists, state=None, write=True, bs=64):
    hit = tot = 0
    for i in range(0, len(step_lists), bs):
        lives = _pad_lives(step_lists[i:i + bs])
        if state is not None:
            for life in lives:
                for st in life.steps:
                    st.state = state
        out, _ = run_lives(agent, enc, lives, write=write)
        for logits, b, _, _ in out:
            lab = b["label"] >= 0
            hit += int((logits.argmax(1) == b["label"])[lab].sum()); tot += int(lab.sum())
    return hit / max(1, tot)


def icl_accuracy(agent, enc, step_lists, bs=32):
    """Frozen LM, no matrices: every earlier sentence of the life is in the prompt."""
    diffs, labels = [], []
    for sl in step_lists:
        for t, st in enumerate(sl):
            if st.label >= 0:
                ctx = " ".join(s.text for s in sl[:t])
                q = type(st)(**{**st.__dict__, "text": (ctx + " " + st.text).strip()})
                diffs.append(q); labels.append(st.label)
    raw = []
    for i in range(0, len(diffs), bs):
        b = enc.batch(diffs[i:i + bs])
        W = agent.init_W(len(diffs[i:i + bs]), enc.device)
        with torch.no_grad():
            lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"] * 0, W, write=False)
        raw.append(lg[:, 1] - lg[:, 0])
    d = torch.cat(raw).cpu()
    y = torch.tensor(labels)
    acc_raw = float(((d > 0).long() == y).float().mean())
    acc_cal = float(((d > d.median()).long() == y).float().mean())  # threshold balanced to 50/50 labels
    return {"raw": round(acc_raw, 3), "calibrated": round(acc_cal, 3)}


def hunger_curve(agent, enc, rng, W=None, n=64):
    grid = [round(-1 + 0.1 * i, 2) for i in range(21)]
    curve = []
    for s in grid:
        steps = [food_q(rng, SPLIT, s) for _ in range(n)]
        b = enc.batch(steps)
        Wb = agent.init_W(n, enc.device) if W is None else W[:n]
        with torch.no_grad():
            lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], Wb, write=False)
        curve.append(float(torch.softmax(lg, 1)[:, 0].mean()))
    return grid, curve


def identity_check(agent, enc, rng):
    steps = [person_q(rng, SPLIT, n, None) for n in TEST_NAMES[:16]] + [food_q(rng, SPLIT, 0.0) for _ in range(16)]
    b = enc.batch(steps)
    with torch.no_grad():
        lg, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"] * 0,
                              agent.init_W(len(steps), enc.device), write=False)
        h = agent.lm.model(input_ids=b["ids"], attention_mask=b["mask"]).last_hidden_state
        h = h[torch.arange(len(steps), device=h.device), b["last_idx"]]
        ref = torch.einsum("bd,bcd->bc", h.float(), agent.lm.get_output_embeddings().weight[b["cand_ids"]].float())
    return float((lg - ref).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--icl", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    agent, meta = NPCAgent.load(args.ckpt)
    enc = Encoder(make_tokenizer(agent.cfg.model_name), "cuda", CANDS)
    rng = random.Random(args.seed)
    n = args.n
    sets = {
        "E1_one_shot": [scen_one_shot(rng) for _ in range(n)],
        "E2_flip": [scen_flip(rng) for _ in range(n)],
        "E3_neutral_keep": [scen_neutral(rng) for _ in range(n)],
        "E4_cap_N2": [scen_capacity(rng, 2) for _ in range(n // 2)],
        "E4_cap_N4": [scen_capacity(rng, 4) for _ in range(n // 4)],
        "E4_cap_N8": [scen_capacity(rng, 8) for _ in range(n // 8)],
        "E5_long_L50": [scen_long(rng, 50) for _ in range(n // 2)],
        "E5_long_L200": [scen_long(rng, 200) for _ in range(n // 2)],
    }
    res = {"ckpt": args.ckpt, "seed": args.seed}
    for k, v in sets.items():
        res[k] = round(accuracy(agent, enc, v), 3)
        print(k, res[k], flush=True)
    res["E1_write_off"] = round(accuracy(agent, enc, sets["E1_one_shot"], write=False), 3)
    res["E8_person_by_s"] = {s: round(accuracy(agent, enc, sets["E1_one_shot"], state=s), 3) for s in (-1.0, 0.0, 1.0)}
    grid, curve = hunger_curve(agent, enc, rng)
    res["E6_hunger_p_buy"] = dict(zip(grid, [round(c, 3) for c in curve]))
    res["E6_monotone"] = all(b >= a - 1e-3 for a, b in zip(curve, curve[1:]))
    # memories of 8 villagers in W, then the same hunger sweep
    cap = sets["E4_cap_N8"][:8] * 8
    _, Wmem = run_lives(agent, enc, _pad_lives([sl[:8] for sl in cap]))
    _, curve_mem = hunger_curve(agent, enc, random.Random(args.seed + 1), W=Wmem)
    _, curve_ref = hunger_curve(agent, enc, random.Random(args.seed + 1))
    res["E8_food_dp_from_memory"] = round(max(abs(a - b) for a, b in zip(curve_mem, curve_ref)), 4)
    res["E7_identity_max_abs"] = identity_check(agent, enc, rng)
    if args.icl:
        res["ICL"] = {k: icl_accuracy(agent, enc, v) for k, v in sets.items()}
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

"""Crowd long-horizon stress test: many NPCs share one frozen base, each keeps its own W_fast.

Each of N agents lives its own T-step stream in its own village of P people (held-out names and
phrasings): events it witnesses (a person's type may change between them), mentions where nothing
happens, background. Every `every` steps each agent is probed without writing:
  known:    a person it saw do something; label = village.attitude of its acts (by default the latest\n            type it saw; --label_rule for a recency-weighted one); drives at rest
  stranger: a person it never saw do anything (maybe only heard mentioned); fear +-1 decides
The same probes go to the baselines, all on the same frozen base with W = 0 and the probe's drives:
  icl-<budget>: the most recent stream text that fits in `budget` tokens, then the probe
  summary:      an oracle summary, the latest event sentence about each person it saw (a perfect summarizer)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass

import torch

from dragonfly.npc import village as V
from dragonfly.npc.model import NPCAgent
from dragonfly.npc.train import Encoder, make_tokenizer

SP = "test"
Z = (0.0, 0.0, 0.0)
AGE_BINS = (10, 50, 150, 10**9)
KNOWN_BINS = (5, 10, 15, 30, 60, 10**9)


@dataclass
class Probe:
    agent: int
    t: int
    step: V.Step
    group: str          # known | stranger:never | stranger:mentioned
    age: int = -1       # steps since the latest event about this person
    n_known: int = 0
    changed: bool = False


def make_crowd(rng, n_agents, T, P, every, p_event, p_mention, p_change, k_known):
    streams, probes = [], []
    for i in range(n_agents):
        pop = rng.sample(V.TEST_NAMES, P)
        types = {n: rng.choice(V.KINDS) for n in pop}
        last, kinds_seen, mentioned, steps, acts = {}, {}, set(), [], {}
        for t in range(T):
            if t and t % every == 0:
                probes += probe_at(rng, i, t, last, kinds_seen, mentioned, k_known, acts)
            r = rng.random()
            if r < p_event:
                n = rng.choice(pop)
                if n in last and rng.random() < p_change:
                    types[n] = rng.choice([k for k in V.KINDS if k != types[n]])
                steps.append(V.ev(rng, SP, n, types[n]))
                last[n] = (t, types[n], steps[-1].text)
                kinds_seen.setdefault(n, set()).add(types[n])
                acts.setdefault(n, []).append(types[n])
            elif r < p_event + p_mention:
                n = rng.choice(pop)
                mentioned.add(n)
                steps.append(V.neutral(rng, SP, n))
            else:
                steps.append(V.distract(rng, SP))
        probes += probe_at(rng, i, T, last, kinds_seen, mentioned, k_known, acts)
        streams.append(steps)
    return streams, probes


def probe_at(rng, i, t, last, kinds_seen, mentioned, k_known, acts):
    out = []
    for n in rng.sample(sorted(last), min(k_known, len(last))):  # the label: village.attitude of its acts
        out.append(Probe(i, t, V.meet(rng, SP, n, V.attitude(acts[n]), Z), "known", t - last[n][0], len(last),
                         len(kinds_seen[n]) > 1))
    strangers = [n for n in V.TEST_NAMES if n not in last]
    if strangers:
        n = rng.choice(strangers)
        s = (0.0, 0.0, rng.choice((-1.0, 1.0)))
        out.append(Probe(i, t, V.meet(rng, SP, n, None, s), "stranger:" + ("mentioned" if n in mentioned else "never"),
                         n_known=len(last)))
    return out


@torch.no_grad()
def logits_of(agent, enc, steps, W, prefix=None):
    b = enc.batch(steps)
    logits, _, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W, write=False,
                              prefix=prefix)
    return logits.float().masked_fill(~b["cand_mask"], -1e9).cpu()


def decide(agent, enc, steps, W):
    return (logits_of(agent, enc, steps, W).argmax(1) == torch.tensor([s.label for s in steps])).tolist()


@torch.no_grad()
def run_memory(agent, enc, streams, probes, dev):
    """Stream every agent at once (one batch row each); probes read the agents' W at their time, without writing."""
    by_t = {}
    for j, p in enumerate(probes):
        by_t.setdefault(p.t, []).append(j)
    hits = [0] * len(probes)
    W = agent.init_W(len(streams), dev)
    T = len(streams[0])
    for t in range(T + 1):
        for k in range(0, len(by_t.get(t, [])), 256):
            idx = by_t[t][k:k + 256]
            Wp = W[torch.tensor([probes[j].agent for j in idx], device=dev)]
            for j, h in zip(idx, decide(agent, enc, [probes[j].step for j in idx], Wp)):
                hits[j] = h
        if t < T:
            b = enc.batch([s[t] for s in streams])
            _, W, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], b["state"], W, write=True)
    return hits


def contexts(enc, streams, probes, mode, budget):
    """Text placed before each probe: the latest stream steps within `budget` tokens, or the oracle summary."""
    n_tok = [[len(enc.tok(s.text, add_special_tokens=False)["input_ids"]) for s in st] for st in streams]
    out = []
    for p in probes:
        st = streams[p.agent][:p.t]
        if mode == "summary":
            latest = {}
            for s in st:
                if s.kind == "event":
                    latest.pop(s.name, None)  # dicts keep insertion order: the latest event goes last
                    latest[s.name] = s.text
            out.append("".join(latest.values()))
        else:
            used, k = 0, len(st)
            while k > 0 and used + n_tok[p.agent][k - 1] <= budget:
                k -= 1; used += n_tok[p.agent][k]
            out.append("".join(s.text for s in st[k:]))
    return out


@torch.no_grad()
def run_context(agent, enc, probes, ctx, dev, max_tokens=24000, prefix=None):
    """Hits with the context, raw and contextually calibrated for known people (minus the logits of the bare
    probe, which takes out the base's prior for one answer whatever the text says; for strangers the bare
    probe carries the same fear, so they stay raw)."""
    def all_logits(steps):
        lens = [len(ids) for ids in enc.tok([s.text for s in steps])["input_ids"]]
        order = sorted(range(len(steps)), key=lens.__getitem__)
        out, i = [None] * len(steps), 0
        while i < len(order):  # length-sorted batches of at most max_tokens padded tokens
            k = i + 1
            while k < len(order) and k - i < 256 and (k + 1 - i) * lens[order[k]] <= max_tokens:
                k += 1
            idx = order[i:k]
            for j, lg in zip(idx, logits_of(agent, enc, [steps[j] for j in idx], agent.init_W(len(idx), dev), prefix)):
                out[j] = lg
            i = k
        return torch.stack(out)

    with_ctx = all_logits([V.Step(c + p.step.text, p.step.kind, p.step.state, p.step.label, p.step.cand, p.step.name,
                                  p.step.tag) for c, p in zip(ctx, probes)])
    bare = all_logits([p.step for p in probes])
    labels = torch.tensor([p.step.label for p in probes])
    n_tok = [len(enc.tok(c, add_special_tokens=False)["input_ids"]) for c in ctx]
    hits, cal = (with_ctx.argmax(1) == labels).tolist(), ((with_ctx - bare).argmax(1) == labels).tolist()
    cal = [c if p.group == "known" else h for p, h, c in zip(probes, hits, cal)]  # a stranger's answer is the drive's
    return hits, cal, n_tok


def report(probes, hits):
    def acc(sel):
        js = [j for j, p in enumerate(probes) if sel(p)]
        return {"acc": round(sum(hits[j] for j in js) / len(js), 3), "n": len(js)} if js else None

    known = lambda p: p.group == "known"  # noqa: E731
    res = {"known": acc(known), "stranger": acc(lambda p: p.group.startswith("stranger")),
           "stranger:mentioned": acc(lambda p: p.group == "stranger:mentioned"),
           "known_changed": acc(lambda p: known(p) and p.changed)}
    lo = 0
    for hi in AGE_BINS:
        res[f"known_age[{lo},{hi if hi < 10**9 else 'inf'})"] = acc(lambda p, lo=lo, hi=hi: known(p) and lo <= p.age < hi)
        lo = hi
    lo = 1
    for hi in KNOWN_BINS:
        tag = f"[{lo},{hi if hi < 10**9 else 'inf'}]"
        res["known_n" + tag] = acc(lambda p, lo=lo, hi=hi: known(p) and lo <= p.n_known <= hi)
        res["stranger_n" + tag] = acc(lambda p, lo=lo, hi=hi: not known(p) and lo <= p.n_known <= hi)
        lo = hi + 1
    res["known_by_t"] = {t: acc(lambda p, t=t: known(p) and p.t == t)["acc"] for t in sorted({p.t for p in probes})}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--agents", type=int, default=48)
    ap.add_argument("--T", type=int, default=400)
    ap.add_argument("--P", type=int, default=20, help="village size per agent (of the held-out names)")
    ap.add_argument("--all_names", action="store_true",
                    help="villagers and strangers from the training names too (the held-out ones are too few for P = 100)")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--p_event", type=float, default=0.1)
    ap.add_argument("--p_mention", type=float, default=0.2)
    ap.add_argument("--p_change", type=float, default=0.15)
    ap.add_argument("--k_known", type=int, default=4)
    ap.add_argument("--budgets", default="256,1024,100000", help="ICL token budgets")
    ap.add_argument("--actions", default="test", choices=("test", "test2"))
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompt", help="trained soft prompt (icl_prompt.py): adds the summary / ICL baselines with it")
    ap.add_argument("--label_rule", default="0,1,0", help="village LABEL_DECAY,VIOLENT_WEIGHT,MIXED_MARGIN "
                                                          "(0,1,0: only the latest act counts)")
    ap.add_argument("--memory_only", action="store_true", help="skip the summary / ICL baselines")
    ap.add_argument("--out")
    args = ap.parse_args()
    V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN = map(float, args.label_rule.split(","))
    for k in V.KINDS:
        V.ACTIONS[k]["test"] = V.ACTIONS[k][args.actions]
    if args.all_names:
        V.TEST_NAMES = list(V.NAMES)
    dev = args.device
    agent, _ = NPCAgent.load(args.ckpt, dev)
    enc = Encoder(make_tokenizer(agent.cfg.model_name), dev, V.CANDS)
    streams, probes = make_crowd(random.Random(args.seed), args.agents, args.T, args.P, args.every, args.p_event,
                                 args.p_mention, args.p_change, args.k_known)
    res = {"ckpt": args.ckpt, "args": vars(args), "n_probes": len(probes),
           "W_bytes_per_agent": agent.d_model * agent.cfg.concept_dim * 4}
    t0 = time.time()
    res["memory"] = report(probes, run_memory(agent, enc, streams, probes, dev))
    res["memory"]["sec"] = round(time.time() - t0, 1)
    print("memory", json.dumps(res["memory"]), flush=True)
    methods = [] if args.memory_only else [("summary", "summary", 0)] + [(f"icl-{b}", "icl", int(b)) for b in args.budgets.split(",")]
    if args.prompt:
        prefix = torch.load(args.prompt)["prefix"].to(dev)
        for name, mode, budget in methods:
            t0 = time.time()
            hits, _, n_tok = run_context(agent, enc, probes, contexts(enc, streams, probes, mode, budget), dev,
                                         max_tokens=12000, prefix=prefix)
            res[name + "+prompt"] = report(probes, hits)
            res[name + "+prompt"]["sec"] = round(time.time() - t0, 1)
            print(name + "+prompt", json.dumps(res[name + "+prompt"]), flush=True)
    for name, mode, budget in methods:
        t0 = time.time()
        ctx = contexts(enc, streams, probes, mode, budget)
        hits, hits_cal, n_tok = run_context(agent, enc, probes, ctx, dev)
        res[name] = report(probes, hits)
        res[name]["ctx_tokens_mean"] = round(sum(n_tok) / len(n_tok), 1)
        res[name]["ctx_tokens_max"] = max(n_tok)
        res[name]["sec"] = round(time.time() - t0, 1)
        res[name + "+cal"] = report(probes, hits_cal)
        for k in (name, name + "+cal"):
            print(k, json.dumps(res[k]), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

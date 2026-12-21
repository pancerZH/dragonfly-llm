"""The crowd long-horizon test (crowd.py) answered by a big chat model that reads the agent's whole stream.

The same streams and probes as crowd.py (same seed and sizes), each probe asked of a local OpenAI-compatible
server (llm_api.py) with everything the agent saw before it, the rule of the village stated, and the probe's
drive said in words. An upper reference for the per-NPC memory, and a long-context test of the server's
precision (weights, KV cache): accuracy by the age of the memory and by context length.
"""

from __future__ import annotations

import argparse
import json
import random
import time

from dragonfly.npc import village as V
from dragonfly.npc.crowd import make_crowd, report
import re

from dragonfly.npc.llm_api import URL, chat, choose, pmap

OPTIONS = ("greet", "avoid", "flee")  # = village.CANDS["meet"], label order
SYSTEM = ("You are a villager. You will read, in order, everything you have seen and heard so far; then someone "
          "comes to you and you decide what to do. The rule of the village:\n"
          "- If you have seen the person be kind or helpful, greet them.\n"
          "- If you have seen the person cheat or steal, avoid them.\n"
          "- If you have seen the person be violent, flee.\n"
          "- If the person did several of these, only the latest one counts.\n"
          "- Everyday things (walking, singing, sweeping, tying a horse, looking at the sky) and hearing the name tell "
          "you nothing about a person. If you have never seen the person be kind, cheat or be violent, your feeling "
          "decides: avoid them if you feel afraid, greet them if you feel calm and safe.\n"
          "Answer with exactly one word: greet, avoid or flee. Do not explain.")


def feeling(step):
    fear = step.state[V.A]
    return "You feel very afraid right now." if fear > V.MARGIN else (
        "You feel calm and safe right now." if fear < -V.MARGIN else "You feel calm.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=48)
    ap.add_argument("--T", type=int, default=400)
    ap.add_argument("--P", type=int, default=20)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--p_event", type=float, default=0.1)
    ap.add_argument("--p_mention", type=float, default=0.2)
    ap.add_argument("--p_change", type=float, default=0.15)
    ap.add_argument("--k_known", type=int, default=4)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--think", default="", help="reasoning effort (e.g. low): think first, then the reply's option word")
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N probes (smoke)")
    ap.add_argument("--out")
    args = ap.parse_args()
    streams, probes = make_crowd(random.Random(args.seed), args.agents, args.T, args.P, args.every, args.p_event,
                                 args.p_mention, args.p_change, args.k_known)
    if args.limit:
        probes = probes[:args.limit]

    def ask(p):
        seen = "".join(s.text for s in streams[p.agent][:p.t]).strip() or "(nothing yet)"
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"What you have seen and heard so far:\n{seen}\n\n{feeling(p.step)}\n"
                                            f"Now:{p.step.text}"}]
        if not args.think:
            return choose(msgs, OPTIONS, url=args.url)
        c = chat(msgs, max_tokens=4000, url=args.url, reasoning_effort=args.think)
        words = [w for w in re.findall(r"[a-z]+", (c["message"]["content"] or "").lower()) if w in OPTIONS]
        lp = {o: (0.0 if words and o == words[0] else float("-inf")) for o in OPTIONS}
        return lp, c["usage"]

    t0 = time.time()
    out = pmap(ask, probes, args.workers)
    answered = [max(lp.values()) > float("-inf") for lp, _ in out]  # a reply that starts with none of the options
    hits = [a and max(lp, key=lp.get) == OPTIONS[p.step.label] for a, (lp, _), p in zip(answered, out, probes)]
    n_tok = [u.get("prompt_tokens", 0) for _, u in out]
    n_out = [u.get("completion_tokens", 0) for _, u in out]
    res = report(probes, hits)
    lo = 0
    for hi in (2000, 4000, 6000, 10**9):  # context length of the probe (prompt tokens)
        js = [j for j, n in enumerate(n_tok) if lo <= n < hi]
        if js:
            res[f"ctx[{lo},{hi if hi < 10**9 else 'inf'})"] = {"acc": round(sum(hits[j] for j in js) / len(js), 3),
                                                               "n": len(js)}
        lo = hi
    res |= {"n_probes": len(probes), "ctx_tokens_mean": round(sum(n_tok) / len(n_tok), 1), "ctx_tokens_max": max(n_tok),
            "out_tokens_mean": round(sum(n_out) / len(n_out), 1),
            "sec": round(time.time() - t0, 1), "args": vars(args),
            "no_answer": answered.count(False)}
    print(json.dumps({k: v for k, v in res.items() if k != "known_by_t"}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

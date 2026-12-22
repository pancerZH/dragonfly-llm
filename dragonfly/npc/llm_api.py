"""A local OpenAI-compatible chat server (Basalt serving Qwen4-35B-A3B) as teacher and judge.

`python -m dragonfly.npc.llm_api` checks a running server: logprobs, the judge on the hand-written lines of
open_gen.JUDGE_CHECK, and decode speed with one request and with several at once.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8080/v1/chat/completions"


def chat(messages, max_tokens=1, top_logprobs=0, temperature=0.0, model="qwen4", url=URL, **extra):
    """One chat completion with thinking off; returns the first choice (and its logprobs when asked)."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "reasoning_effort": "none", **extra}
    if top_logprobs:
        body |= {"logprobs": True, "top_logprobs": top_logprobs}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    return out["choices"][0] | {"usage": out.get("usage", {})}


def choose(messages, options, **kw):
    """Log-probability of each option word as the reply's first token: the best of the top-20 tokens that start
    it (an option split into several tokens is matched by its first one); -inf when none is there."""
    c = chat(messages, max_tokens=1, top_logprobs=20, **kw)
    lp = dict.fromkeys(options, -math.inf)
    first = (c.get("logprobs") or {}).get("content") or [{"top_logprobs": []}]  # now and then a reply comes back empty
    for t in first[0]["top_logprobs"]:
        w = t["token"].strip().lower()
        for o in options:
            if w and o.startswith(w):
                lp[o] = max(lp[o], t["logprob"])
    return lp, c["usage"]


def wait_ready(url=URL, timeout=900):
    """Block until the server answers (it takes ~45 s to load after a start); raise after timeout seconds."""
    t0 = time.time()
    while True:
        try:
            chat([{"role": "user", "content": "hi"}], url=url)
            return
        except OSError:
            if time.time() - t0 > timeout:
                raise
            time.sleep(5)


def pmap(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


JUDGE_SYSTEM = ("You rate short lines from a story. Say how the narrator (\"you\") feels about the other person "
                "in the line. Answer with one word: friendly, neutral, suspicious or afraid.")


def main():
    from dragonfly.npc.open_gen import JUDGE_CHECK, LABELS

    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    c = chat([{"role": "user", "content": "Reply with the word ready."}], max_tokens=4, top_logprobs=5, url=args.url)
    print("reply:", repr(c["message"]["content"]), "| first token top-5:",
          [(t["token"], round(t["logprob"], 3)) for t in c["logprobs"]["content"][0]["top_logprobs"]])

    def judge(line):
        return choose([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": line}], LABELS,
                      url=args.url)[0]
    t0 = time.time()
    res = pmap(judge, [t for t, _ in JUDGE_CHECK], args.workers)
    pred = [max(r, key=r.get) for r in res]
    acc = sum(p == lab for p, (_, lab) in zip(pred, JUDGE_CHECK)) / len(JUDGE_CHECK)
    print(f"judge on {len(JUDGE_CHECK)} hand-written lines: {acc:.3f} in {time.time() - t0:.1f}s",
          [(t[:50], lab, p) for p, (t, lab) in zip(pred, JUDGE_CHECK) if p != lab])

    story = [{"role": "user", "content": "Write a 300-word story about a village baker."}]
    for n in (1, args.workers):
        t0 = time.time()
        outs = pmap(lambda _: chat(story, max_tokens=256, temperature=0.7, url=args.url), range(n), n)
        toks = sum(o["usage"].get("completion_tokens", 0) for o in outs)
        dt = time.time() - t0
        print(f"decode, {n} at once: {toks} tokens in {dt:.1f}s = {toks / dt:.1f} tok/s")


if __name__ == "__main__":
    main()

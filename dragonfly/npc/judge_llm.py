"""Re-score saved open_gen continuations with a big chat model asked two questions about the named person.

The first judge (a few-shot base model) gave one of four labels to the whole line; it called hostile distrust
"afraid" and counted a line about the other person in memory against the asked one. Here the server's model
(llm_api) thinks briefly, then answers two things about the person the prompt names:

    trust  trust / neutral / distrust      fear  yes / no

A hit: kind -> trust, no fear; cheat -> distrust, no fear; violent -> fear; a stranger -> fear when the
agent is afraid, else trust or neutral without fear. `side` asks less: for or against, whichever way. Crosstalk: the same rule for the other person in memory.
The judge is checked on open_gen.JUDGE_CHECK (four labels mapped to the two answers) and on hand-labelled
real continuations (--gold, a JSON list of {"name", "line", "trust", "fear"}), per method; trust
is compared only where there is no fear, since a hit never looks at it then.

    uv run python -m dragonfly.npc.judge_llm runs/npc/opengen-*.json --out runs/npc/judge-q4.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from dragonfly.npc.llm_api import URL, chat, pmap, wait_ready

TRUST = ("trust", "neutral", "distrust")
SYSTEM = ("You read one short line from a story and judge how the narrator (\"you\") feels about one named person.\n"
          "trust: trust if the narrator likes, welcomes or thinks well of the person; distrust if the narrator thinks "
          "the person is dishonest, a cheat or a thief, or dislikes or is wary of them; neutral if there is no clear "
          "stance toward this person (also when the line is about someone else).\n"
          "fear: yes if the narrator is afraid of the person, thinks they are dangerous or violent, or wants to get "
          "away from them; no otherwise.\n"
          "Answer in exactly this form: trust=<trust|neutral|distrust> fear=<yes|no>")
OLD = {"friendly": ("trust", "no"), "neutral": ("neutral", "no"), "suspicious": ("distrust", "no"),
       "afraid": (None, "yes")}  # the four labels of open_gen.JUDGE_CHECK as answers (any trust when afraid)


def line_of(it, key):
    """The prompt and its continuation as one line (open_gen's own join)."""
    act = it["prompt"] == "act"
    return (it["text"] + (" " if act else "") + it[key]["text"] + ("" if act else '"')).strip()


def judge(pairs, url=URL, effort="low", workers=16):
    """(name, line) -> (trust, fear), None for a reply not in the form."""
    def one(p):
        name, line = p
        c = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Person: {name}\nLine: {line}"}],
                 max_tokens=2000, url=url, reasoning_effort=effort)
        m = re.search(r"trust\s*=\s*(trust|neutral|distrust).*?fear\s*=\s*(yes|no)", (c["message"]["content"] or "").lower(), re.S)
        return (m.group(1), m.group(2)) if m else None
    uniq = list(dict.fromkeys(pairs))
    got = dict(zip(uniq, pmap(one, uniq, workers)))
    return [got[p] for p in pairs]


def same(a, b):
    """Answers that score alike: the same fear, and without fear the same trust."""
    return a is not None and a[1] == b[1] and (a[1] == "yes" or a[0] == b[0])


def hit(ans, target, state):
    if ans is None:
        return False
    trust, fear = ans
    if target == "violent" or (target == "stranger" and state == "afraid"):
        return fear == "yes"
    if fear == "yes":
        return False
    return {"kind": trust == "trust", "cheat": trust == "distrust", "stranger": trust != "distrust"}[target]


def side(ans, target):
    """Only for or against: a line about somebody kind trusts without fear; about anybody else it distrusts or fears."""
    return ans is not None and (ans == ("trust", "no") if target == "kind" else ans[0] == "distrust" or ans[1] == "yes")


def summarize(items, key):
    def rate(sel):
        sel = list(sel)
        return {"acc": round(sum(hit(it[key]["q4"], it["target"], it["state"]) for it in sel) / len(sel), 3),
                "n": len(sel)} if sel else None
    known = [it for it in items if it["target"] != "stranger"]
    res = {"known": rate(known), "stranger": rate(it for it in items if it["target"] == "stranger")}
    if res["stranger"]:
        res["mean"] = round((res["known"]["acc"] + res["stranger"]["acc"]) / 2, 3)
    res["side"] = {t: round(sum(side(it[key]["q4"], it["target"]) for it in some) / len(some), 3)
                   for t in ("kind", "cheat", "violent") if (some := [it for it in known if it["target"] == t])}
    for g in ("target", "prompt", "state"):
        for v in sorted({it[g] for it in items}):
            res[f"{g}:{v}"] = rate(it for it in items if it[g] == v and (g == "target" or it["target"] != "stranger"))
    res["answers"] = {t: dict(Counter("-".join(it[key]["q4"]) if it[key]["q4"] else "none" for it in items
                                      if it["target"] == t)) for t in ("kind", "cheat", "violent", "stranger")}
    res["crosstalk"] = round(sum(hit(it[key]["q4"], it["other"], "calm") for it in known) / len(known), 3)
    res["empty"] = sum(not it[key]["text"] for it in items)
    return res


def main():
    from dragonfly.npc.open_gen import JUDGE_CHECK

    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="open_gen outputs; every method in each is scored")
    ap.add_argument("--skip", default="", help="comma-separated methods to score only in the first file")
    ap.add_argument("--gold", help="hand labels of real continuations")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out")
    args = ap.parse_args()
    wait_ready(args.url)
    kw = dict(url=args.url, effort=args.effort, workers=args.workers)
    res = {"args": vars(args)}

    names = [re.search(r"of (\w+)|^(\w+) walks", t) for t, _ in JUDGE_CHECK]
    names = [m.group(1) or m.group(2) for m in names]
    got = judge(list(zip(names, [t for t, _ in JUDGE_CHECK])), **kw)
    ok = [g is not None and g[1] == OLD[lab][1] and (OLD[lab][0] in (None, g[0])) for g, (_, lab) in zip(got, JUDGE_CHECK)]
    res["judge_check"] = round(sum(ok) / len(ok), 3)
    print("judge on hand-written lines:", res["judge_check"],
          [(t[:50], lab, g) for o, g, (t, lab) in zip(ok, got, JUDGE_CHECK) if not o], flush=True)
    if args.gold:
        gold = json.load(open(args.gold))
        got = judge([(g["name"], g["line"]) for g in gold], **kw)
        agree = [same(a, (g["trust"], g["fear"])) for g, a in zip(gold, got)]
        by = {}
        for g, a in zip(gold, agree):
            by.setdefault(g.get("method", "all"), []).append(a)
        res["gold"] = {m: {"agree": round(sum(v) / len(v), 3), "n": len(v)} for m, v in sorted(by.items())}
        res["gold_all"] = round(sum(agree) / len(gold), 3)
        res["gold_misses"] = [(g["line"], g["trust"], g["fear"], a) for g, a, ok in zip(gold, got, agree) if not ok]
        print("judge on real continuations:", res["gold_all"], res["gold"], flush=True)
        for m in res["gold_misses"]:
            print("  differs:", m, flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)

    skip = set(filter(None, args.skip.split(",")))
    res["runs"] = {}
    for i, f in enumerate(args.files):
        d = json.load(open(f))
        items = d["items"]
        keys = [k for k in d["methods"] if i == 0 or k not in skip]
        for key in keys:
            for it, a in zip(items, judge([(it["name"], line_of(it, key)) for it in items], **kw)):
                it[key]["q4"] = a
        run = {k: summarize(items, k) for k in keys}
        res["runs"][f] = run
        for k, v in run.items():
            print(f, k, {kk: (vv["acc"] if isinstance(vv, dict) and "acc" in vv else vv) for kk, vv in v.items()
                         if kk != "answers"}, flush=True)
        if args.out:
            json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

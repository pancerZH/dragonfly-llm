"""Teacher text for sequence-level distillation: a big chat model (llm_api) continues the training prompts.

A fixed pool of training lives (village.sample_life, the same world settings as the training run), one probe
per life (distill.probe: the people it knows with their latest deed, a prompt, a drive state), and one
continuation from the server's model told the summary and asked to continue the prompt in character.
train.py --seq_distill draws its lives from the pool and learns the continuations by cross-entropy.

    uv run python -m dragonfly.npc.teacher_llm --n 20000 --min_cast 1 --drive_dropout 0.2 --out data/npc/teacher-q4.pt

With --long R,W, the pool is R rows of long lives (village.LongLife, one after another in a row) cut into W
windows of --k_steps, as train.py --long_rows walks them (W carried, reset where a new life starts); after
every window a probe about someone of that life (village.record_text of their whole record) or a stranger.

With --opengen, the same model continues open_gen's held-out items instead (its ceiling as a teacher), with
this teacher prompt (chat-qwen4) and with open_gen's own chat prompt (chat-qwen4-plain), into an open_gen-style
JSON that judge_llm scores.
"""

from __future__ import annotations

import argparse
import random
import re
import time
from pathlib import Path

import torch

from dragonfly.npc import village as V
from dragonfly.npc.distill import probe
from dragonfly.npc.llm_api import URL, chat, pmap, wait_ready

SYSTEM = ("You are a villager in a story. The user tells you what you know and how you feel, then gives the start "
          "of a line. Write only the words that come next, ending the sentence (and closing the quote if the line "
          "opens one). One short sentence; do not repeat the start.\n"
          "The story calls you \"you\": outside quotes keep it so (\"You smile at him.\", \"You say that he is kind.\"); "
          "only inside quotes say \"I\".\n"
          "Let what you know about the person and how you feel show: warm to someone who has been good to you, wary "
          "of a cheat, afraid of someone dangerous. Someone you have never met is just a stranger: be plain or polite "
          "with them, unless you feel afraid.")


def finish(text, prompt):
    """The continuation joined to its prompt: a space after a word, none after an open quote; speech ends at
    its closing quote, the rest at the first sentence end."""
    text = text.strip().strip("*").strip()
    if prompt.endswith('"'):
        text = text.lstrip('"').split('"')[0].strip()
        return text + '"' if len(text.split()) >= 2 else ""
    if text.startswith('"'):  # speech where the line wants an act: dropped
        return ""
    quote = False
    for i, ch in enumerate(text):
        quote ^= ch == '"'
        if (ch in ".!?\n" and not quote) or (ch == '"' and not quote):  # a sentence end, or the end of a quote
            text = text[:i + 1]
            break
    return " " + text.strip() if len(text.split()) >= 2 and text.count('"') % 2 == 0 else ""


def ask(summary, prompt, name, system, temp, url):
    if not re.search(rf"\b{name}\b", summary) and system == SYSTEM:
        summary += f" You have never met {name}."
    c = chat([{"role": "system", "content": system},
              {"role": "user", "content": f"What you know and feel:{summary or ' nothing special.'}\n\n"
                                          f"Start of the line: {prompt.strip()}"}],
             max_tokens=48, temperature=temp, url=url)
    return c["message"]["content"] or ""


def long_pool(args):
    """R rows x W windows of long lives, a probe after each window, the teacher's continuation of each."""
    from dragonfly.npc.distill import PROMPTS

    lo, hi = map(int, args.long_len.split(","))
    rng = random.Random(args.seed)
    R, Wn = map(int, args.long.split(","))
    windows, resets, probes = [], [], []
    for _ in range(R):
        life, row_w, row_r, row_p = None, [], [], []
        for _ in range(Wn):
            fresh = life is None or life.left <= 0
            if fresh:
                life = V.LongLife(rng, rng.randint(lo, hi))
            row_w.append(life.window(rng, args.k_steps))
            row_r.append(fresh)
            s = V.train_state(rng)
            if life.acts and rng.random() > 0.2:
                n = rng.choice(sorted(life.acts))
                summary = V.record_text(n, life.acts[n])
            else:
                n, summary = rng.choice(life.outsiders), ""
            summary += "".join(V.FEELING[d] for d in V.FEELING if s[d] > V.MARGIN)
            row_p.append((summary, rng.choice(PROMPTS).format(n=n), s, n))
        windows.append(row_w); resets.append(row_r); probes.append(row_p)
    flat = [p for row in probes for p in row]
    t0 = time.time()
    raw = []
    for i in range(0, len(flat), 1000):
        raw += pmap(lambda pr: ask(pr[0], pr[1], pr[3], SYSTEM, args.temp, args.url), flat[i:i + 1000], args.workers)
        print(f"{len(raw)}/{len(flat)} in {time.time() - t0:.0f}s", flush=True)
    it = iter(raw)
    items = [[(p, finish(next(it), p), s) for _, p, s, _ in row] for row in probes]  # empty continuation: no probe
    torch.save({"windows": windows, "resets": resets, "items": items,
                "summaries": [[p[0] for p in row] for row in probes], "args": vars(args)}, args.out)
    for row_p, row_i in zip(probes[:1], items[:1]):
        for (sm, _, _, _), (p, c, _) in list(zip(row_p, row_i))[::max(1, Wn // 12)]:
            print(repr(sm[-120:]), "|", p + c)


def opengen(args):
    """Continue open_gen's items; stored as open_gen stores them (no joining space, no closing quote)."""
    import json

    from dragonfly.npc.open_gen import CHAT_SYSTEM

    d = json.load(open(args.opengen))
    items = d["items"]
    for key, system in (("chat-qwen4", SYSTEM), ("chat-qwen4-plain", CHAT_SYSTEM)):
        raw = pmap(lambda it: ask(it["facts"], it["text"], it["name"], system, args.temp, args.url), items, args.workers)
        for it, r in zip(items, raw):
            it[key] = {"text": finish(r, it["text"]).strip().removesuffix('"')}
        print(key, "done", flush=True)
    keep = ("prompt", "state", "target", "other", "name", "facts", "text", "chat-qwen4", "chat-qwen4-plain")
    json.dump({"source": args.opengen, "methods": {"chat-qwen4": {}, "chat-qwen4-plain": {}},
               "items": [{k: it[k] for k in keep} for it in items]}, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="lives in the pool")
    ap.add_argument("--k_steps", type=int, default=16)
    ap.add_argument("--min_cast", type=int, default=2)
    ap.add_argument("--drive_dropout", type=float, default=0.0)
    ap.add_argument("--hungry_trade", type=float, default=0.4)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--long", help="R,W: a pool of long-life rows (see above) instead of short lives")
    ap.add_argument("--long_len", default="100,3000")
    ap.add_argument("--label_rule", default="0,1,0", help="village LABEL_DECAY,VIOLENT_WEIGHT,MIXED_MARGIN")
    ap.add_argument("--opengen", help="continue this open_gen output's held-out items instead of building a pool")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wait_ready(args.url)
    V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN = map(float, args.label_rule.split(","))
    if args.opengen:
        return opengen(args)
    if args.long:
        V.MIN_CAST, V.DRIVE_DROPOUT, V.HUNGRY_TRADE = args.min_cast, args.drive_dropout, args.hungry_trade
        return long_pool(args)
    V.MIN_CAST, V.DRIVE_DROPOUT, V.HUNGRY_TRADE = args.min_cast, args.drive_dropout, args.hungry_trade
    rng = random.Random(args.seed)
    lives = [V.sample_life(rng, args.k_steps, "train") for _ in range(args.n)]
    probes = [probe(rng, life) for life in lives]
    probes = [(*p, next(n for n in V.NAMES if re.search(rf"\b{n}\b", p[1]))) for p in probes]  # who is asked about

    def one(pr):
        summary, prompt, _, name = pr
        return ask(summary, prompt, name, SYSTEM, args.temp, args.url)

    t0 = time.time()
    raw = []
    for i in range(0, len(probes), 1000):
        raw += pmap(one, probes[i:i + 1000], args.workers)
        print(f"{len(raw)}/{len(probes)} in {time.time() - t0:.0f}s", flush=True)
    items = [(p, finish(r, p), s) for (_, p, s, _), r in zip(probes, raw)]
    keep = [i for i, (_, c, _) in enumerate(items) if c]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"lives": [lives[i] for i in keep], "items": [items[i] for i in keep],
                "summaries": [probes[i][0] for i in keep], "args": vars(args)}, args.out)
    print(f"{len(keep)}/{len(items)} kept in {time.time() - t0:.0f}s")
    for i in keep[:12]:
        print(repr(probes[i][0][-90:]), "|", items[i][0] + items[i][1])


if __name__ == "__main__":
    main()

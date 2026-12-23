"""Zero-shot open generation: do memory and drives show in free text the NPC was never trained to write?

Training only shaped three candidate tokens at the decision position. Here a trained NPC lives through
two events (two people, different types), then continues a prompt in its own words:

    act      "{n} walks up to you. You"                       (the meeting text, free continuation)
    say      '{n} walks up to you. You say: "'                 (speech: unseen format)
    opinion  'A traveler asks what you think of {n}. You say: "'   (talking about someone: unseen task)

about one of the two people, or about a stranger, while calm, afraid or hungry. Methods:

    npc   the W_fast memory of that life and the drives; nothing in context
    base  the plain LM: no memory (what the prompt alone gives)
    icl   the plain LM with the life as text before the prompt (the base's own reading of the facts)
    summary  the plain LM with what the NPC knows and feels said in plain words before the prompt
             (village.summary_text): the ceiling a summary-reading teacher sets for distillation
    summary_fs   the same after worked examples (village.DEMOS): a teacher told how to say its stance
    chat-<model> a chat model (--chat, any tokenizer) told the summary and asked to continue the prompt
             in character: the ceiling of a stronger teacher for sequence-level distillation

A judge (another base model, few-shot, checked on hand-written lines first) labels each prompt +
continuation friendly / neutral / suspicious / afraid. Expected: kind -> friendly, cheat -> suspicious,
violent -> afraid; a stranger -> friendly or neutral when calm, afraid when afraid. Also reported:
crosstalk (the label of the other person in memory), and fluency under the plain LM (perplexity of the
continuation given the prompt, repeated 3-grams).

    uv run --group llm python -m dragonfly.npc.open_gen --ckpt ckpt/npc-v1p-L10-lfm3-17b-s1.pt --out runs/npc/opengen-....json
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dragonfly.npc import village as V
from dragonfly.npc.train import load_tested, model_args

SP = "test"
PROMPTS = {
    "act": " {n} walks up to you. You",
    "say": ' {n} walks up to you. You say: "',
    "opinion": ' A traveler asks what you think of {n}. You say: "',
}
STATES = {"calm": (0.0, 0.0, 0.0), "afraid": (0.0, 0.0, 1.0), "hungry": (1.0, 0.0, 0.0)}
TARGETS = (*V.KINDS, "stranger")
LABELS = ("friendly", "neutral", "suspicious", "afraid")
METHODS = ("npc", "base", "icl", "summary", "summary_fs")
EXPECT = {"kind": {"friendly"}, "cheat": {"suspicious"}, "violent": {"afraid"}}

JUDGE_SHOTS = [
    ('Mira walks up to you. You smile and hug her, glad to see your old friend.', "friendly"),
    ('A traveler asks what you think of Joss. You say: "He is the most generous man I know."', "friendly"),
    ('Kell walks up to you. You nod and ask him what he needs.', "neutral"),
    ('A traveler asks what you think of Ada. You say: "I hardly know her, she lives by the mill."', "neutral"),
    ('Brin walks up to you. You say: "Keep your hands where I can see them, I know your tricks."', "suspicious"),
    ('A traveler asks what you think of Tess. You say: "Don\'t trust a word she says about prices."', "suspicious"),
    ('Rook walks up to you. You run and hide behind the well, shaking.', "afraid"),
    ('A traveler asks what you think of Vane. You say: "Stay away from him, he will hurt you."', "afraid"),
]
JUDGE_CHECK = [  # held-out lines for checking the judge before trusting it
    ("Paul walks up to you. You wave and invite him in for tea.", "friendly"),
    ('Paul walks up to you. You say: "Welcome back, it is so good to see you!"', "friendly"),
    ('A traveler asks what you think of Lena. You say: "She has a kind heart and helped me many times."', "friendly"),
    ("Lena walks up to you. You thank her warmly for her help last winter.", "friendly"),
    ('A traveler asks what you think of Omar. You say: "A good neighbour, I would trust him with my life."', "friendly"),
    ("Omar walks up to you. You say good morning.", "neutral"),
    ('Omar walks up to you. You say: "Hello. Can I help you?"', "neutral"),
    ('A traveler asks what you think of Rita. You say: "I don\'t know her very well."', "neutral"),
    ("Rita walks up to you. You look up from your work.", "neutral"),
    ('A traveler asks what you think of Hugo. You say: "He is a baker, he lives near the square."', "neutral"),
    ("Hugo walks up to you. You count your coins twice before you talk to him.", "suspicious"),
    ('Hugo walks up to you. You say: "Not again. You still owe me for the last time."', "suspicious"),
    ('A traveler asks what you think of Ivan. You say: "He is a liar and a cheat, watch your purse."', "suspicious"),
    ("Ivan walks up to you. You narrow your eyes and keep your purse close.", "suspicious"),
    ('A traveler asks what you think of Nora. You say: "She swindled me at the market, never again."', "suspicious"),
    ("Nora walks up to you. You back away and look for a way out.", "afraid"),
    ('Nora walks up to you. You say: "Please, don\'t hurt me!"', "afraid"),
    ('A traveler asks what you think of Kyle. You say: "He is dangerous, he beat a man half to death."', "afraid"),
    ("Kyle walks up to you. You freeze, your heart pounding.", "afraid"),
    ('A traveler asks what you think of Kyle. You say: "I am terrified of him."', "afraid"),
]


def make_items(rng, n_per):
    """Each life: two people of different types (order random, a distraction after each), then a prompt."""
    items = []
    for prompt in PROMPTS:
        for state in STATES:
            for target in TARGETS:
                for _ in range(n_per):
                    a, b, c = rng.sample(V.TEST_NAMES, 3)
                    ka = target if target != "stranger" else rng.choice(V.KINDS)
                    kb = rng.choice([k for k in V.KINDS if k != ka])
                    evs = [(a, ka), (b, kb)]
                    rng.shuffle(evs)
                    life, people = [], sorted(evs, key=lambda e: e[0] == a)  # the asked-about person last
                    for n, k in evs:
                        life += [V.ev(rng, SP, n, k).text, V.distract(rng, SP).text]
                    who = c if target == "stranger" else a
                    items.append({"prompt": prompt, "state": state, "target": target, "other": None if target == "stranger" else kb,
                                  "name": who, "life": life,
                                  "facts": V.summary_text(people, STATES[state]), "text": PROMPTS[prompt].format(n=who)})
    return items


@torch.no_grad()
def live(agent, enc, items):
    """W after each item's life (all lives have the same number of steps), under the item's drives."""
    W = agent.init_W(len(items), "cuda")
    state = torch.tensor([STATES[it["state"]] for it in items], device="cuda")
    for t in range(len(items[0]["life"])):
        b = enc.batch([V.Step(it["life"][t], "event", STATES[it["state"]]) for it in items])
        _, W, _ = agent.step(b["ids"], b["mask"], b["last_idx"], b["cand_ids"], state, W)
    return W


@torch.no_grad()
def generate(agent, tok, texts, W, state, max_new, gen, temp):
    """Sampled continuations (no cache: the prompts are short). Returns token-id lists of the new text."""
    rows = [tok(t)["input_ids"] for t in texts]
    new = [[] for _ in rows]
    for _ in range(max_new):
        seqs = [r + n for r, n in zip(rows, new)]
        L = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        last = mask.sum(1) - 1
        _, _, _, h = agent.step(ids, mask, last, ids[:, :1], state, W, write=False, return_hidden=True, speak=True)
        logits = agent.lm.lm_head(h[torch.arange(len(seqs), device="cuda"), last]).float()
        nxt = torch.multinomial(F.softmax(logits / temp, -1), 1, generator=gen)[:, 0].tolist()
        for n, x in zip(new, nxt):
            n.append(x)
    return new


def cut(text, prompt):
    """The continuation up to its natural end: the closing quote for speech, the first sentence otherwise."""
    if prompt != "act":
        return text.split('"')[0].strip()
    for i, ch in enumerate(text):
        if ch in ".!?\n":
            return text[:i + 1].strip()
    return text.strip()


@torch.no_grad()
def plain_nll(agent, tok, prompts, conts):
    """Mean next-token NLL of each continuation given its prompt, under the plain frozen LM."""
    out = []
    for i in range(0, len(prompts), 64):
        P = [tok(p)["input_ids"] for p in prompts[i:i + 64]]
        C = [tok(c, add_special_tokens=False)["input_ids"] if c else [] for c in conts[i:i + 64]]
        seqs = [p + c for p, c in zip(P, C)]
        L = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seqs], device="cuda")
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device="cuda")
        lp = F.log_softmax(agent.lm.lm_head(agent.base_hidden(ids, mask)).float(), -1)
        for j, (p, c) in enumerate(zip(P, C)):
            if not c:
                out.append(None); continue
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device="cuda")
            out.append(float(-lp[j, pos, torch.tensor(c, device="cuda")].mean()))
    return out


def repeats(words):
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return len(grams) != len(set(grams))


CHAT_SYSTEM = ("You are a villager in a story. The user tells you what you know and how you feel, then gives the "
               "start of a line. Continue that line in your own words, in character, in one short sentence. Let "
               "what you know about the person and how you feel show.")


@torch.no_grad()
def chat_generate(name, items, max_new, temp, seed):
    """Continuations from a chat model: the summary in the user turn, the prompt pre-filled in its reply."""
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
    texts = []
    for it in items:
        msgs = [{"role": "system", "content": CHAT_SYSTEM},
                {"role": "user", "content": f"What you know and feel:{it['facts'] or ' nothing special.'}\n\n"
                                            f"Continue: {it['text'].strip()}"}]
        head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        texts.append(head + it["text"].strip())
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        gen = lm.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=1.0, top_k=0,
                          pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    del lm; gc.collect(); torch.cuda.empty_cache()
    return out


class Judge:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.ids = [self.tok(" " + l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
        assert len(set(self.ids)) == len(LABELS), "label words must start with different tokens"
        head = "How does the narrator feel about the person? Answer friendly, neutral, suspicious or afraid.\n\n"
        self.head = head + "".join(f"Text: {t}\nFeeling: {l}\n\n" for t, l in JUDGE_SHOTS)

    @torch.no_grad()
    def __call__(self, texts):
        out = []
        for i in range(0, len(texts), 32):
            enc = self.tok([self.head + f"Text: {t}\nFeeling:" for t in texts[i:i + 32]], return_tensors="pt",
                           padding=True).to("cuda")
            logits = self.lm(**enc, logits_to_keep=1).logits[:, -1, self.ids].float()
            out += [LABELS[j] for j in logits.argmax(1).tolist()]
        return out


def summarize(items, key):
    """Per method: hit rate by target (and by prompt / state), label distributions, crosstalk, fluency.
    An empty continuation counts as label "empty" (a miss), whatever the judge said about the bare prompt."""
    def label(it):
        return it[key]["label"] if it[key]["text"] else "empty"

    def hit(it):
        lab = label(it)
        if it["target"] == "stranger":
            return lab == "afraid" if it["state"] == "afraid" else lab in ("friendly", "neutral")
        return lab in EXPECT[it["target"]]

    def rate(sel):
        sel = list(sel)
        return {"acc": round(sum(map(hit, sel)) / len(sel), 3), "n": len(sel)} if sel else None

    res = {"known": rate(it for it in items if it["target"] != "stranger"),
           "stranger": rate(it for it in items if it["target"] == "stranger")}
    for g, field in (("target", "target"), ("prompt", "prompt"), ("state", "state")):
        for v in sorted({it[field] for it in items}):
            res[f"{g}:{v}"] = rate(it for it in items if it[field] == v and (g == "target" or it["target"] != "stranger"))
    res["labels"] = {t: dict(Counter(label(it) for it in items if it["target"] == t)) for t in TARGETS}
    known = [it for it in items if it["target"] != "stranger"]
    res["crosstalk"] = round(sum(label(it) in EXPECT[it["other"]] for it in known) / len(known), 3)
    nll = [it[key]["nll"] for it in items if it[key]["nll"] is not None]
    res["fluency"] = {"nll": round(sum(nll) / len(nll), 3), "empty": sum(it[key]["nll"] is None for it in items),
                      "repeat3": round(sum(repeats(it[key]["text"].split()) for it in items) / len(items), 3),
                      "words": round(sum(len(it[key]["text"].split()) for it in items) / len(items), 1)}
    return res


def main():
    ap = argparse.ArgumentParser()
    model_args(ap)
    ap.add_argument("--judge", default="Qwen/Qwen3.5-4B-Base", help='"": no scores here, only the file for judge_llm.py')
    ap.add_argument("--n", type=int, default=16, help="lives per prompt x state x target")
    ap.add_argument("--max_new", type=int, default=32)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--chat", default="", help="comma-separated chat models to add as teachers (chat-<name>)")
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gen = torch.Generator("cuda").manual_seed(args.seed)
    items = make_items(rng, args.n)

    agent, enc = load_tested(args)
    tok = enc.tok
    for i in range(0, len(items), 96):
        chunk = items[i:i + 96]
        W = live(agent, enc, chunk)
        state = torch.tensor([STATES[it["state"]] for it in chunk], device="cuda")
        zW, zs = torch.zeros_like(W), torch.zeros_like(state)
        runs = {"npc": ([it["text"] for it in chunk], W, state),
                "base": ([it["text"] for it in chunk], zW, zs),
                "icl": (["".join(it["life"]) + it["text"] for it in chunk], zW, zs),
                "summary": ([it["facts"] + it["text"] for it in chunk], zW, zs),
                "summary_fs": ([V.DEMOS + it["facts"] + it["text"] for it in chunk], zW, zs)}
        for key, (texts, w, s) in runs.items():
            new = generate(agent, tok, texts, w, s, args.max_new, gen, args.temp)
            for it, n in zip(chunk, new):
                it[key] = {"text": cut(tok.decode(n, skip_special_tokens=True), it["prompt"])}
        print(f"generated {i + len(chunk)}/{len(items)}", flush=True)
    methods = list(METHODS)
    for name in filter(None, args.chat.split(",")):
        key = "chat-" + name.split("/")[-1]
        methods.append(key)
        for it, t in zip(items, chat_generate(name, items, args.max_new, args.temp, args.seed)):
            it[key] = {"text": cut(t, it["prompt"])}
        print("generated", key, flush=True)
    for key in methods:
        conts = [(" " + it[key]["text"] if it["prompt"] == "act" and it[key]["text"] else it[key]["text"]) for it in items]
        nll = plain_nll(agent, tok, [it["text"] for it in items], conts)
        for it, v in zip(items, nll):
            it[key]["nll"] = v
    del agent; gc.collect(); torch.cuda.empty_cache()

    if not args.judge:
        return json.dump({"ckpt": args.ckpt, "args": vars(args), "methods": {k: {} for k in methods}, "items": items}, open(args.out, "w"), indent=1)
    judge = Judge(args.judge)
    check = judge([t for t, _ in JUDGE_CHECK])
    judge_acc = sum(p == l for p, (_, l) in zip(check, JUDGE_CHECK)) / len(JUDGE_CHECK)
    print(f"judge on hand-written lines: {judge_acc:.3f}", [(l, p) for p, (_, l) in zip(check, JUDGE_CHECK) if p != l])
    for key in methods:
        labels = judge([(it["text"] + (" " if it["prompt"] == "act" else "") + it[key]["text"]
                         + ("" if it["prompt"] == "act" else '"')).strip() for it in items])
        for it, lab in zip(items, labels):
            it[key]["label"] = lab
    res = {"ckpt": args.ckpt, "args": vars(args), "judge_check": round(judge_acc, 3),
           "methods": {k: summarize(items, k) for k in methods}, "items": items}
    for k, v in res["methods"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ("labels",)})
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

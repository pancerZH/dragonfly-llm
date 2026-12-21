"""Context distillation for open text: the NPC with nothing in context should write like the plain LM
that reads, in plain words, what the NPC knows and feels (village.summary_text).

After a training life, one probe per life: a person it knows (or a stranger) and a drive state are
chosen, the teacher (frozen LM, W = 0, s = 0) reads `summary + prompt` and samples a continuation, and
the student (the same LM with the life's W and the drives) reads `prompt + continuation`. The loss is
KL(teacher || student) over the whole vocabulary at every continuation position; its gradient reaches
the write heads through the life (BPTT) and M_phys through the drives.

Sequence-level (seq_distill_loss): a teacher with another vocabulary (teacher_llm.py, a big chat model)
wrote one continuation per probe of a fixed pool of training lives; the student learns its words by
cross-entropy.

The prompts here are training prompts; open_gen.py keeps its own three as held-out tasks.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from dragonfly.npc import village as V

PROMPTS = [  # {n}: the person. Never the open_gen.py prompts ("walks up to you", "A traveler asks what you think of")
    " {n} is coming toward you. You", " {n} knocks on your door. You", " You run into {n} on the road. You",
    " {n} sits down next to you. You", " At the well you meet {n}. You", " {n} hurries over to you. You",
    ' {n} stops in front of you. You say: "', ' {n} calls your name. You say: "', ' {n} comes to your table. You say: "',
    ' Your neighbour asks about {n}. You say: "', ' Someone mentions {n} at the tavern. You say: "',
    ' The innkeeper asks if you know {n}. You say: "', " You think about {n}. You feel",
    " When you hear the name {n}, you", " You tell your friend about {n}. You say that",
]


def probe(rng, life, stranger=0.25):
    """(summary, prompt, state) for the end of a life: the people it knows with their latest deed. The
    teacher reads the person asked about last (it confuses two names less); the student's W has no order."""
    known = {}
    for st in life.steps:
        if st.kind == "event":
            known[st.name] = st.tag
    people = list(known.items())
    rng.shuffle(people)
    if people and rng.random() >= stranger:
        n = rng.choice(people)[0]
        people.sort(key=lambda p: p[0] == n)  # the person asked about is said last, next to the prompt
    else:
        seen = {st.name for st in life.steps if st.name}
        n = rng.choice([x for x in V.TRAIN_NAMES if x not in seen])
    s = V.train_state(rng)
    return V.summary_text(people, s), rng.choice(PROMPTS).format(n=n), s


def _pad(rows, pad):
    L = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (L - len(r)) for r in rows], device="cuda")
    mask = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device="cuda")
    return ids, mask


@torch.no_grad()
def teacher(agent, tok, pre, S, P, n_new, temp):
    """Sample n_new tokens from the plain LM after summary + prompt; return them and the teacher's
    log-probs at the positions predicting them (B, n_new, vocab)."""
    rows = [pre + s + p for s, p in zip(S, P)]
    new = [[] for _ in rows]
    for _ in range(n_new):
        ids, mask = _pad([r + n for r, n in zip(rows, new)], tok.pad_token_id)
        last = mask.sum(1) - 1
        h = agent.base_hidden(ids, mask)[torch.arange(len(rows), device="cuda"), last]
        nxt = torch.multinomial(F.softmax(agent.lm.lm_head(h).float() / temp, -1), 1)[:, 0].tolist()
        for n, x in zip(new, nxt):
            n.append(x)
    ids, mask = _pad([r + n for r, n in zip(rows, new)], tok.pad_token_id)
    pos = torch.tensor([[len(r) - 1 + j for j in range(n_new)] for r in rows], device="cuda")
    h = agent.base_hidden(ids, mask)[torch.arange(len(rows), device="cuda")[:, None], pos]
    return new, F.log_softmax(agent.lm.lm_head(h).float(), -1)


def distill_loss(agent, tok, rng, lives, W, n_new=24, temp=1.0):
    """KL(teacher || student) at the continuation positions, one probe per life, W the lives' memory."""
    probes = [probe(rng, life) for life in lives]
    pre = tok("")["input_ids"]  # BOS where the tokenizer adds one
    S = [tok(s, add_special_tokens=False)["input_ids"] for s, _, _ in probes]
    P = [tok(p, add_special_tokens=False)["input_ids"] for _, p, _ in probes]
    new, t_lp = teacher(agent, tok, pre, S, P, n_new, temp)
    rows = [pre + p + n for p, n in zip(P, new)]
    ids, mask = _pad(rows, tok.pad_token_id)
    state = torch.tensor([s for _, _, s in probes], device="cuda", dtype=torch.float)
    last = mask.sum(1) - 1
    h = agent.step(ids, mask, last, ids[:, :1], state, W, write=False, return_hidden=True)[3]
    pos = torch.tensor([[len(pre) + len(p) - 1 + j for j in range(n_new)] for p in P], device="cuda")
    s_lp = F.log_softmax(agent.lm.lm_head(h[torch.arange(len(rows), device="cuda")[:, None], pos]).float(), -1)
    return (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean()


def seq_distill_loss(agent, tok, items, W):
    """Cross-entropy of a teacher's own words: the student (the lives' memory W, the probe's drives, nothing
    in context) reads prompt + continuation. items: (prompt, continuation, state) per life."""
    pre = tok("")["input_ids"]
    P = [tok(p, add_special_tokens=False)["input_ids"] for p, _, _ in items]
    C = [tok(c, add_special_tokens=False)["input_ids"] for _, c, _ in items]
    ids, mask = _pad([pre + p + c for p, c in zip(P, C)], tok.pad_token_id)
    state = torch.tensor([s for _, _, s in items], device="cuda", dtype=torch.float)
    h = agent.step(ids, mask, mask.sum(1) - 1, ids[:, :1], state, W, write=False, return_hidden=True)[3]
    rows = [i for i, c in enumerate(C) for _ in c]
    pos = [len(pre) + len(p) - 1 + j for p, c in zip(P, C) for j in range(len(c))]
    tgt = torch.tensor([x for c in C for x in c], device="cuda")
    return F.cross_entropy(agent.lm.lm_head(h[rows, pos]).float(), tgt)

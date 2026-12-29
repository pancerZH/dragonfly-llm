"""Decisions asked in the base's chat format (cfg.chat): the instruction the teacher had, whom the NPC is with, what happens,
the options. Qwen3.5-2B gets situations right this way that it gets wrong as bare text (docs/math-model-checks.md 11.2).

What an NPC remembers is added at the names, its drives on every token after the fixed start. That start holds neither, so it is
read once and its cache is used for every question. An option is scored by its first token, in both orders of the options.
"""

from __future__ import annotations

import copy

import torch

from dragonfly.npc.opinions import SYSTEM

LEAD = "What the villager knows: You know"


class Chat:
    def __init__(self, agent, tok):
        self.agent, self.tok = agent, tok
        start = self.split("x", "x", "ab")[0]
        with torch.no_grad():
            x0, extra = agent.embed(torch.tensor([self.ids(start)], device=agent.v_concept.device))
            self.past = agent.body(inputs_embeds=x0, use_cache=True, **extra).cache
        self.n_start = x0.size(1)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def split(self, person, now, options):
        """The prompt, cut behind its fixed start."""
        now = now.strip().removesuffix("You").strip()  # bare text ends in the "You" that the base goes on from
        user = f"{LEAD} {person}.\nWhat happens now: {now}\nOptions: {' / '.join(options)}"
        text = self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        cut = text.index(LEAD) + len(LEAD)
        return text[:cut], text[cut:]

    def first(self, options):
        """The token each option is scored by."""
        first = [self.ids(o)[0] for o in options]
        if len(set(first)) < len(first):
            raise ValueError(f"options must begin with different tokens: {list(options)}")
        return first

    @torch.no_grad()
    def ask(self, items, W, state):
        """items: (person, what happens, options) for each row of W and state -> [{option: probability}]"""
        orders = [(p, now, o) for p, now, options in items for o in (sorted(options), sorted(options, reverse=True))]
        z = self.score(orders, W.repeat_interleave(2, 0), state.repeat_interleave(2, 0))
        out = []
        for i, (_, _, options) in enumerate(items):
            one, two = (dict(zip(orders[j][2], z[j][: len(options)].log_softmax(-1).tolist())) for j in (2 * i, 2 * i + 1))
            p = torch.tensor([(one[o] + two[o]) / 2 for o in options]).softmax(-1).tolist()
            out.append(dict(zip(options, p)))
        return out

    def score(self, rows, W, state):
        """Logits (row, option) of each option's first token, in the order given."""
        a, dev = self.agent, W.device
        ids = [self.ids(self.split(*r)[1]) for r in rows]
        n, T = torch.tensor([len(i) for i in ids], device=dev), max(map(len, ids))
        ids = torch.tensor([i + [self.tok.pad_token_id] * (T - len(i)) for i in ids], device=dev)
        mask = (torch.arange(self.n_start + T, device=dev) < self.n_start + n[:, None]).long()
        past = copy.deepcopy(self.past)  # a pass writes into it
        past.reorder_cache(torch.zeros(len(rows), dtype=torch.long, device=dev))  # row 0 for everyone
        x0, extra = a.embed(ids)
        x, u, _ = a.read_input(ids, x0, W)
        a._ctx = {"write": False, "state": state, "W": W, "u": u}
        try:
            h = a.body(inputs_embeds=x, attention_mask=mask, cache=past, use_cache=True, **extra).last_hidden_state
        finally:
            a._ctx = None
        first = [self.first(r[2]) for r in rows]
        K = max(map(len, first))
        head = a.lm.get_output_embeddings().weight[torch.tensor([f + f[:1] * (K - len(f)) for f in first], device=dev)]
        return torch.einsum("bd,bkd->bk", h[torch.arange(len(rows), device=dev), n - 1].float(), head.float())

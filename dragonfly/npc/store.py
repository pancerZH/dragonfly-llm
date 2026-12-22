"""The exact store: what an NPC keeps about a person, and how one more sentence changes it (docs/math-model.md 3.7).

A person's impression r is a few numbers with a fixed meaning, kept under the person's key u (r = u^T W):

    own[kind, cheat, violent]     what they did to the NPC
    second[kind, cheat, violent]  what it heard about them or saw them do to others
    free[...]                     left to training

A sentence is first read: whose name it is about, where it comes from (own / heard / seen) and what it was (kind / cheat /
violent / nothing). The likeliest type counts, not a mixture: errors of a mixture pile up over a history. Then

    r <- r - forget * r + add,     add = 1 in the slot of that type (heard: `heard`)
    a deed to the NPC      forget = 1 - keep  in every slot
    heard or seen          forget = 1 - keep  in `second` and `free` only: a rumour never fades a deed
    nothing                r stays

With keep = village.LABEL_DECAY this is the village's stance rule to the last digit, for any history. How much violence or
a rumour weighs against the rest is not decided here but in the read: sizes near 1 stay clear of the noise a crowd leaves.
A sentence is written in full or not at all, so small talk taken for a deed costs as much as a deed: `caution` is the
lead (in logits) that some kind needs over "nothing" before anything is written.
`keep`, `heard` and `caution` are plain numbers, to be set by whoever runs the NPCs.

With `update = "table"` the formula is learned instead (docs/math-model.md 6): what a sentence of each of the nine types
(source x kind) adds to every number and how much of it stays is a trained table. It starts with every type halving
everything, rumours included, so nothing of the rule is given but the slots.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCES = ("own", "heard", "seen")
KINDS = ("kind", "cheat", "violent")  # village.KINDS; the fourth answer is "nothing"
NOTHING = len(KINDS)
SLOTS = 2 * len(KINDS)


def record_type(record):
    """(source, kind) of a village record: "cheat", "~kind" (heard), "^violent" (seen), "" (nothing)."""
    if not record:
        return 0, NOTHING
    return "~^".find(record[0]) + 1, KINDS.index(record.lstrip("~^"))


class ExactWriteHead(nn.Module):
    def __init__(self, d_model: int, concept_dim: int, rank: int = 64, keep: float = 0.5, heard: float = 5 / 7,
                 skip: int = 0, caution: float = 2.0, update: str = "fixed"):
        super().__init__()
        assert concept_dim >= SLOTS
        self.d_model, self.rank, self.keep, self.heard = d_model, rank, keep, heard
        self.caution = caution
        self.skip = skip  # tokens at the front that are no words (the start token)
        self.gate_tok = nn.Linear(d_model, 1, bias=False)  # whose name: a word on its own, and what the sentence points at
        self.point_q = nn.Linear(d_model, rank)
        self.point_k = nn.Linear(d_model, rank, bias=False)
        self.pool = nn.Linear(d_model, 1, bias=False)
        self.source = nn.Linear(2 * d_model, len(SOURCES))
        self.kind = nn.Linear(2 * d_model, len(KINDS) + 1)
        self.free = nn.Linear(2 * d_model, concept_dim - SLOTS)
        assert update in ("fixed", "table")
        self.update = update
        if update == "table":
            slot = torch.arange(len(KINDS)).repeat(len(SOURCES)) + len(KINDS) * (torch.arange(9) >= len(KINDS))
            self.table_add = nn.Parameter(F.one_hot(slot, concept_dim).float())  # (source x kind, numbers kept)
            self.table_keep = nn.Parameter(torch.full((9, concept_dim), keep).logit())
        nn.init.normal_(self.point_q.weight, std=d_model**-0.5)
        for p in (self.gate_tok.weight, self.point_k.weight, self.pool.weight, self.point_q.bias):
            nn.init.zeros_(p)
        for lin in (self.source, self.kind, self.free):
            nn.init.normal_(lin.weight, std=0.002)
            nn.init.zeros_(lin.bias)

    def read(self, h, mask, last_idx):
        """What the sentence says: logits of whose name per token (B, T), of the source and of the kind, and the free part."""
        hf = F.rms_norm(h.float(), (self.d_model,))
        h_last = hf[torch.arange(len(hf), device=hf.device), last_idx]
        words = mask.bool() & (torch.arange(mask.size(1), device=mask.device) >= self.skip)
        att = self.pool(hf).squeeze(-1).masked_fill(~words, -1e4).softmax(1)
        x = torch.cat([h_last, torch.einsum("bt,btd->bd", att, hf)], -1)
        who = self.gate_tok(hf).squeeze(-1) + torch.einsum("btr,br->bt", self.point_k(hf), self.point_q(h_last)) / self.rank
        free = self.free(x)
        free = free * torch.rsqrt(1.0 + free.square().sum(-1, keepdim=True))
        return who.masked_fill(~words, -1e4), self.source(x), self.kind(x), free

    def change(self, source, kind, free):
        """What one sentence adds and how much of the old it takes away, per number kept: (B, k) each."""
        second, some = source > 0, kind < NOTHING
        if self.update == "table":
            c = source * len(KINDS) + kind.clamp_max(NOTHING - 1)
            add = self.table_add[c] + F.pad(free, (SLOTS, 0))
            return add * some[:, None], torch.sigmoid(-self.table_keep[c]) * some[:, None]
        slot = kind.clamp_max(NOTHING - 1) + len(KINDS) * second
        size = torch.where(source == SOURCES.index("heard"), self.heard, 1.0)
        add = torch.cat([F.one_hot(slot, SLOTS) * size[:, None], free], -1)
        forget = torch.full_like(add, 1.0 - self.keep)
        forget[:, : len(KINDS)] *= (~second)[:, None]
        return add * some[:, None], forget * some[:, None]

    def write(self, h, u, mask, last_idx, W, record=None):
        """New W, what each token got of the write (the name: 1), and the logits (who, source, kind). `record` (B, 2):
        the true (source, kind), used instead of the read ones (training)."""
        who, source, kind, free = self.read(h, mask, last_idx)
        if record is None:
            s, k = source.argmax(-1), kind[:, :NOTHING].argmax(-1)
            k = torch.where(kind[:, :NOTHING].amax(-1) > kind[:, NOTHING] + self.caution, k, NOTHING)
        else:
            s, k = record.unbind(-1)
        add, forget = self.change(s, k, free)
        g = self.shares(who, mask, k)
        return W + self.delta(u, g, add, forget, W), g, (who, source, kind)

    @staticmethod
    def shares(who, mask, kind):
        return (who - who.amax(1, keepdim=True)).exp() * mask * (kind < NOTHING)[:, None]

    @staticmethod
    def once(u, g):
        """A word that stands several times in the sentence, or in several pieces, is written once: where it got the most."""
        same = torch.bmm(u, u.transpose(1, 2)) > 0.9
        top = g >= (g[:, None] * same).amax(2)
        return g * (top & ~(same & top[:, None]).tril(-1).any(2))

    @classmethod
    def delta(cls, u, g, add, forget, W):
        return torch.bmm(u.transpose(1, 2), cls.once(u, g)[..., None] * (add[:, None] - forget[:, None] * torch.bmm(u, W)))

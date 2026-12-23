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

With `update = "table"` how long things are kept is learned instead (docs/math-model.md 6). The six slots stay and come in
`copies`, each with its own pace. Trained are, per copy, what a sentence of each source leaves of `own` and of `second`, and
the size of hearsay next to something seen. At the start no source is special: all leave START[copy] of everything. The size
of a write is not trained, as the read divides it out, and the kinds share their keeps: the gradient that comes back through
the LM is noisy, and a table with a number for everything lost its slots in it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCES = ("own", "heard", "seen")
KINDS = ("kind", "cheat", "violent")  # village.KINDS; the fourth answer is "nothing"
NOTHING = len(KINDS)
SLOTS = 2 * len(KINDS)
START = {1: (0.5,), 2: (0.5, 0.9), 3: (0.3, 0.7, 0.95)}  # what the copies keep before training


def record_type(record):
    """(source, kind) of a village record: "cheat", "~kind" (heard), "^violent" (seen), "" (nothing)."""
    if not record:
        return 0, NOTHING
    return "~^".find(record[0]) + 1, KINDS.index(record.lstrip("~^"))


class ExactWriteHead(nn.Module):
    def __init__(self, d_model: int, concept_dim: int, rank: int = 64, keep: float = 0.5, heard: float = 5 / 7,
                 skip: int = 0, caution: float = 2.0, update: str = "fixed", copies: int = 1):
        super().__init__()
        assert concept_dim >= SLOTS * copies and (copies == 1 or update == "table")
        self.d_model, self.rank, self.keep, self.heard = d_model, rank, keep, heard
        self.caution = caution
        self.skip = skip  # tokens at the front that are no words (the start token)
        self.gate_tok = nn.Linear(d_model, 1, bias=False)  # whose name: a word on its own, and what the sentence points at
        self.point_q = nn.Linear(d_model, rank)
        self.point_k = nn.Linear(d_model, rank, bias=False)
        self.pool = nn.Linear(d_model, 1, bias=False)
        self.source = nn.Linear(2 * d_model, len(SOURCES))
        self.kind = nn.Linear(2 * d_model, len(KINDS) + 1)
        self.free = nn.Linear(2 * d_model, concept_dim - SLOTS * copies)
        assert update in ("fixed", "table")
        self.update, self.copies = update, copies
        if update == "table":
            start = torch.tensor(START[copies]).logit()
            self.table_keep = nn.Parameter(start[:, None].repeat(len(SOURCES), 1, 2))  # (source, copy, own | second), logits
            self.table_heard = nn.Parameter(torch.zeros(copies))  # log size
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
        slot = kind.clamp_max(NOTHING - 1) + len(KINDS) * second
        if self.update == "table":
            size = torch.where((source == SOURCES.index("heard"))[:, None], self.table_heard.exp(), 1.0)  # (B, copies)
            add = torch.cat([(F.one_hot(slot, SLOTS)[:, None] * size[..., None]).flatten(1), free], -1)
            forget = torch.sigmoid(-self.table_keep[source]).repeat_interleave(len(KINDS), -1).flatten(1)
            forget = F.pad(forget, (0, free.size(1)), value=1.0 - self.keep)
            return add * some[:, None], forget * some[:, None]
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

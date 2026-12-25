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
of a write is not trained, as the read divides it out, and the kinds share their keeps: a table with a number for
everything lost its slots in training.

The free numbers are what a sentence says beyond its type, as training wants it (concepts.py: that you owe them something). Each may
have its own pace (`free_keep`). With `free_bits` a sentence sets each to 1 or lets it fade, for the same reason that its likeliest type
counts: ordinary sentences leave nothing that piles up. Such a number tells how long ago the last sentence of its sort was, not how many
there were, and stays between 0 and 1 however much happens. fit_free.py finds what they stand for.

With `update = "marks"` nothing about a deed is defined at all: no kinds, no sources, no slots (docs/math-model.md 6.8). A sentence sets some of
n marks, 0 or 1 each, and what they stand for is learned from answers alone (fit_marks.py). Each mark is kept twice, as a number that counts
(a new one adds 1, `keep` of the old stays) and as a free bit above. A sentence that sets no mark changes nothing; that is all small talk is.
A misread sentence soon leaves the count but stays long in the bit, so the bit can ask for more: it is set only by a mark at least `sure` probable.

With `look` a sentence is also weighed by what is known of the person: being hurt by a friend can count for more than being hurt
by a cheat. The size of the write is multiplied by exp(LOOK * tanh(net(r))), between 1/4 and 4 and 1 before training, so
impressions stay bounded and a wrong one still fades. Only the store looks, at one person's numbers and after the sentence has
been read: the base reads every sentence without memory (3.4).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCES = ("own", "heard", "seen")
KINDS = ("kind", "cheat", "violent")  # village.KINDS; the fourth answer is "nothing"
NOTHING = len(KINDS)
SLOTS = 2 * len(KINDS)
LOOK = math.log(4)  # how far the sight of a person can scale a write, up or down
START = {1: (0.5,), 2: (0.5, 0.9), 3: (0.3, 0.7, 0.95)}  # what the copies keep before training


def record_type(record):
    """(source, kind) of a village record: "cheat", "~kind" (heard), "^violent" (seen), "" (nothing)."""
    if not record:
        return 0, NOTHING
    return "~^".find(record[0]) + 1, KINDS.index(record.lstrip("~^"))


class ExactWriteHead(nn.Module):
    def __init__(self, d_model: int, concept_dim: int, rank: int = 64, keep: float = 0.5, heard: float = 5 / 7,
                 skip: int = 0, caution: float = 2.0, update: str = "fixed", copies: int = 1,
                 look: int = 0, look_noise: float = 0.0,
                 free_keep: tuple = (), free_bits: bool = False, sure: float = 0.5):
        super().__init__()
        marks = update == "marks"
        assert concept_dim >= SLOTS * copies and (copies == 1 or update == "table" or marks) and marks == (copies == 0)
        self.d_model, self.rank, self.keep, self.heard = d_model, rank, keep, heard
        self.caution = caution
        self.skip = skip  # tokens at the front that are no words (the start token)
        self.gate_tok = nn.Linear(d_model, 1, bias=False)  # whose name: a word on its own, and what the sentence points at
        self.point_q = nn.Linear(d_model, rank)
        self.point_k = nn.Linear(d_model, rank, bias=False)
        self.pool = nn.Linear(d_model, 1, bias=False)
        if not marks:
            self.source = nn.Linear(2 * d_model, len(SOURCES))
            self.kind = nn.Linear(2 * d_model, len(KINDS) + 1)
        n_free = concept_dim // 2 if marks else concept_dim - SLOTS * copies
        self.free = nn.Linear(2 * d_model, n_free)
        assert len(free_keep) in (0, n_free)
        self.free_keep = free_keep or (keep,) * n_free
        self.free_bits = free_bits or marks
        assert sure == 0.5 or marks and 0.5 < sure < 1
        self.sure = math.log(sure / (1 - sure))  # as a logit
        assert update in ("fixed", "table", "marks") and not (look and update != "table")
        self.update, self.copies = update, copies
        self.look, self.look_noise = look, look_noise  # width of the net (0: off); training: noise on the numbers it sees
        if update == "table":
            start = torch.tensor(START[copies]).logit()
            self.table_keep = nn.Parameter(start[:, None].repeat(len(SOURCES), 1, 2))  # (source, copy, own | second), logits
            self.table_heard = nn.Parameter(torch.zeros(copies))  # log size
        if look:
            self.table_look = nn.Linear(SLOTS * copies, look)
            self.table_gain = nn.Parameter(torch.zeros(len(SOURCES), len(KINDS), look))
        nn.init.normal_(self.point_q.weight, std=d_model**-0.5)
        for p in (self.gate_tok.weight, self.point_k.weight, self.pool.weight, self.point_q.bias):
            nn.init.zeros_(p)
        for lin in (self.free,) if marks else (self.source, self.kind, self.free):
            nn.init.normal_(lin.weight, std=0.002)
            nn.init.zeros_(lin.bias)

    def read(self, h, mask, last_idx):
        """What the sentence says: logits of whose name per token (B, T), of the source and of the kind (None with marks alone), and the
        free part."""
        hf = F.rms_norm(h.float(), (self.d_model,))
        h_last = hf[torch.arange(len(hf), device=hf.device), last_idx]
        words = mask.bool() & (torch.arange(mask.size(1), device=mask.device) >= self.skip)
        att = self.pool(hf).squeeze(-1).masked_fill(~words, -1e4).softmax(1)
        x = torch.cat([h_last, torch.einsum("bt,btd->bd", att, hf)], -1)
        who = self.gate_tok(hf).squeeze(-1) + torch.einsum("btr,br->bt", self.point_k(hf), self.point_q(h_last)) / self.rank
        free = self.free(x)
        free = ((free > 0).float() + (free > self.sure).float()) / 2 if self.free_bits else free * torch.rsqrt(1.0 + free.square().sum(-1, keepdim=True))
        who = who.masked_fill(~words, -1e4)
        return (who, None, None, free) if self.update == "marks" else (who, self.source(x), self.kind(x), free)

    def told(self, record, free):
        """(source, kind) of sentences known to be `record` (B, 2). With marks alone there is only something or nothing, as they say."""
        if self.update != "marks":
            return record.unbind(-1)
        some = free.any(-1)
        return torch.zeros_like(some, dtype=torch.long), torch.where(some, 0, NOTHING)

    def change(self, source, kind, free, r):
        """How one sentence of this type changes the numbers kept, r (B, n, k) -> (B, n, k)."""
        add, forget = self.types(source, kind, free)
        add = add[:, None]
        if self.look:
            add = add * self.gain(source, kind, r)
        return add - forget[:, None] * r

    def gain(self, source, kind, r):
        """How much more or less a sentence of this type counts for someone of whom r is known: (B, n, 1)."""
        r = r[..., : SLOTS * self.copies]
        if self.training and self.look_noise:
            r = r + self.look_noise * torch.randn_like(r)
        out = self.table_gain[source, kind.clamp_max(NOTHING - 1)]
        return (LOOK * torch.tanh(torch.einsum("bnh,bh->bn", F.gelu(self.table_look(r)), out))).exp()[..., None]

    def types(self, source, kind, free):
        """What one sentence adds and how much of the old it takes away, per number kept: (B, k) each."""
        if self.update == "marks":
            some, sure = free.ceil(), free.floor()  # 1/2: set, but not surely
            forget = torch.cat([torch.full_like(free, 1.0 - self.keep), self.free_forget(sure)], -1)
            return torch.cat([some, sure], -1), forget * free.any(-1, keepdim=True)
        second, some = source > 0, kind < NOTHING
        slot = kind.clamp_max(NOTHING - 1) + len(KINDS) * second
        if self.update == "table":
            size = torch.where((source == SOURCES.index("heard"))[:, None], self.table_heard.exp(), 1.0)  # (B, copies)
            add = torch.cat([(F.one_hot(slot, SLOTS)[:, None] * size[..., None]).flatten(1), free], -1)
            forget = torch.sigmoid(-self.table_keep[source]).repeat_interleave(len(KINDS), -1).flatten(1)
            forget = torch.cat([forget, self.free_forget(free)], -1)
            return add * some[:, None], forget * some[:, None]
        size = torch.where(source == SOURCES.index("heard"), self.heard, 1.0)
        add = torch.cat([F.one_hot(slot, SLOTS) * size[:, None], free], -1)
        forget = torch.full_like(add, 1.0 - self.keep)
        forget[:, : len(KINDS)] *= (~second)[:, None]
        forget[:, SLOTS:] = self.free_forget(free)
        return add * some[:, None], forget * some[:, None]

    def free_forget(self, free):
        keep = torch.tensor(self.free_keep[: free.size(1)], device=free.device).expand_as(free)
        return 1.0 - keep * (1.0 - free) if self.free_bits else 1.0 - keep

    def write(self, h, u, mask, last_idx, W, record=None):
        """New W, what each token got of the write (the name: 1), and the logits (who, source, kind). `record` (B, 2):
        the true (source, kind), used instead of the read ones (training)."""
        who, source, kind, free = self.read(h, mask, last_idx)
        if record is not None or self.update == "marks":
            s, k = self.told(record, free)
        else:
            s, k = source.argmax(-1), kind[:, :NOTHING].argmax(-1)
            k = torch.where(kind[:, :NOTHING].amax(-1) > kind[:, NOTHING] + self.caution, k, NOTHING)
        g = self.shares(who, mask, k)
        return W + self.delta(u, g, s, k, free, W), g, (who, source, kind)

    @staticmethod
    def shares(who, mask, kind):
        return (who - who.amax(1, keepdim=True)).exp() * mask * (kind < NOTHING)[:, None]

    @staticmethod
    def once(u, g):
        """A word that stands several times in the sentence, or in several pieces, is written once: where it got the most."""
        same = torch.bmm(u, u.transpose(1, 2)) > 0.9
        top = g >= (g[:, None] * same).amax(2)
        return g * (top & ~(same & top[:, None]).tril(-1).any(2))

    def delta(self, u, g, source, kind, free, W):
        """The change of W: the words' own rows move by `change`, as far as the sentence is about them."""
        return torch.bmm(u.transpose(1, 2), self.once(u, g)[..., None] * self.change(source, kind, free, torch.bmm(u, W)))

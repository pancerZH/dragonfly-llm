"""Game-facing runtime: many NPCs sharing one frozen base. An NPC is only its memory W (256 KB for the
milestone 1 models) and its drives; the base and the trained heads are shared, so adding an NPC costs no weights.

    pool = NPCPool.load("ckpt/npc-....pt")
    pool.know(["Sam", "Otto", "Otto Baker"])                           # who can be remembered; more can come at any time
    pool.add("mira")
    pool.observe({"mira": " Sam stole your purse at the market."})   # one event each, any number of NPCs
    pool.set_drives("mira", hunger=0.8)
    pool.choose({"mira": (" Sam walks up to you. You", [" greet", " avoid", " flee"])})
    pool.say("mira", ' Sam walks up to you. You say: "')
    pool.save("village-state.pt")                                      # memories, names and drives, not the model

Options are single tokens of the base's vocabulary (with their leading space); `option_ok` checks one. A model that is asked in
the base's chat format (cfg.chat) takes any words that begin with different tokens, and needs a name it knows of in the situation.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from dragonfly.npc.chat import Chat
from dragonfly.npc.model import NPCAgent

DRIVES = ("hunger", "fatigue", "fear")  # village.H, F, A; each in [-1, 1], 0 = at rest


class NPCPool:
    def __init__(self, agent: NPCAgent, tok):
        self.agent, self.tok = agent, tok
        self.dev = agent.v_concept.device
        self.W: dict = {}
        self.drives: dict = {}
        self.people: list = []
        self.chat = Chat(agent, tok) if agent.cfg.chat else None

    @classmethod
    def load(cls, ckpt, device="cuda"):
        from dragonfly.npc.train import make_tokenizer

        agent, _ = NPCAgent.load(ckpt, device)
        return cls(agent, make_tokenizer(agent.cfg))

    # -- the cast ------------------------------------------------------------------------------------------
    def know(self, names):
        """The characters there are, by every name they go by: each name gets a place of its own in the memories, any other word
        none. Without a list every word has a random code, and many people blur into each other. Call it before they live."""
        self.agent.know_names(names)
        self.people = list(dict.fromkeys([*self.people, *names]))

    def add(self, npc):
        self.W[npc] = self.agent.init_W(1, self.dev)[0]
        self.drives[npc] = torch.zeros(self.agent.cfg.state_dim, device=self.dev)

    def remove(self, npc):
        del self.W[npc], self.drives[npc]

    def forget(self, npc, person=None):
        """Empty this NPC's memory, or only what it keeps under one person's name."""
        if person is None:
            self.W[npc] = torch.zeros_like(self.W[npc])
        else:
            u = self.agent.key(torch.tensor(self.tok(" " + person, add_special_tokens=False)["input_ids"], device=self.dev))
            self.W[npc] = self.W[npc] - torch.linalg.pinv(u) @ (u @ self.W[npc])

    def set_drives(self, npc, **levels):
        names = DRIVES[: self.agent.cfg.state_dim]
        for k, v in levels.items():
            if k not in names:
                raise ValueError(f"unknown drive {k!r}; this model has {names}")
            self.drives[npc][names.index(k)] = float(v)

    def save(self, path):
        torch.save({"people": self.people,
                    "names": (self.agent.name_words.cpu(), self.agent.name_pairs.cpu(), self.agent.name_joins.cpu()),  # whose is which row of W
                    "W": {k: v.cpu() for k, v in self.W.items()},
                    "drives": {k: v.cpu() for k, v in self.drives.items()}}, path)

    def restore(self, path):
        blob = torch.load(path, map_location=self.dev)
        self.W, self.drives = blob["W"], blob["drives"]
        self.people = blob.get("people", self.people)
        if "names" in blob:
            self.agent.name_words, self.agent.name_pairs, *joins = blob["names"]
            self.agent.name_joins = joins[0] if joins else self.agent.name_joins[:0]  # older files have none

    # -- life ----------------------------------------------------------------------------------------------
    def _encode(self, npcs, texts):
        # a leading space, as in training: without it some names split into pieces with other keys ("Leo" -> "Le", "o")
        rows = [self.tok(t if t[:1].isspace() else " " + t)["input_ids"] for t in texts]
        L = max(map(len, rows))
        ids = torch.tensor([r + [self.tok.pad_token_id] * (L - len(r)) for r in rows], device=self.dev)
        mask = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device=self.dev)
        W = torch.stack([self.W[n] for n in npcs])
        state = torch.stack([self.drives[n] for n in npcs])
        return ids, mask, mask.sum(1) - 1, W, state

    @torch.no_grad()
    def observe(self, events: dict):
        """Each NPC lives through one sentence: {npc: text}. Its memory is written; nothing is returned."""
        npcs = list(events)
        ids, mask, last, W, state = self._encode(npcs, [events[n] for n in npcs])
        _, W, _ = self.agent.step(ids, mask, last, ids[:, :1], state, W, write=True)
        for n, w in zip(npcs, W):
            self.W[n] = w

    def option_ok(self, option):
        return self.chat is not None or len(self.tok(option, add_special_tokens=False)["input_ids"]) == 1

    @torch.no_grad()
    def choose(self, queries: dict):
        """{npc: (situation, options)} -> {npc: {option: probability}}, from memory and drives; nothing is written."""
        npcs = list(queries)
        if self.chat:
            items = [(self._whom(text), text, options) for text, options in queries.values()]
            W, state = (torch.stack([kept[n] for n in npcs]) for kept in (self.W, self.drives))
            return dict(zip(npcs, self.chat.ask(items, W, state)))
        cand = []
        for n in npcs:
            ids = [self.tok(o, add_special_tokens=False)["input_ids"] for o in queries[n][1]]
            if any(len(i) != 1 for i in ids):
                raise ValueError(f"options must be single tokens: {queries[n][1]}")
            cand.append([i[0] for i in ids])
        k = max(map(len, cand))
        cand_ids = torch.tensor([c + c[:1] * (k - len(c)) for c in cand], device=self.dev)
        valid = torch.tensor([[i < len(c) for i in range(k)] for c in cand], device=self.dev)
        ids, mask, last, W, state = self._encode(npcs, [queries[n][0] for n in npcs])
        logits, _, _ = self.agent.step(ids, mask, last, cand_ids, state, W, write=False)
        p = logits.float().masked_fill(~valid, float("-inf")).softmax(-1).tolist()
        return {n: dict(zip(queries[n][1], p[j])) for j, n in enumerate(npcs)}

    def _whom(self, text):
        """The first listed name in a situation."""
        names = "|".join(map(re.escape, sorted(self.people, key=len, reverse=True)))
        found = names and re.search(rf"(?:{names})(?![a-z])", text)
        if not found:
            raise ValueError(f"no name given to `know` in {text!r}")
        return found[0]

    @torch.no_grad()
    def generate_ids(self, npc, ids, max_new=40, temp=0.8, stop=None, gen=None):
        """Continue token ids `ids` as this NPC (memory read, drives on; KV cache). temp 0 = greedy.
        `stop(new_ids) -> bool` ends early."""
        a = self.agent
        W, state = self.W[npc][None], self.drives[npc][None]
        text = x_ids = torch.tensor([ids], device=self.dev)
        past, new = None, []
        for _ in range(max_new):
            x0, extra = a.embed(x_ids)
            x, u, uW = a.read_input(x_ids, x0, W, u=a.key(text)[:, -x_ids.size(1):])
            a._ctx = {"write": False, "state": state, "W": W, "u": u, "uW": uW}
            try:
                out = a.body(inputs_embeds=x, cache=past, use_cache=True, **extra)
            finally:
                a._ctx = None
            past = out.cache
            logits = a.lm.lm_head(out.last_hidden_state[:, -1]).float()
            nxt = (logits.argmax(-1) if temp <= 0 else
                   torch.multinomial(F.softmax(logits / temp, -1), 1, generator=gen)[:, 0])
            new.append(int(nxt))
            if stop is not None and stop(new):
                break
            x_ids = nxt[:, None]
            text = torch.cat([text, x_ids], 1)
        return new

    def say(self, npc, prompt, max_new=40, temp=0.8):
        """The NPC's own words after `prompt`. A prompt ending in an open quote is speech, cut at the closing
        quote; otherwise the first sentence."""
        speech = prompt.rstrip().endswith('"')

        def done(new):
            t = self.tok.decode(new)
            return '"' in t if speech else any(c in t for c in ".!?\n")

        text = self.tok.decode(self.generate_ids(npc, self.tok(prompt)["input_ids"], max_new, temp, done))
        if speech:
            return text.split('"')[0].strip()
        for i, ch in enumerate(text):
            if ch in ".!?\n":
                return text[: i + 1].strip()
        return text.strip()

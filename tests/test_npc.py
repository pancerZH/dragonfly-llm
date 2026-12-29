import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from dragonfly.npc.model import NPCAgent, NPCConfig  # noqa: E402


def tiny_agent(**cfg):
    """A small random Qwen3 as the base. Untrained heads are sure of nothing, so caution is off: they write anyway."""
    base = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    torch.manual_seed(0)
    lm = transformers.Qwen3ForCausalLM(base)
    cfg = dict(split_layer=1, bos=False, code_dim=64, gate_rank=8, read_hidden=16, caution=-10.0) | cfg
    return NPCAgent(NPCConfig(**cfg), lm=lm, dtype=torch.float32)


def batch(B=3, T=6):
    ids = torch.randint(0, 64, (B, T))
    mask = torch.ones(B, T, dtype=torch.long)
    mask[0, 4:] = 0
    return ids, mask, mask.sum(1) - 1, torch.tensor([[1, 2, 3]] * B)


def test_neutral_state_and_empty_memory_are_identity():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    with torch.no_grad():
        lg, W, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"))
        h = agent.lm.model(input_ids=ids, attention_mask=mask).last_hidden_state[torch.arange(3), last]
        ref = torch.einsum("bd,bcd->bc", h, agent.lm.get_output_embeddings().weight[cand])
        read, _, g = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"), write=False)
    assert torch.equal(lg, ref) and torch.equal(read, ref) and g is None
    assert W.abs().sum() > 0  # the write still happens


def test_gradients_reach_the_reading_the_read_and_the_drives_but_not_the_base():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    record = torch.tensor([[0, 0], [1, 1], [2, 2]])
    _, W, _ = agent.step(ids, mask, last, cand, torch.rand(3, 3), agent.init_W(3, "cpu"), record=record)
    who, source, kind = agent.last_types
    lg, _, _ = agent.step(ids, mask, last, cand, torch.rand(3, 3), W, write=False)
    (lg[:, 0].sum() + source[:, 0].sum() + kind[:, 0].sum()).backward()
    head = agent.write_head
    for p in (agent.v_concept, agent.read_b, agent.state_matrix.L, head.gate_tok.weight, head.source.weight, head.kind.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in agent.lm.parameters())


def test_drive_only_kl_ignores_memory_and_sees_the_drive():
    from dragonfly.npc.train import lm_kl
    agent = tiny_agent()
    with torch.no_grad():
        agent.state_matrix.L.normal_(0, 1.0)
    ids, mask, last, cand = batch()
    W = agent.init_W(3, "cpu")
    _, W, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W)  # some memory
    for state, zero in ((torch.zeros(3, 3), True), (torch.ones(3, 3), False)):
        b = {"ids": ids, "mask": mask, "last_idx": last, "cand_ids": cand, "state": state}
        _, _, _, h = agent.step(ids, mask, last, cand, state, W, write=False, return_hidden=True)
        assert (abs(float(lm_kl(agent, b, h, W))) < 1e-6) == zero


def test_read_keep_scales_the_memory_read_per_token():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    with torch.no_grad():
        _, W, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"))
        full = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W, write=False)[0]
        ones = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W, write=False, read_keep=torch.ones(3, 6))[0]
        none = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W, write=False, read_keep=torch.zeros(3, 6))[0]
        empty = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"), write=False)[0]
    assert torch.equal(full, ones) and torch.equal(none, empty)


def test_crowd_probes_ask_for_the_latest_type_seen():
    import random

    from dragonfly.npc import crowd, village

    streams, probes = crowd.make_crowd(random.Random(0), 3, 120, 8, 40, 0.2, 0.2, 0.5, 4)
    assert {p.t for p in probes} == {40, 80, 120} and any(p.changed for p in probes)
    for p in probes:
        seen = [s for s in streams[p.agent][:p.t] if s.kind == "event" and s.name == p.step.name]
        if p.group == "known":
            assert p.step.label == village.KINDS.index(seen[-1].tag) and p.age == p.t - max(
                t for t, s in enumerate(streams[p.agent][:p.t]) if s is seen[-1])
        else:
            assert not seen and p.step.label == (1 if p.step.state[2] > 0 else 0)


def test_style_read_starts_silent_and_leaves_the_write_alone():
    agent = tiny_agent()
    torch.manual_seed(1)
    styled = tiny_agent(style_layer=1)
    styled.load_state_dict(agent.state_dict(), strict=False)
    ids, mask, last, cand = batch()
    s = torch.rand(3, 3)
    with torch.no_grad():
        _, W, _ = agent.step(ids, mask, last, cand, s, agent.init_W(3, "cpu"))
        ref, _, _ = agent.step(ids, mask, last, cand, s, W, write=False)
        same, _, _ = styled.step(ids, mask, last, cand, s, W, write=False, speak=True)
        styled.v_style.normal_()
        quiet, _, _ = styled.step(ids, mask, last, cand, s, W, write=False)
        lg, _, _ = styled.step(ids, mask, last, cand, s, W, write=False, speak=True)
        W_next = styled.step(ids, mask, last, cand, s, agent.init_W(3, "cpu"))[1]
        empty, _, _ = styled.step(ids, mask, last, cand, s, torch.zeros_like(W), write=False, speak=True)
        base, _, _ = agent.step(ids, mask, last, cand, s, torch.zeros_like(W), write=False)
    assert torch.equal(quiet, ref)  # a decision never sees it
    assert torch.equal(same, ref)  # V_style = 0: the old checkpoint's behaviour
    assert not torch.allclose(lg, ref)  # the style read changes the output
    assert torch.equal(W_next, W)  # but never what is written
    assert torch.equal(empty, base)  # and reads nothing from an empty memory


def test_attitude_rule_latest_by_default_and_weighted_when_asked():
    from dragonfly.npc import village as V

    old = V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN
    try:
        V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN = 0.0, 1.0, 0.0
        assert V.attitude([]) is None
        assert V.attitude(["violent", "kind"]) == "kind" and V.attitude(["kind", "cheat"]) == "cheat"
        V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN = 0.5, 2.0, 0.5
        assert V.attitude(["violent", "kind"]) == "cheat"  # hit you, then helped once: wary
        assert V.attitude(["violent", "kind", "kind"]) == "kind"
        assert V.attitude(["kind"] * 5 + ["violent"]) == "violent"
        assert V.attitude(["violent"] * 4 + ["kind"]) == "violent"
    finally:
        V.LABEL_DECAY, V.VIOLENT_WEIGHT, V.MIXED_MARGIN = old


def test_long_life_carries_its_people_across_windows():
    import random

    from dragonfly.npc import village as V

    rng = random.Random(0)
    life = V.LongLife(rng, 64)
    windows = [life.window(rng, 16) for _ in range(4)]
    assert life.left == 0 and all(len(w.steps) == 16 for w in windows)
    names = {s.name for w in windows for s in w.steps if s.kind == "event"}
    assert names <= set(life.cast) and sum(map(len, life.acts.values())) == sum(
        s.kind == "event" for w in windows for s in w.steps)
    meets = [s for w in windows for s in w.steps if s.kind == "meet" and s.name in life.acts]
    assert meets  # decisions about people it has seen act, labelled from their whole record


class CharTok:
    """Stand-in tokenizer for the tiny test model: one id per character, id 0 = padding."""
    pad_token_id = 0

    def __len__(self):
        return 61

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1 + ord(c) % 60 for c in text]}

    def convert_ids_to_tokens(self, ids):
        chars = {self(c)["input_ids"][0]: c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"}
        return ["\u0120" if i == self(" ")["input_ids"][0] else chars.get(i, ".") for i in ids]

    def decode(self, ids):
        return "".join(self.convert_ids_to_tokens(ids)).replace("\u0120", " ")


class Tok(CharTok):
    """Batches of characters, as Encoder wants them."""

    def __call__(self, text, add_special_tokens=True, return_tensors=None, padding=False, return_offsets_mapping=False):
        rows = [[1 + ord(c) % 60 for c in t] for t in ([text] if isinstance(text, str) else text)]
        if return_tensors:
            n = max(map(len, rows))
            return {"input_ids": torch.tensor([r + [0] * (n - len(r)) for r in rows]),
                    "attention_mask": torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])}
        one = {"input_ids": rows[0] if isinstance(text, str) else rows}
        return one | ({"offset_mapping": [(i, i + 1) for i in range(len(text))]} if return_offsets_mapping else {})


def tiny_pool():
    from dragonfly.npc.model import word_pieces
    from dragonfly.npc.runtime import NPCPool

    agent = tiny_agent(style_layer=1)
    with torch.no_grad():
        agent.v_style.normal_(std=0.5)
        agent.v_concept.mul_(20)
    agent._tok = CharTok()
    agent.key_chain, agent.key_joins = word_pieces(agent._tok, 64)
    return NPCPool(agent.eval(), agent._tok)


def test_runtime_batches_npcs_independently_and_generates_like_the_uncached_step():
    pool = tiny_pool()
    for n in ("a", "b"):
        pool.add(n)
    pool.set_drives("b", hunger=0.7, fear=-0.3)
    pool.observe({"a": "Sam hit you.", "b": "Lo gave you bread at the gate."})  # different lengths: padding
    solo = tiny_pool()
    solo.add("b")
    solo.set_drives("b", hunger=0.7, fear=-0.3)
    solo.observe({"b": "Lo gave you bread at the gate."})
    assert torch.allclose(pool.W["b"], solo.W["b"], atol=1e-5) and pool.W["a"].abs().sum() > 0
    p = pool.choose({"a": ("Sam?", ["x", "y", "z"]), "b": ("Lo is here now", ["x", "y"])})
    assert set(p["b"]) == {"x", "y"} and abs(sum(p["a"].values()) - 1) < 1e-5
    assert p["b"] == pytest.approx(solo.choose({"b": ("Lo is here now", ["x", "y"])})["b"], abs=1e-5)
    # cached greedy generation = token-by-token uncached steps (memory read, style read and drives on)
    ids = pool.tok("Lo says")["input_ids"]
    got = pool.generate_ids("b", ids, max_new=5, temp=0)
    seq = list(ids)
    with torch.no_grad():
        for _ in range(5):
            t = torch.tensor([seq])
            m = torch.ones_like(t)
            _, _, _, h = pool.agent.step(t, m, m.sum(1) - 1, t[:, :1], pool.drives["b"][None], pool.W["b"][None],
                                         write=False, return_hidden=True, speak=True)
            seq.append(int(pool.agent.lm.lm_head(h[:, -1]).argmax(-1)))
    assert got == seq[len(ids):]


def test_a_deed_told_by_trade_is_recorded_for_the_doer_only(monkeypatch):
    import random

    from dragonfly.npc import village as V

    monkeypatch.setattr(V, "TRADE_DEEDS", 1.0)
    acts, rng = {}, random.Random(0)
    for _ in range(20):
        st = V.deed(rng, "train", "Sam", "violent", acts, (0.0, 0.0, 0.0), ["Sam", "Leo"])
        intro, act = st.text.split(". Today the ")
        assert f"Sam is the {act.split()[0]}" in intro and "Leo is the" in intro and "Sam" not in act
    assert acts == {"Sam": ["violent"] * 20}
    assert V.deed(rng, "train", "Sam", "kind", acts, (0.0, 0.0, 0.0), ["Sam"]).name == "Sam"  # alone: told plainly


def test_reworded_deeds_take_the_new_name(monkeypatch, tmp_path):
    import json
    import random

    from dragonfly.npc import village as V

    f = tmp_path / "r.json"
    f.write_text(json.dumps([{"name": "Tom", "kind": k, "text": "", "para": f" Tom's {k} deed, by Tom {{sic}}."} for k in V.KINDS]))
    monkeypatch.setattr(V, "REWORDED", {})
    monkeypatch.setattr(V, "REWORDED_SHARE", 0.0)
    V.load_reworded(f, 1.0)
    acts = {}
    st = V.deed(random.Random(0), "train", "Ann Hill", "cheat", acts, (0.0, 0.0, 0.0))
    assert st.text == " Ann Hill's cheat deed, by Ann Hill {sic}." and acts == {"Ann Hill": ["cheat"]}


def test_hearsay_names_the_right_person_and_weighs_less_than_a_deed(monkeypatch):
    import random

    from dragonfly.npc import village as V

    monkeypatch.setattr(V, "HEARSAY_TEXTS", {"train": {"cheat": [" Sam lies.", " Mara says Sam lies."]}})
    rng = random.Random(0)
    assert V.heard(rng, "train", "Leo", "cheat").text == " Leo lies."
    assert V.heard(rng, "train", "Mara", "cheat", "Sam").text == " Sam says Mara lies."
    for rule in ((0.0, 1.0, 0.0), (0.5, 2.0, 0.5)):
        for name, v in zip(("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN"), rule):
            monkeypatch.setattr(V, name, v)
        assert V.attitude(["~cheat"]) == "cheat" and V.attitude(["~violent"]) == "violent"  # all you know
        assert V.attitude(["kind", "~cheat"]) == "kind"  # your own experience beats a rumour
        assert V.attitude(["~violent", "kind"]) == "kind"


def test_a_witnessed_deed_is_recorded_for_the_doer_only_and_weighs_between_rumour_and_deed(monkeypatch):
    import random

    from dragonfly.npc import village as V

    monkeypatch.setattr(V, "WITNESS_TEXTS", {"train": {"violent": [" Sam hits Mara.", " Mara is hit by Sam."]}})
    monkeypatch.setattr(V, "WITNESS", 1.0)
    rng = random.Random(0)
    assert V.seen(rng, "train", "Mara", "violent", "Sam", other_first=True).text == " Sam is hit by Mara."
    assert V.seen(rng, "train", "Leo", "violent", "Ann", other_first=False).text == " Leo hits Ann."
    acts = {}
    st = V.deed(rng, "train", "Leo", "violent", acts, (0.0, 0.0, 0.0), ["Leo", "Ann"])
    assert acts == {"Leo": ["^violent"]} and st.name == "Leo" and "Ann" in st.text
    for name, v in zip(("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN"), (0.5, 2.0, 0.5)):
        monkeypatch.setattr(V, name, v)
    assert V.attitude(["^kind"]) == "kind" and V.attitude(["^violent"]) == "violent"
    assert V.attitude(["kind", "~cheat"]) == "kind" and V.attitude(["kind", "^cheat"]) == "cheat"  # wary once seen
    assert V.attitude(["violent", "^kind"]) == "violent"


def test_word_codes_are_unrelated_between_words_and_shared_by_pieces_and_spellings_of_one():
    from dragonfly.npc.model import word_pieces

    class Tok:
        words = "Sam _Sam Le o _Leo _G ina ita _ . 's _Gina 萨 姆".replace("_", "\u0120").split(" ")

        def __len__(self):
            return len(self.words)

        def convert_ids_to_tokens(self, ids):
            return [self.words[i] for i in ids]

        def decode(self, ids):
            return "".join(self.words[i] for i in ids).replace("\u0120", " ")

    agent = tiny_agent(code_dim=256)
    agent.key_chain, agent.key_joins = word_pieces(Tok(), 64)
    at = {w.replace("\u0120", "_"): i for i, w in enumerate(Tok.words)}
    words = lambda *names: agent.words(torch.tensor([[at[n] for n in names]]))[0].tolist()  # noqa: E731
    sam, s, dot, leo, leo2, gina, gina2, gita, gita2 = words("_Sam", "'s", ".", "Le", "o", "_G", "ina", "_G", "ita")
    assert leo == leo2 == words("_Leo")[0] and gina == gina2 == words("_Gina")[0] and gita == gita2
    assert sam == words("Sam", ".")[0] and len({sam, dot, s, leo, gina, gita}) == 6  # a full stop is no part of the name
    assert words("Sam", "_Leo")[0] == sam and len(set(words("萨", "姆"))) == 2  # no spaces in the script: piece by piece
    agent = tiny_agent(code_dim=256)
    ids = torch.arange(64)[None]
    u = agent.key(ids)[0]
    o = (u @ u.T)[~torch.eye(64, dtype=torch.bool)]
    assert torch.allclose(u.norm(dim=-1), torch.ones(64)) and abs(o.mean()) < 0.02 and o.std() < 1.3 * 256**-0.5
    assert not any(k.startswith("key_") for k in agent.heads_state_dict())


class NameTok:
    words = "_Sam _Otto _Mil ler _Bak er 's _hit _Miller".replace("_", "\u0120").split(" ")

    def __len__(self):
        return len(self.words)

    def convert_ids_to_tokens(self, ids):
        return [self.words[i] for i in ids]

    def decode(self, ids):
        return "".join(self.words[i] for i in ids).replace("\u0120", " ")

    def __call__(self, text, add_special_tokens=True):
        split = {"Sam": [0], "Otto": [1], "Miller": [2, 3], "Baker": [4, 5]}
        return {"input_ids": [i for w in text.split() for i in split[w]]}


def test_a_known_full_name_is_one_key_and_shares_nothing_with_its_words():
    from dragonfly.npc.model import word_pieces

    agent = tiny_agent(code_dim=256)
    agent.key_chain, agent.key_joins = word_pieces(NameTok(), 64)
    agent._tok = NameTok()
    words = lambda *ids: agent.words(torch.tensor([ids]))[0].tolist()  # noqa: E731
    before = words(0, 4, 5, 6, 7)
    assert before[0] != before[1] == before[2]
    agent.know_names(["Sam Miller", "Sam Baker", "Otto Baker"], only=False)
    baker, miller, otto = words(0, 4, 5, 6, 7), words(7, 0, 2, 3, 7), words(1, 4, 5)
    assert len(set(baker[:3])) == len(set(miller[1:4])) == len(set(otto)) == 1  # every piece of the name has its key
    assert len({baker[0], miller[1], otto[0], before[0], before[1]}) == 5
    assert baker[3:] == before[3:] and miller[1] == words(0, 8)[0]  # the words around it stay; other pieces, same name
    assert words(1, 2, 3)[0] == words(1)[0] and words(4, 5)[0] == before[1]  # Otto Miller is not on the list; Baker alone
    assert "name_pairs" not in agent.heads_state_dict()


def test_a_listed_name_in_pieces_is_one_key():
    from dragonfly.npc.model import word_pieces

    class Tok(NameTok):
        words = "_Jean -L uc -Paul _ 李 雷 明 _O 'Brien 's 打 Jean _Anna 小".replace("_", "\u0120").split(" ")

        def __call__(self, text, add_special_tokens=True):
            split = {" Jean-Luc": [0, 1, 2], "Jean-Luc": [12, 1, 2], " Jean-Paul": [0, 3], "Jean-Paul": [12, 3], " 李雷": [4, 5, 6], "李雷": [5, 6],
                     " 李明": [4, 5, 7], "李明": [5, 7], " O'Brien": [8, 9], "O'Brien": [8, 9], " Anna": [13], "Anna": [13],
                     " Anna O'Brien": [13, 8, 9], " 小李明": [4, 14, 5, 7], "小李明": [14, 5, 7]}
            return {"input_ids": split[text]}

    agent = tiny_agent(code_dim=16)
    agent.key_chain, agent.key_joins = word_pieces(Tok(), 64)
    agent._tok = Tok()
    names = ["Jean-Luc", "Jean-Paul", "李雷", "李明", "O'Brien", "Anna O'Brien", "小李明"]
    agent.know_names(names)
    row = lambda *ids: [int(x.argmax()) if x.any() else None for x in agent.key(torch.tensor([ids]))[0]]  # noqa: E731
    assert row(0, 1, 2) == [0] * 3 and row(0, 3) == [1] * 2 and row(12, 1, 2) == [0] * 3
    assert row(4, 5, 6, 11) == [None, 2, 2, None] and row(5, 7) == [3] * 2 and row(14, 5, 7) == [6] * 3
    assert row(8, 9, 10) == [4, 4, None] and row(13, 8, 9) == [5] * 3 and row(0, 10) == [None] * 2  # Jean alone is nobody


def test_every_listed_name_has_its_own_row_and_no_other_word_has_any():
    from dragonfly.npc.model import word_pieces

    agent = tiny_agent(code_dim=8)
    agent.key_chain, agent.key_joins = word_pieces(NameTok(), 64)
    agent._tok = NameTok()
    sentence = torch.tensor([[7, 0, 2, 3, 7, 1, 6]])  # hit Sam Miller hit Otto 's
    before = agent.key(sentence)
    agent.know_names(["Otto", "Sam Miller"])
    u = agent.key(sentence)[0]
    assert before.abs().sum(-1).min() > 0  # without the list every word has a key
    assert u.argmax(-1)[[1, 2, 3, 5]].tolist() == [1, 1, 1, 0] and u.sum(-1).tolist() == [0, 1, 1, 1, 0, 1, 0]
    agent.know_names(["Sam", "Otto", "Sam Baker"])  # newcomers: the rows of the others stay
    assert torch.equal(agent.key(sentence)[0], u) and agent.key(torch.tensor([[0, 4, 5]])).argmax(-1).tolist() == [[3, 3, 3]]
    W = torch.randn(1, 8, 8)
    others = W.clone()
    others[:, [2, 3, 4, 5, 6, 7]] = torch.randn(6, 8) * 100  # whatever the NPC knows of anybody else
    ask = lambda W: agent.step(sentence, torch.ones(1, 7).long(), torch.tensor([6]), torch.tensor([[1, 2, 3]]),  # noqa: E731
                               torch.zeros(1, 3), W, write=False)[0]
    assert torch.equal(ask(W), ask(others)) and not torch.equal(ask(W), ask(W * 0))


def test_blind_writes_depend_on_the_text_alone_and_decisions_write_nothing():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    s = torch.zeros(3, 3)
    with torch.no_grad():
        agent.v_concept.mul_(20)
        W = torch.randn(3, 64, 8) * 0.5  # a crowded memory
        _, W1, g1 = agent.step(ids, mask, last, cand, s, W)
        _, W0, g0 = agent.step(ids, mask, last, cand, s, torch.zeros_like(W))
        assert torch.equal(g1, g0) and not torch.allclose(W1, W)  # the same gates whatever is remembered
        live = torch.tensor([True, False, True])
        lg, Wm, g = agent.step(ids, mask, last, cand, s, W, write=live)
        read, _, _ = agent.step(ids, mask, last, cand, s, W, write=False)
    assert torch.equal(Wm[1], W[1]) and torch.equal(Wm[0], W1[0]) and g[1].abs().sum() == 0
    assert torch.allclose(lg[1], read[1], atol=1e-5) and not torch.allclose(lg[0], read[0], atol=1e-3)


def test_idle_talk_is_a_neutral_step_with_no_record(monkeypatch):
    import random

    from dragonfly.npc import village as V

    monkeypatch.setattr(V, "IDLE_TEXTS", {"train": [" Sam sweeps.", " Sam talks to Mara."]})
    rng, seen = random.Random(0), set()
    for _ in range(60):
        st = V.neutral(rng, "train", "Leo", cast=["Leo", "Ann"])
        assert st.kind == "neutral" and "Leo" in st.text and "Sam" not in st.text and "Mara" not in st.text
        seen.add(st.text)
    assert {" Leo sweeps.", " Leo talks to Ann."} < seen
    assert all("Ann" not in V.neutral(rng, "train", "Leo").text for _ in range(20))  # nobody else around


def test_the_turn_tests_follow_the_weighted_rule_and_turns_make_mixed_records(monkeypatch):
    import random

    from dragonfly.npc import village as V
    from dragonfly.npc.people import TURNED

    for name, v in zip(("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN"), (0.5, 2.0, 0.5)):
        monkeypatch.setattr(V, name, v)
    left = {name: V.attitude(acts) for name, acts in TURNED.items()}
    assert left["hurt, then helped"] == "cheat" and left["hurt, helped twice"] == "kind" and left["hurt 3 times, helped"] == "violent"

    def beyond_the_latest(turns):
        monkeypatch.setattr(V, "TURNS", turns)
        rng, differ, total = random.Random(0), 0, 0
        for _ in range(300):
            acts, life = {}, V.Life()
            for _ in range(16):
                st = V.next_step(rng, "train", ["Leo", "Ann", "Sam"], acts, life, lambda n: rng.choice(V.KINDS))
                life.steps.append(st)
                if st.kind == "meet" and acts.get(st.name):
                    total += 1
                    differ += V.attitude(acts[st.name]) != acts[st.name][-1]
        return differ / total

    assert beyond_the_latest(0.4) > 1.5 * beyond_the_latest(0.0)


def test_a_word_said_twice_or_in_pieces_is_written_once():
    from dragonfly.npc.store import ExactWriteHead

    a, b, c = torch.eye(8)[:3]
    u, W, head = torch.stack([a, b, a, c, a])[None], torch.randn(1, 8, 6), ExactWriteHead(8, 6)
    g, deed = torch.tensor([[0.7, 0.2, 1.0, 0.0, 1.0]]), (torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 0))
    once = head.delta(u, g, *deed, W)
    assert torch.allclose(once, head.delta(u[:, 1:3], g[:, 1:3], *deed, W))
    assert torch.allclose((W + once)[0, 0], 0.5 * W[0, 0] + torch.eye(6)[1], atol=1e-6)


def test_a_write_puts_the_true_type_at_the_pointed_word_and_nothing_for_small_talk():
    agent = tiny_agent(code_dim=256)
    ids, mask, last, cand = batch()
    s, W0 = torch.zeros(3, 3), agent.init_W(3, "cpu")
    assert W0.shape == (3, 256, 8)
    record = torch.tensor([[0, 2], [1, 0], [0, 3]])  # a violent deed, a kind rumour, nothing
    with torch.no_grad():
        agent.write_head.gate_tok.weight.normal_(std=3.0)  # points clearly at one word
        _, W, g = agent.step(ids, mask, last, cand, s, W0, record=record)
        at = g.argmax(1)
        r = torch.stack([agent.key(ids)[i, at[i]] @ W[i] for i in range(3)])
        assert torch.allclose(g[:2].amax(1), torch.ones(2)) and g[2].abs().sum() == 0 and torch.equal(W[2], W0[2])
        assert r[0, 2] > 0.8 and r[1, 3] > 0.8 * 5 / 7 and r[0, [0, 1, 3, 4, 5]].abs().max() < 1e-5
        read, _, _ = agent.step(ids, mask, last, cand, s, W0, write=False)
        base = agent.lm.model(input_ids=ids, attention_mask=mask).last_hidden_state[torch.arange(3), last]
    assert torch.equal(read, torch.einsum("bd,bcd->bc", base, agent.lm.get_output_embeddings().weight[cand]))  # W = 0: the plain LM


def test_type_loss_teaches_name_source_and_kind():
    from dragonfly.npc.train import type_loss

    b = {"live": torch.tensor([True, True, False]), "record": torch.tensor([[1, 0], [0, 3], [0, 3]])}
    doer = torch.tensor([[0.0, 1, 0], [0, 0, 0], [0, 0, 0]])
    who = torch.tensor([[0.0, 9, 0], [0, 0, 0], [0, 0, 0]])
    source, kind = torch.tensor([[0.0, 9, 0]] * 3), torch.tensor([[9.0, 0, 0, 0], [0, 0, 0, 9], [0, 9, 0, 0]])
    assert type_loss((who, source, kind), b, doer).max() < 0.01  # the third row decides: it is not asked
    for i, wrong in enumerate(((who.roll(1, 1), source, kind), (who, source.roll(1, 1), kind), (who, source, kind.roll(1, 1)))):
        assert type_loss(wrong, b, doer).argmax() == i and type_loss(wrong, b, doer)[i] > 4


def test_every_copy_of_a_table_can_be_the_formula_and_no_source_is_special_at_the_start():
    from dragonfly.npc.store import START, ExactWriteHead

    fixed, table = ExactWriteHead(32, 8, keep=0.8), ExactWriteHead(32, 14, keep=0.8, update="table", copies=2)
    types = torch.tensor([[s, k] for s in range(3) for k in range(4)])  # 3 = nothing
    free, some = torch.randn(12, 2), types[:, 1] < 3
    add, forget = table.types(*types.unbind(-1), free)
    assert add.shape == forget.shape == (12, 14) and add[~some].abs().sum() + forget[~some].abs().sum() == 0
    for c, keep in enumerate(START[2]):
        assert torch.allclose(1 - forget[some][:, 6 * c:6 * c + 6], torch.tensor(keep))
    with torch.no_grad():
        table.table_keep.copy_(torch.tensor([[0.8, 0.8], [1.0, 0.8], [1.0, 0.8]])[:, None].logit(1e-6))  # a rumour never fades a deed
        table.table_heard.fill_(5 / 7).log_()
    add, forget = table.types(*types.unbind(-1), free)
    for want, got in zip(fixed.types(*types.unbind(-1), free), (add, forget)):
        assert torch.allclose(want, got[:, 6:], atol=1e-5) and torch.allclose(want[:, :6], got[:, :6], atol=1e-5)


def test_a_grudge_is_for_ever_and_only_about_what_was_done_to_you(monkeypatch):
    from dragonfly.npc import village as V

    for name in ("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN", "GRUDGE"):
        monkeypatch.setattr(V, name, getattr(V, name))  # put back afterwards
    V.set_rule("0.5,2,0.5,2")
    assert V.attitude(["violent", "kind", "violent"] + ["kind"] * 9) == "violent"
    assert V.attitude(["violent", "^violent", "~violent"] + ["kind"] * 9) == "kind"
    V.set_rule("0.5,2,0.5")
    assert V.attitude(["violent", "kind", "violent"] + ["kind"] * 9) == "kind"


def test_every_event_says_what_goes_on_whose_record(monkeypatch):
    import random

    from dragonfly.npc import village as V

    texts = {"train": {k: [f" Sam {k} Mara.", f" Sam {k}."] for k in V.KINDS}}
    monkeypatch.setattr(V, "HEARSAY_TEXTS", texts)
    monkeypatch.setattr(V, "WITNESS_TEXTS", {"train": {k: [f" Sam {k} Mara."] for k in V.KINDS}})
    for name in ("HEARSAY", "WITNESS", "PRONOUN_DEEDS", "KIN_DEEDS", "TRADE_DEEDS"):
        monkeypatch.setattr(V, name, 0.2)
    rng, acts, told, none = random.Random(0), {}, {}, 0
    for _ in range(300):
        st = V.deed(rng, "train", rng.choice(["Leo", "Ann"]), rng.choice(V.KINDS), acts, (0.0, 0.0, 0.0), ["Leo", "Ann"])
        none += not st.record
        if st.record:
            told.setdefault(st.name, []).append(st.record)
    assert told == acts and none > 10  # a relative's deed is nobody's record


def test_a_name_that_opens_the_sentence_can_be_written_to():
    from dragonfly.npc.store import ExactWriteHead

    h, mask, last = torch.randn(1, 5, 32), torch.ones(1, 5), torch.tensor([4])
    with torch.no_grad():
        for skip in (0, 1):  # 1: the first token is the start token
            head = ExactWriteHead(32, 8, skip=skip)
            head.gate_tok.weight.copy_(h[:, skip] * 5)
            who = head.read(h, mask, last)[0]
            assert who.argmax(1).item() == skip and (who[0, :skip] < -1e3).all()


def test_the_runtime_reads_a_sentence_the_same_with_or_without_a_leading_space():
    a, b = tiny_pool(), tiny_pool()
    for pool, text in ((a, " Leo hit you."), (b, "Leo hit you.")):
        pool.add("x")
        pool.observe({"x": text})
    assert torch.equal(a.W["x"], b.W["x"])


def test_a_sentence_is_written_only_when_it_is_clearly_more_than_small_talk():
    from dragonfly.npc.store import ExactWriteHead

    h, u, mask, last = torch.randn(1, 5, 32), torch.eye(5, 16)[None], torch.ones(1, 5), torch.tensor([4])
    W0 = torch.zeros(1, 16, 8)
    with torch.no_grad():
        for lead, caution, written in ((1.0, 0.0, True), (1.0, 2.0, False), (3.0, 2.0, True), (-1.0, 0.0, False)):
            head = ExactWriteHead(32, 8, caution=caution)
            head.kind.weight.zero_()
            head.kind.bias.copy_(torch.tensor([0.0, lead, 0.0, 0.0]))  # "cheat" leads "nothing" by this much
            assert (head.write(h, u, mask, last, W0)[0].abs().sum() > 0).item() == written


@pytest.mark.parametrize("update", ["fixed", "table", "marks"])
def test_reading_all_sentences_at_once_gives_the_same_decisions_gradients_and_memories(monkeypatch, update):
    import random

    from dragonfly.npc import village as V
    from dragonfly.npc.train import Encoder, run_lives, train_pass

    monkeypatch.setattr(V, "KIN_DEEDS", 0.2)
    rng = random.Random(3)
    lives = [V.sample_life(rng, 6) for _ in range(4)]
    enc, got = Encoder(Tok(), "cpu", V.CANDS), []
    for fast in (False, True):
        agent = tiny_agent(update=update, **{"table": {"copies": 2, "concept_dim": 14}, "marks": {"copies": 0, "free_keep": (0.98,) * 4}}.get(update, {}))
        with torch.no_grad():
            agent.v_concept.mul_(20)
            agent.write_head.gate_tok.weight.normal_(std=0.3, generator=torch.Generator().manual_seed(1))
        W0 = torch.randn(4, 64, agent.cfg.concept_dim, generator=torch.Generator().manual_seed(2)) * 0.1
        out, W, *_ = (train_pass(agent, enc, lives, W0) if fast else run_lives(agent, enc, lives, W=W0, grad=True, taught=True))
        ce, n = 0.0, 0
        for logits, b, *_ in out:
            lab = b["label"] >= 0
            ce, n = ce + torch.nn.functional.cross_entropy(logits[lab], b["label"][lab], reduction="sum"), n + int(lab.sum())
        ce.backward()
        got.append((n, ce.detach(), W.detach(), {k: p.grad for k, p in agent.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}))
    (n0, ce0, Wa, ga), (n1, ce1, Wb, gb) = got
    assert n0 == n1 > 5 and torch.allclose(ce0, ce1, rtol=1e-4) and torch.allclose(Wa, Wb, atol=1e-5)
    assert ga.keys() == gb.keys() and {"v_concept", "write_head.gate_tok.weight", "state_matrix.L"} <= ga.keys()
    assert (update == "table") == (("write_head.table_keep" in ga))
    for k in ga:
        assert torch.allclose(ga[k], gb[k], rtol=1e-2, atol=1e-4), k


def test_marks_count_and_tell_how_long_ago_and_a_sentence_without_any_changes_nothing():
    from dragonfly.npc.store import ExactWriteHead

    torch.manual_seed(1)
    B, T, n = 6, 15, 3
    head = ExactWriteHead(8, 2 * n, keep=0.9, copies=0, update="marks", free_keep=(0.98,) * n)
    assert not hasattr(head, "kind") and not hasattr(head, "source")
    marks, r = (torch.rand(B, T, n) < 0.25).float(), torch.zeros(B, 2 * n)
    for t in range(T):
        was, r = r, r + head.change(*head.told(None, marks[:, t]), marks[:, t], r[:, None])[:, 0]
        quiet = ~marks[:, t].any(-1)
        assert torch.equal(r[quiet], was[quiet])
    some = marks.any(-1).float()
    since = some.flip(1).cumsum(1).flip(1) - some  # sentences that said something, after this one
    count = (marks * 0.9 ** since[..., None]).sum(1)
    last = (marks * 0.98 ** since[..., None]).amax(1)
    assert torch.allclose(r, torch.cat([count, last], -1), atol=1e-5)


def test_a_mark_that_is_not_sure_counts_but_is_not_kept_for_long():
    from dragonfly.npc.store import ExactWriteHead

    head = ExactWriteHead(8, 6, keep=0.9, copies=0, update="marks", free_keep=(0.98,) * 3, sure=0.9)
    with torch.no_grad():  # the marks' probabilities are 0.95, 0.7 and 0.3, whatever the sentence
        head.free.weight.zero_()
        head.free.bias.copy_(torch.tensor([0.95, 0.7, 0.3]).logit())
    free = head.read(torch.randn(2, 4, 8), torch.ones(2, 4), torch.tensor([3, 3]))[3]
    change = lambda r: r + head.change(*head.told(None, free), free, r[:, None])[:, 0]  # noqa: E731
    r = change(torch.zeros(2, 6))
    assert torch.allclose(r, torch.tensor([1.0, 1, 0, 1, 0, 0]).expand(2, -1))
    assert torch.allclose(change(r), torch.tensor([1.9, 1.9, 0, 1, 0, 0]).expand(2, -1))
    old = torch.tensor([0.0, 0, 0, 0.5, 0.5, 0.5]).expand(2, -1)  # an unsure mark lets what was known of it fade, like any other sentence
    assert torch.allclose(change(old), torch.tensor([1.0, 1, 0, 1, 0.49, 0.49]).expand(2, -1))


def test_a_model_is_saved_whole_and_one_that_learned_its_memory_update_is_refused(tmp_path, monkeypatch):
    agent = tiny_agent(caution=1.5)
    agent.save(tmp_path / "a.pt")
    blob = torch.load(tmp_path / "a.pt", weights_only=False)
    monkeypatch.setattr(NPCAgent, "__init__", lambda self, cfg, _f=NPCAgent.__init__: _f(self, cfg, lm=agent.lm, dtype=torch.float32))
    blob["cfg"]["exact_store"] = True  # a setting the first exact-store models still carried
    torch.save(blob, tmp_path / "b.pt")
    back, _ = NPCAgent.load(tmp_path / "b.pt", "cpu")
    assert back.cfg == agent.cfg and back.write_head.caution == 1.5
    assert all(torch.equal(v, back.heads_state_dict()[k]) for k, v in agent.heads_state_dict().items())
    blob["heads"] = {k: v for k, v in blob["heads"].items() if ".source." not in k}
    torch.save(blob, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="npc-learned-store"):
        NPCAgent.load(tmp_path / "old.pt", "cpu")


def test_the_wide_convolution_gives_the_same_word_by_word():
    from dragonfly.npc.model import _torch_causal_conv1d_fn, _torch_causal_conv1d_update

    x, weight, bias = torch.randn(2, 5, 12), torch.randn(5, 7), torch.randn(5)
    whole = _torch_causal_conv1d_fn(x, weight, bias)
    state = x[..., :6].clone()  # a cache holds the 6 inputs before the next position
    parts = [_torch_causal_conv1d_update(x[..., i:j], state, weight, bias) for i, j in ((6, 7), (7, 8), (8, 12))]
    assert torch.allclose(torch.cat(parts, -1), whole[..., 6:], atol=1e-6) and torch.equal(state, x[..., -6:])


def test_a_write_that_looks_is_the_table_before_training_and_stays_bounded_after_it():
    from dragonfly.npc.store import LOOK, ExactWriteHead

    blind, look = ExactWriteHead(16, 14, update="table", copies=2), ExactWriteHead(16, 14, update="table", copies=2, look=8)
    deed, r = (torch.tensor([0, 1, 2]), torch.tensor([0, 2, 3]), torch.randn(3, 2)), torch.randn(3, 1, 14)
    assert torch.equal(blind.change(*deed, r), look.change(*deed, r))
    with torch.no_grad():
        look.table_gain.normal_(std=100.0)
        assert not torch.allclose(blind.change(*deed, r), look.change(*deed, r)) and look.change(*deed, r)[2].abs().sum() == 0
        a = torch.zeros(1, 1, 14)
        for _ in range(100):
            a = a + look.change(torch.tensor([0]), torch.randint(3, (1,)), torch.zeros(1, 2), a)
    assert a[..., :12].abs().max() <= math.exp(LOOK) / (1 - 0.9) + 1e-3


def concept_file(tmp_path, monkeypatch):
    """Two deeds of each concept and two that are none, per type; the last is unsure and must not be used."""
    import json

    from dragonfly.npc import village as V
    from dragonfly.npc.concepts import CONCEPTS

    said = {sp: {k: [f" Sam is {k}."] for k in V.KINDS} for sp in ("train", "test")}
    monkeypatch.setattr(V, "HEARSAY_TEXTS", said)
    monkeypatch.setattr(V, "load_bank", lambda path: None)
    rows = [[f"did {c} {x} to you", CONCEPTS[c].kind, [2 * (d == c) for d in CONCEPTS]] for c in CONCEPTS for x in "ab"]
    rows += [[f"did plain {k} {x} to you", k, [0] * len(CONCEPTS)] for k in ("kind", "cheat", "violent") for x in "ab"]
    rows += [["did who knows what to you", "kind", [1] * len(CONCEPTS)]]
    (tmp_path / "c.json").write_text(json.dumps({"deeds": {"train": rows, "test": rows}}))
    return tmp_path / "c.json"


def test_a_pair_of_lives_differs_only_in_whether_the_deed_is_the_concept(tmp_path, monkeypatch):
    import random

    from dragonfly.npc.concepts import CONCEPTS, Deeds

    deeds, rng = Deeds(concept_file(tmp_path, monkeypatch), "train"), random.Random(0)
    for c in list(CONCEPTS) * 25:
        yes, no = (life.steps for life in deeds.pair(rng, c, later=5))
        (i,) = [i for i, (a, b) in enumerate(zip(yes, no)) if a.text != b.text]
        n = yes[-1].name
        assert len(yes) == len(no) and [s.record for s in yes] == [s.record for s in no] and yes[i].name == n
        assert c in yes[i].text and c not in no[i].text and (yes[-1].label, no[-1].label) == (0, 1)
        own = [s for s in yes[:-1] if s.kind == "event" and s.name == n]
        assert sum(c in s.text for s in own) == 1 and own.index(yes[i]) == len(own) - 6  # one such deed, and five after it
        assert not any("who knows" in s.text for s in yes)
        assert c != "accident" or [s.record.strip("~") for s in own].count("violent") == 1


def test_the_concept_test_answers_pairs_with_and_without_the_free_numbers(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from dragonfly.npc import concepts, train
    from dragonfly.npc import village as V

    agent = tiny_agent(concept_dim=10)
    monkeypatch.setattr(train, "load_tested", lambda args: (agent, train.Encoder(Tok(), "cpu", V.CANDS)))
    concepts.test(SimpleNamespace(file=concept_file(tmp_path, monkeypatch), bank=None, concepts="debt,secret", later=[0, 3], n=4, out=tmp_path / "o.json"))
    got = json.loads((tmp_path / "o.json").read_text())
    assert set(got) == {"debt", "secret"} and set(got["debt"]) == {"0", "3"}
    assert all(cell["free numbers off"] == 0.5 for c in got.values() for cell in c.values())


def test_a_model_grown_by_free_numbers_answers_as_before_until_something_is_written_there():
    from dragonfly.npc.fit_free import grown

    small, big = tiny_agent(concept_dim=6), tiny_agent(concept_dim=9, free_bits=True)
    with torch.no_grad():
        for p in (small.v_concept, small.read_b, small.write_head.gate_tok.weight):
            p.normal_()
    big.load_state_dict(grown(small.heads_state_dict(), big.state_dict()), strict=False)
    ids, mask, last, cand = batch()
    W = torch.randn(3, 64, 6)
    ask = lambda agent, W: agent.step(ids, mask, last, cand, torch.zeros(3, 3), W, write=False)[0]  # noqa: E731
    assert torch.allclose(ask(small, W), ask(big, torch.nn.functional.pad(W, (0, 3))), atol=1e-5)


def test_a_grown_model_is_taught_new_questions_and_keeps_its_other_answers(tmp_path, monkeypatch):
    import dataclasses
    import random

    import torch.nn.functional as F

    from dragonfly.npc import village as V
    from dragonfly.npc.concepts import Deeds
    from dragonfly.npc.fit_free import grown
    from dragonfly.npc.train import Encoder, only_new_numbers, train_pass

    before = tiny_agent(concept_dim=6)
    with torch.no_grad():
        before.v_concept.normal_()
        before.read_b.normal_()
    agent = NPCAgent(dataclasses.replace(before.cfg, concept_dim=9, free_bits=True), lm=before.lm, dtype=torch.float32)
    agent.load_state_dict(grown(before.heads_state_dict(), agent.state_dict()), strict=False)
    with torch.no_grad():
        agent.v_concept[6:] *= 0.01  # what the new numbers do at first is a random start: a small one here
        agent.read_a.weight[:, 6:] *= 0.01
    only_new_numbers(agent, 3)
    old = {n: p.detach().clone() for n, p in agent.named_parameters()}
    rng, deeds = random.Random(0), Deeds(concept_file(tmp_path, monkeypatch), "train")
    lives = [*deeds.pair(rng, "debt"), *(V.sample_life(rng, 6) for _ in range(4))]
    enc = Encoder(Tok(), "cpu", V.CANDS)
    enc.cands = {k: [5 + i for i in range(len(ws))] for k, ws in V.CANDS.items()}  # in letters all of them begin alike
    opt = torch.optim.AdamW([p for p in agent.parameters() if p.requires_grad], lr=0.01, weight_decay=0.0)
    for step in range(2):
        out, *_ = train_pass(agent, enc, lives, agent.init_W(len(lives), "cpu"), before=before)
        for logits, b, _ in out:
            for tag, z, target, label in zip(b["tags"], logits, b["target"], b["label"]):
                if tag.startswith("debt"):
                    assert target[label] == 1
                elif step == 0:  # nothing is taught yet
                    assert torch.allclose(z.softmax(0), target, atol=1e-3)
        opt.zero_grad()
        sum(F.cross_entropy(z, b["target"]) for z, b, _ in out).backward()
        opt.step()
    now = dict(agent.named_parameters())
    assert torch.equal(now["v_concept"][:6], old["v_concept"][:6]) and not torch.equal(now["v_concept"][6:], old["v_concept"][6:])
    assert torch.equal(now["read_a.weight"][:, :6], old["read_a.weight"][:, :6]) and torch.equal(now["read_b"][:, :6], old["read_b"][:, :6])
    assert not torch.equal(now["read_b"][:, 6:], old["read_b"][:, 6:])


def test_a_free_bit_tells_how_long_ago_the_last_one_was_in_the_store_and_in_the_offline_fit():
    from dragonfly.npc.fit_free import kept
    from dragonfly.npc.store import ExactWriteHead

    torch.manual_seed(2)
    n, T, F = 5, 12, 3
    head = ExactWriteHead(8, 6 + F, keep=0.9, free_keep=(0.98,) * F, free_bits=True)
    bits, bits2 = (torch.rand(40, F) < 0.3).float(), (torch.rand(10, F) < 0.3).float()
    deeds, kind, second = torch.randint(0, 40, (2, n, T)), torch.randint(0, 3, (n, T)), torch.randint(-10, 10, (n, T)).clamp_min(-1)
    on = torch.rand(n, T) < 0.8
    fast = kept(bits, bits2, deeds, kind, second, on, 0.98, 0.9, head.heard)
    for j in range(2):
        r, last = torch.zeros(n, 6 + F), torch.full((n, F), float("inf"))
        for t in range(T):
            free = torch.where(second[:, t, None] >= 0, bits2[second[:, t].clamp_min(0)], bits[deeds[j, :, t]])
            step = head.change((second[:, t] >= 0).long(), kind[:, t], free, r[:, None])[:, 0]
            r = r + step * on[:, t, None]
            last = torch.where(on[:, t, None], torch.where(free > 0, 0.0, last + 1), last)
        assert torch.allclose(r, fast[j], atol=1e-5) and torch.allclose(r[:, 6:], 0.98**last, atol=1e-5)


def test_free_numbers_that_are_bits_find_a_concept_in_the_sentence_states():
    """fit_free on made-up states: two concepts and noise; each ends up in the free numbers, ordinary sentences write next to nothing."""
    from dragonfly.npc.fit_free import Pools, fit, write

    torch.manual_seed(0)
    names, N, D = ["debt", "secret"], 120, 24
    x = torch.randn(3 * N, D)
    x[:N, 0] += 6  # a debt, a secret, or neither
    x[N:2 * N, 1] += 6
    kind = torch.tensor([0] * N + [1] * N + [0, 1, 2] * (N // 3))
    rows = lambda lo, hi, k: torch.arange(lo, hi)[kind[lo:hi] == k]  # noqa: E731
    yes = {"debt": torch.arange(N), "secret": torch.arange(N, 2 * N)}
    no = {c: [rows(2 * N, 3 * N, k) for k in range(3)] for c in names}
    other = {"debt": [*no["debt"][:1], yes["secret"], no["debt"][2]], "secret": [yes["debt"], *no["secret"][1:]]}  # one person may have both
    second = torch.randn(30, D)
    pools = Pools(names, x[None], yes, no, other, second, torch.arange(30) % 3)
    net, loss = fit(pools, numbers=3, keep=0.98, own_keep=0.9, heard=5 / 7, seed=0, steps=600, n=32, lr=3e-2)
    bits = write(net, x)
    assert loss < 0.3 and set(bits.unique().tolist()) <= {0.0, 1.0} and bits[2 * N:].mean() < 0.1
    a, b = bits[:N].mean(0), bits[N:2 * N].mean(0)
    assert a.max() > 0.9 and b.max() > 0.9 and a.argmax() != b.argmax()


def test_marks_are_found_from_answers_about_whole_histories_alone():
    """fit_marks on made-up states: good and bad deeds and small talk; the answers follow whether more good or bad was done lately."""
    from dragonfly.npc.fit_marks import SIZES, fit, kept
    from dragonfly.npc.store import ExactWriteHead

    torch.manual_seed(0)
    N, H, T = 300, 600, 8
    what = torch.arange(N) % 3  # good, bad, nothing
    x = 0.5 * torch.randn(N, 16)
    x[what == 0, 0] += 4
    x[what == 1, 1] += 4
    rows = torch.randint(0, 200, (H, T))
    rows[400:] += 100  # to choose a start by, a third of them in sentences that are not in the training
    rows = rows.masked_fill(torch.arange(T) >= torch.randint(1, T + 1, (H, 1)), -1)
    truth = torch.stack([what == 0, what == 1], -1).float()
    good, bad = kept(truth[None], rows, 0.9, 0.98)[0][0, :, :2].unbind(-1)
    target = torch.cat([torch.nn.functional.one_hot((good < bad).long(), n).float() for n in SIZES], -1)
    net, score = fit((x, rows[:400], target[:400], None), (x, rows[400:], target[400:], None), n=3, starts=4, steps=500, batch=128, lr=3e-2, price=0.1,
                     dropout=0.0)  # here one number of a state says it all
    marks = net.marks(x)[score.argmin()]
    assert score.min() < 0.2 and marks[what == 2].mean() < 0.05  # small talk says nothing, though nobody told
    assert all((marks[what == k].mean(0).amax() > 0.9) for k in (0, 1)) and marks[what == 0].mean(0).argmax() != marks[what == 1].mean(0).argmax()

    head, r = ExactWriteHead(8, 6, keep=0.9, copies=0, update="marks", free_keep=(0.98,) * 3), torch.zeros(H, 6)  # and the store keeps the same
    for t in range(T):
        said = marks[rows[:, t].clamp_min(0)] * (rows[:, t] >= 0)[:, None]
        r = r + head.change(*head.told(None, said), said, r[:, None])[:, 0]
    assert torch.allclose(r, kept(marks[None], rows, 0.9, 0.98)[0][0], atol=1e-5)


def test_a_judged_history_is_a_life_that_ends_with_soft_questions(tmp_path):
    import json

    from dragonfly.npc.opinions import SITUATIONS, lives_of

    said = [{"meet": "greet", "buy": "buy", "lend": "refuse", "walk": "accept"}, {"meet": "avoid", "buy": "buy", "lend": "refuse", "walk": "refuse"}]
    h = {"name": "Sam", "split": "train", "acts": ["kind"], "steps": [" Sam fed your dog.", " It rains."], "records": [["Sam", "kind"], None],
         "asks": {k: " Sam comes. You" for k in SITUATIONS}, "thought": said, "speech": [[" Sam. You", " smile.", [0, 0, 0], "Sam"]]}
    (tmp_path / "a.json").write_text(json.dumps([h, h | {"split": "test"}, h | {"thought": [None, None]}]))
    (life, lines), = lives_of([tmp_path / "a.json"], "train")
    assert [s.record for s in life.steps[:2]] == ["kind", ""] and len(life.steps) == 6 and lines == [(" Sam. You", " smile.", (0, 0, 0))]
    assert life.steps[2].soft == (0.5, 0.5, 0.0) and life.steps[4].soft == (0.0, 1.0) and life.steps[4].label == 1


def test_lives_of_few_people_ask_for_the_order_of_deeds(monkeypatch):
    import random

    from dragonfly.npc import village as V

    for name in ("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN", "GRUDGE", "BETRAYAL"):
        monkeypatch.setattr(V, name, getattr(V, name))  # put back afterwards
    monkeypatch.setattr(V, "HEARSAY_TEXTS", {"train": {k: [f" Mara says Sam is {k}.", f" Sam is {k}."] for k in V.KINDS}})
    monkeypatch.setattr(V, "WITNESS_TEXTS", {"train": {k: [f" Sam is {k} to Mara."] for k in V.KINDS}})
    V.set_rule("0.5,2,0.5,0,3")
    rng, asked = random.Random(0), 0
    for _ in range(300):
        acts = {}
        for s in V.few_people(rng).steps:
            if s.record:
                acts.setdefault(s.name, []).append(s.record)
            elif s.kind == "meet":
                assert s.label == V.KINDS.index(V.attitude(acts[s.name]))
                asked += acts[s.name].count("kind") >= 2 and s.label != 0
    assert asked > 50


def test_a_pool_remembers_the_people_on_its_list_and_restores_whose_place_is_whose(tmp_path):
    a, b = tiny_pool(), tiny_pool()
    a.know(["Leo", "Ann Lee"])
    a.know(["Ann"])
    a.add("x")
    a.observe({"x": " Leo hit you."})
    a.observe({"x": " Bob hit you."})  # not on the list
    assert a.W["x"].abs().sum(1).nonzero().flatten().tolist() == [0]
    a.save(tmp_path / "state.pt")
    b.know(["Ann", "Leo"])
    b.restore(tmp_path / "state.pt")
    ask = {"x": (" Leo?", ["y", "n"])}
    assert a.choose(ask) == b.choose(ask) != b.choose({"x": (" Ann?", ["y", "n"])})


def test_a_judge_labels_what_people_with_a_record_get_and_nothing_else(monkeypatch):
    import random

    from dragonfly.npc import village as V

    monkeypatch.setattr(V, "HUNGRY_TRADE", 0.4)
    p = {"meet": (0.2, 0.5, 0.3), "buy": (0.6, 0.4), "lend": (0.1, 0.9), "walk": (0.7, 0.3)}
    monkeypatch.setattr(V, "JUDGE", lambda acts: p)
    rng, asked = random.Random(3), {}
    for _ in range(100):
        acts = {}
        for s in V.sample_life(rng, 16).steps:
            if s.record:
                acts.setdefault(s.name, []).append(s.record)
            full = s.cand == "buy" and s.state[V.H] < -V.MARGIN
            assert bool(s.soft) == (s.kind in ("meet", "trade") and s.name in acts and not full)
            if s.soft:
                assert s.soft == p[s.cand] and s.label == s.soft.index(max(s.soft)) and s.name in s.text
                asked[s.cand] = asked.get(s.cand, 0) + 1
    assert set(asked) == set(p) and min(asked.values()) > 30


class ChatTok(CharTok):
    def apply_chat_template(self, messages, **kw):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def chat_pool():
    from dragonfly.npc.model import word_pieces
    from dragonfly.npc.runtime import NPCPool

    agent = tiny_agent(chat=True, drive_layer=0)
    with torch.no_grad():
        agent.v_concept.mul_(20)
        agent.v_drive.normal_(std=0.5)
    agent._tok = ChatTok()
    agent.key_chain, agent.key_joins = word_pieces(agent._tok, 64)
    pool = NPCPool(agent.eval(), agent._tok)
    pool.know(["Sam", "Lo"])
    for n in ("a", "b"):
        pool.add(n)
    pool.observe({"a": "Sam hit you.", "b": "Lo gave you bread at the gate."})
    return pool


def test_a_chat_model_answers_from_the_kept_start_like_from_the_whole_prompt():
    pool = chat_pool()
    a, now, options = pool.agent, {"a": " Sam asks for help. You", "b": " At the gate Lo waits for you. You"}, ["yes", "no"]
    got = pool.choose({n: (t, options) for n, t in now.items()})
    for n, who in (("a", "Sam"), ("b", "Lo")):
        odds = 0.0
        for order in (["no", "yes"], ["yes", "no"]):
            start, rest = pool.chat.split(who, now[n], order)
            ids = torch.tensor([pool.tok(start + rest)["input_ids"]])
            m, cand = torch.ones_like(ids), torch.tensor([[pool.tok(o)["input_ids"][0] for o in options]])
            with torch.no_grad():
                z = a.step(ids, m, m.sum(1) - 1, cand, pool.drives[n][None], pool.W[n][None], write=False)[0][0]
            odds += float(z[0] - z[1]) / 2
        assert math.log(got[n]["yes"] / got[n]["no"]) == pytest.approx(odds, abs=1e-4)
    assert got["a"] != pytest.approx(pool.choose({"a": (" Lo asks for help. You", options)})["a"], abs=1e-4)  # nothing known of Lo
    with pytest.raises(ValueError, match="no name"):
        pool.choose({"a": (" Somebody asks for help. You", options)})
    with pytest.raises(ValueError, match="different tokens"):
        pool.choose({"a": (now["a"], ["stay", "sit"])})


def test_drive_vectors_move_decisions_and_never_what_is_written():
    pool = chat_pool()
    ask = {"b": (" Lo asks for help. You", ["yes", "no"])}
    calm = pool.choose(ask)["b"]
    pool.add("c")
    pool.set_drives("c", hunger=1.0, fear=1.0)
    pool.observe({"c": "Lo gave you bread at the gate."})
    assert torch.allclose(pool.W["c"], pool.W["b"], atol=1e-6) and pool.W["c"].abs().sum() > 0
    pool.set_drives("b", hunger=1.0)
    assert pool.choose(ask)["b"] != pytest.approx(calm, abs=1e-4)


def test_a_saved_village_keeps_the_names_a_chat_model_looks_for(tmp_path):
    pool, ask = chat_pool(), {"a": (" Sam asks for help. You", ["yes", "no"])}
    pool.save(tmp_path / "village.pt")
    again = chat_pool()
    again.people, again.W = [], {}
    again.restore(tmp_path / "village.pt")
    assert again.people == ["Sam", "Lo"] and again.choose(ask)["a"] == pytest.approx(pool.choose(ask)["a"], abs=1e-6)

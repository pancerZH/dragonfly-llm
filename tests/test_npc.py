import pytest
import torch

transformers = pytest.importorskip("transformers")

from dragonfly.npc.model import NPCAgent, NPCConfig  # noqa: E402


def tiny_agent(key_layer=-1, gate_rank=0, value_pool=False, erase_gate=0, key_whiten=False, key_code=False, write_blind=False,
               exact_store=False, concept_dim=4, code_dim=0, read_hidden=0):
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   tie_word_embeddings=True)
    torch.manual_seed(0)
    lm = transformers.Qwen3ForCausalLM(cfg)
    return NPCAgent(NPCConfig(split_layer=1, concept_dim=concept_dim, state_dim=3, key_layer=key_layer, key_dim=16,
                              gate_rank=gate_rank, value_pool=value_pool,
                              erase_gate=erase_gate, key_whiten=key_whiten, key_code=key_code, write_blind=write_blind,
                              exact_store=exact_store, code_dim=code_dim, read_hidden=read_hidden,
                              caution=-10.0), lm=lm,  # untrained heads are sure of nothing: write anyway
                    dtype=torch.float32)


def batch(B=3, T=6):
    ids = torch.randint(0, 64, (B, T))
    mask = torch.ones(B, T, dtype=torch.long)
    mask[0, 4:] = 0
    return ids, mask, mask.sum(1) - 1, torch.tensor([[1, 2, 3]] * B)


@pytest.mark.parametrize("key_layer", [-1, 1])
def test_neutral_state_and_empty_memory_are_identity(key_layer):
    agent = tiny_agent(key_layer)
    ids, mask, last, cand = batch()
    with torch.no_grad():
        lg, W, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"))
        h = agent.lm.model(input_ids=ids, attention_mask=mask).last_hidden_state[torch.arange(3), last]
        ref = torch.einsum("bd,bcd->bc", h, agent.lm.get_output_embeddings().weight[cand])
    assert torch.equal(lg, ref)
    assert W.abs().sum() > 0  # the write still happens


def test_gradients_reach_both_matrices_but_not_the_base():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    W = agent.init_W(3, "cpu")
    _, W, _ = agent.step(ids, mask, last, cand, torch.rand(3, 3), W)
    lg, _, _ = agent.step(ids, mask, last, cand, torch.rand(3, 3), W)
    lg.sum().backward()
    for p in (agent.v_concept, agent.write_head.v_proj.weight, agent.state_matrix.L):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in agent.lm.parameters())


def test_write_is_bounded_and_masks_padding():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    x0 = agent.lm.get_input_embeddings()(ids)
    h = torch.randn(3, 6, 32) * 100
    W, g = agent.write_head.write(h, x0, mask.float(), last, agent.init_W(3, "cpu"))
    assert torch.all(g[0, 4:] == 0)
    assert torch.all(W.flatten(1).norm(dim=1) < 1.0 + 1e-5)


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
        kl_mem, kl_plain = float(lm_kl(agent, b, h, W)), float(lm_kl(agent, b, h))
        assert (abs(kl_mem) < 1e-6) == zero
        assert kl_plain > 1e-6  # against the plain LM the memory itself counts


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


def test_soft_prefix_equals_the_same_embeddings_as_tokens():
    agent = tiny_agent()
    ids, mask, last, cand = batch()
    pre = torch.tensor([5, 9])
    full_ids = torch.cat([pre.expand(3, -1), ids], 1)
    full_mask = torch.cat([torch.ones(3, 2, dtype=torch.long), mask], 1)
    with torch.no_grad():
        lg, _, _ = agent.step(ids, mask, last, cand, torch.full((3, 3), 0.5), agent.init_W(3, "cpu"), write=False,
                              prefix=agent.lm.get_input_embeddings()(pre))
        ref, _, _ = agent.step(full_ids, full_mask, last + 2, cand, torch.full((3, 3), 0.5), agent.init_W(3, "cpu"),
                               write=False)
    assert torch.allclose(lg, ref, atol=1e-5)


def test_style_read_starts_silent_and_leaves_the_write_alone():
    agent = tiny_agent()
    torch.manual_seed(1)
    styled = NPCAgent(NPCConfig(split_layer=1, concept_dim=4, state_dim=3, style_layer=1), lm=agent.lm,
                      dtype=torch.float32)
    styled.load_state_dict(agent.state_dict(), strict=False)
    ids, mask, last, cand = batch()
    s = torch.rand(3, 3)
    with torch.no_grad():
        _, W, _ = agent.step(ids, mask, last, cand, s, agent.init_W(3, "cpu"))
        ref, W_ref, _ = agent.step(ids, mask, last, cand, s, W)
        same, _, _ = styled.step(ids, mask, last, cand, s, W)
        styled.v_style.normal_()
        lg, W_next, _ = styled.step(ids, mask, last, cand, s, W)
        empty, _, _ = styled.step(ids, mask, last, cand, s, torch.zeros_like(W))
        base, _, _ = agent.step(ids, mask, last, cand, s, torch.zeros_like(W))
    assert torch.equal(same, ref)  # V_style = 0: the old checkpoint's behaviour
    assert not torch.allclose(lg, ref)  # the style read changes the output
    assert torch.equal(W_next, W_ref)  # but never what is written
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

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1 + ord(c) % 60 for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def tiny_pool(**key):
    from dragonfly.npc.runtime import NPCPool

    agent = tiny_agent(**key)
    agent.cfg.style_layer = 1
    agent.v_style = torch.nn.Parameter(torch.randn(agent.cfg.concept_dim, 32) * 0.5)
    agent.body.layers[1].register_forward_hook(agent._style_hook)
    with torch.no_grad():
        agent.v_concept.mul_(20)
    return NPCPool(agent.eval(), CharTok())


@pytest.mark.parametrize("key", [dict(key_layer=-1), dict(key_layer=1), dict(key_code=True, gate_rank=4, erase_gate=4, write_blind=True),
                                 dict(exact_store=True, key_code=True, write_blind=True, concept_dim=8, code_dim=64,
                                      read_hidden=16)])
def test_runtime_batches_npcs_independently_and_generates_like_the_uncached_step(key):
    pool = tiny_pool(**key)
    for n in ("a", "b"):
        pool.add(n)
    pool.set_drives("b", hunger=0.7, fear=-0.3)
    pool.observe({"a": "Sam hit you.", "b": "Lo gave you bread at the gate."})  # different lengths: padding
    solo = tiny_pool(**key)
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
                                         write=False, return_hidden=True)
            seq.append(int(pool.agent.lm.lm_head(h[:, -1]).argmax(-1)))
    assert got == seq[len(ids):]


def test_contextual_key_is_trained_and_its_memory_is_read():
    agent = tiny_agent(key_layer=1)
    ids, mask, last, cand = batch()
    W = agent.init_W(3, "cpu")
    assert W.shape == (3, 16, 4)
    _, W, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W)
    lg, _, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), W)
    lg.sum().backward()
    assert agent.key_proj.weight.grad.abs().sum() > 0 and agent.v_concept.grad.abs().sum() > 0
    with torch.no_grad():
        lg0, _, _ = agent.step(ids, mask, last, cand, torch.zeros(3, 3), agent.init_W(3, "cpu"))
    assert not torch.allclose(lg.detach(), lg0)  # a written memory changes the decision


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


def test_only_the_pointer_gate_lets_the_end_of_a_sentence_choose_between_two_tokens():
    static, agent = tiny_agent(), tiny_agent(gate_rank=4)
    agent.load_state_dict(static.state_dict(), strict=False)
    ids, mask, last, cand = batch()
    s, W0 = torch.zeros(3, 3), agent.init_W(3, "cpu")
    _, W_ref, _ = static.step(ids, mask, last, cand, s, W0)
    _, W, _ = agent.step(ids, mask, last, cand, s, W0)
    assert torch.equal(W, W_ref)  # starts as the plain gate
    h = torch.randn(1, 5, 32)
    h = torch.cat([h, h])
    h[1, 4] = torch.randn(32)  # same words, another ending
    keys = torch.eye(32)[:5].expand(2, 5, 32)  # one row of W per token: its norm is that token's share of the write

    def shares(a):
        with torch.no_grad():
            a.write_head.gate_tok.bias.fill_(20.0)  # every gate wide open (saturated)
        W, _ = a.write_head.write(h, keys, torch.ones(2, 5), torch.tensor([4, 4]), a.init_W(2, "cpu"))
        g = W[:, :5].norm(dim=-1)
        return g / g.sum(1, keepdim=True)

    a, b = shares(static)
    assert torch.allclose(a, b, atol=1e-4)
    shares(agent)[0, 0].backward()
    assert agent.write_head.point_k.weight.grad.abs().max() > 1e-3  # still learns although the gates are saturated
    with torch.no_grad():
        agent.write_head.point_k.weight.normal_(std=0.5)
        c, d = shares(agent)
    assert not torch.allclose(c, d, atol=1e-2)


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


def test_the_pooled_value_starts_as_the_last_token_value_and_ignores_padding():
    static, agent = tiny_agent(), tiny_agent(value_pool=True)
    agent.load_state_dict(static.state_dict(), strict=False)
    ids, mask, last, cand = batch()  # row 0 is padded from position 4
    s, W0 = torch.zeros(3, 3), agent.init_W(3, "cpu")
    _, W_ref, _ = static.step(ids, mask, last, cand, s, W0)
    _, W, _ = agent.step(ids, mask, last, cand, s, W0)
    assert torch.equal(W, W_ref)
    W.sum().backward()
    assert agent.write_head.pool_v.weight.grad.abs().sum() > 0
    with torch.no_grad():
        agent.write_head.pool_v.weight.normal_(std=0.5)
        agent.write_head.pool_a.weight.normal_(std=0.5)
        h, u = torch.randn(3, 6, 32), torch.randn(3, 6, 32)
        W1, _ = agent.write_head.write(h, u, mask.float(), last, W0)
        h[0, 4:] = 7.0
        W2, _ = agent.write_head.write(h, u, mask.float(), last, W0)
        h[1, 2] = 7.0
        W3, _ = agent.write_head.write(h, u, mask.float(), last, W0)
    assert torch.allclose(W1, W2) and not torch.allclose(W2[1], W3[1])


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


def test_the_erase_gate_adds_to_an_impression_without_wiping_it():
    static, agent = tiny_agent(), tiny_agent(erase_gate=1)
    agent.load_state_dict(static.state_dict(), strict=False)
    _, mask, last, _ = batch()
    h, u = torch.randn(3, 6, 32), torch.nn.functional.normalize(torch.randn(3, 6, 32), dim=-1)

    def write(a, W):  # the head alone: inside the LM an earlier memory also changes the states that are written from
        return a.write_head.write(h, u, mask.float(), last, W)[0]

    with torch.no_grad():
        first = write(static, agent.init_W(3, "cpu"))
        assert torch.equal(write(agent, agent.init_W(3, "cpu")), first)  # nothing to erase yet
        agent.write_head.erase.bias.fill_(30.0)
        assert torch.allclose(write(agent, first), write(static, first), atol=1e-6)
        agent.write_head.erase.bias.fill_(-30.0)
        assert torch.allclose(write(agent, first), 2 * first, atol=1e-6)


def test_whitened_keys_overlap_less_and_are_rebuilt_on_load(tmp_path):
    from dragonfly.npc.model import whitener

    torch.manual_seed(0)
    table = torch.randn(500, 32) * torch.linspace(0.1, 3, 32) + 2.0  # a shared offset and a few strong directions
    mean, root = whitener(table)

    def overlap(x):
        x = torch.nn.functional.normalize(x, dim=-1)
        return (x @ x.T)[~torch.eye(len(x), dtype=torch.bool)].square().mean().sqrt()

    assert overlap((table - mean) @ root) < 0.5 * overlap(table)
    agent = tiny_agent(key_whiten=True)
    assert not any(k.startswith("key_") for k in agent.heads_state_dict())
    ids, mask, last, cand = batch()
    s, W0 = torch.zeros(3, 3), agent.init_W(3, "cpu")
    with torch.no_grad():
        a = agent.step(ids, mask, last, cand, s, W0)[1]
        b = tiny_agent(key_whiten=True).step(ids, mask, last, cand, s, W0)[1]
        c = tiny_agent().step(ids, mask, last, cand, s, W0)[1]
    assert torch.equal(a, b) and not torch.allclose(a, c)


def test_route_loss_rewards_a_full_write_at_the_doers_name():
    from dragonfly.npc import village as V
    from dragonfly.npc.train import Encoder, route_loss

    class Words:
        def __call__(self, text, **kw):
            spans, i = [], 0
            for w in text.split():
                a = text.index(w, i); i = a + len(w); spans.append((a, i))
            return {"offset_mapping": spans, "input_ids": list(range(len(spans)))}

    enc = Encoder.__new__(Encoder)
    enc.tok, enc.device = Words(), "cpu"
    m = enc.doer_mask([V.Step(" Leo Hill hits Ann.", "event", name="Ann"), V.Step(" Leo Hill hits Ann.", "event", name="Leo Hill"),
                       V.Step(" Leo's son hits you.", "event"), V.Step(" Leo waves.", "neutral", name="Leo")], 5)
    assert m.tolist() == [[0, 0, 0, 1, 0], [1, 1, 0, 0, 0], [0] * 5, [0] * 5]
    g = torch.tensor([[0.1, 0.0, 0.0, 0.8, 0.0], [0.4, 0.5, 0.0, 0.0, 0.0], [0.9, 0, 0, 0, 0], [0.9, 0, 0, 0, 0]])
    good, wrong = route_loss(g, m), route_loss(g[:, [3, 4, 2, 0, 1]], m)
    assert good < 0.2 < 1 < wrong and route_loss(g * 0.3, m) > 1
    assert route_loss(g, torch.zeros_like(m)) == 0


def test_word_codes_are_unrelated_between_words_and_shared_by_spellings_of_one():
    from dragonfly.npc.model import same_word

    class Tok:
        words = ["Sam", "\u0120Sam", "Leo", "\u0120", "\u0120sam", "\u2581Leo"]

        def __len__(self):
            return len(self.words)

        def convert_ids_to_tokens(self, ids):
            return [self.words[i] for i in ids]

    assert same_word(Tok(), 8).tolist() == [0, 0, 2, 3, 4, 2, 6, 7]
    agent = tiny_agent(key_code=True)
    ids = torch.arange(64)[None]
    u = agent.static_key(ids, agent.embed(ids)[0])[0]
    o = (u @ u.T)[~torch.eye(64, dtype=torch.bool)]
    assert torch.allclose(u.norm(dim=-1), torch.ones(64)) and abs(o.mean()) < 0.02 and o.std() < 1.3 * 32**-0.5
    assert not any(k.startswith("key_") for k in agent.heads_state_dict())


def test_blind_writes_depend_on_the_text_alone_and_decisions_write_nothing():
    agent = tiny_agent(write_blind=True, gate_rank=4, erase_gate=1)
    ids, mask, last, cand = batch()
    s = torch.zeros(3, 3)
    with torch.no_grad():
        agent.v_concept.mul_(20)
        W = torch.randn(3, 32, 4) * 0.5  # a crowded memory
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
    from dragonfly.npc.static_key import TURNED

    for name, v in zip(("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN"), (0.5, 2.0, 0.5)):
        monkeypatch.setattr(V, name, v)
    assert all(V.attitude(list(acts)) == stance for acts, stance in TURNED.values())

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


def test_one_erase_number_per_dimension_can_keep_deeds_and_fade_hearsay():
    agent = tiny_agent(erase_gate=4)
    _, mask, last, _ = batch()
    h, u = torch.randn(3, 6, 32), torch.nn.functional.normalize(torch.randn(3, 6, 32), dim=-1)
    old = torch.randn(3, 32, 4)
    with torch.no_grad():
        agent.write_head.erase.bias.copy_(torch.tensor([-30.0, -30.0, 30.0, 30.0]))
        added = agent.write_head.write(h, u, mask.float(), last, torch.zeros_like(old))[0]
        new = agent.write_head.write(h, u, mask.float(), last, old)[0]
    assert torch.allclose((new - added)[..., :2], old[..., :2], atol=1e-5) and not torch.allclose((new - added)[..., 2:], old[..., 2:], atol=1e-2)

def test_the_exact_store_is_the_stance_rule_for_any_history(monkeypatch):
    import random

    from dragonfly.npc import village as V
    from dragonfly.npc.store import KINDS, NOTHING, ExactWriteHead, record_type

    assert KINDS == V.KINDS
    assert record_type("cheat") == (0, 1) and record_type("~kind") == (1, 0) and record_type("^violent") == (2, 2)
    assert record_type("") == (0, NOTHING)
    for name, v in zip(("LABEL_DECAY", "VIOLENT_WEIGHT", "MIXED_MARGIN"), (0.5, 2.0, 0.5)):
        monkeypatch.setattr(V, name, v)
    head, rng = ExactWriteHead(32, 8), random.Random(0)
    records = [s + k for s in ("", "~", "^") for k in KINDS] + [""]
    hist = [[rng.choice(records) for _ in range(6)] for _ in range(300)]
    r = torch.zeros(300, 8)
    for t in range(6):
        src, kind = torch.tensor([record_type(h[t]) for h in hist]).unbind(-1)
        add, forget = head.change(src, kind, torch.zeros(300, 2))
        r = r - forget * r + add
    weight = torch.tensor([1.0, 1.0, 2.0])
    total = (r[:, :3] + V.SECONDHAND["^"] * r[:, 3:6]) * weight  # heard / seen is `heard`; the weights sit in the read
    for h, (k, c, v) in zip(hist, total.tolist()):
        acts = [a for a in h if a]
        if not acts:
            assert k == c == v == 0
            continue
        top, e = max(k, c, v), 1e-5  # ties go to the more dangerous reading, as in village.attitude
        want = ("violent" if v >= top - e and v >= 1.5 * k - e else
                "kind" if v < top - e and c < top - e and k >= 1.5 * max(c, v) - e else "cheat")
        assert V.attitude(acts) == want, (acts, k, c, v)


def test_exact_store_writes_the_true_type_at_the_pointed_word_and_nothing_for_small_talk():
    kw = dict(exact_store=True, key_code=True, write_blind=True, concept_dim=8, code_dim=256, read_hidden=16)
    agent = tiny_agent(**kw)
    ids, mask, last, cand = batch()
    s, W0 = torch.zeros(3, 3), agent.init_W(3, "cpu")
    assert W0.shape == (3, 256, 8)
    record = torch.tensor([[0, 2], [1, 0], [0, 3]])  # a violent deed, a kind rumour, nothing
    with torch.no_grad():
        agent.write_head.gate_tok.weight.normal_(std=3.0)  # points clearly at one word
        _, W, g = agent.step(ids, mask, last, cand, s, W0, record=record)
        at = g.argmax(1)
        r = torch.stack([agent.static_key(ids, None)[i, at[i]] @ W[i] for i in range(3)])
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


def test_reading_all_sentences_at_once_gives_the_same_decisions_gradients_and_memories(monkeypatch):
    import random

    from dragonfly.npc import village as V
    from dragonfly.npc.train import Encoder, run_lives, run_lives_exact

    class Tok(CharTok):
        def __call__(self, text, add_special_tokens=True, return_tensors=None, padding=False, return_offsets_mapping=False):
            rows = [[1 + ord(c) % 60 for c in t] for t in ([text] if isinstance(text, str) else text)]
            if return_tensors:
                n = max(map(len, rows))
                return {"input_ids": torch.tensor([r + [0] * (n - len(r)) for r in rows]),
                        "attention_mask": torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])}
            one = {"input_ids": rows[0] if isinstance(text, str) else rows}
            return one | ({"offset_mapping": [(i, i + 1) for i in range(len(text))]} if return_offsets_mapping else {})

    monkeypatch.setattr(V, "KIN_DEEDS", 0.2)
    rng = random.Random(3)
    lives = [V.sample_life(rng, 6) for _ in range(4)]
    enc, got = Encoder(Tok(), "cpu", V.CANDS), []
    for fast in (False, True):
        agent = tiny_agent(exact_store=True, key_code=True, write_blind=True, concept_dim=8, code_dim=64, read_hidden=16)
        with torch.no_grad():
            agent.v_concept.mul_(20)
            agent.write_head.gate_tok.weight.normal_(std=0.3, generator=torch.Generator().manual_seed(1))
        W0 = torch.randn(4, 64, 8, generator=torch.Generator().manual_seed(2)) * 0.1
        out, W, *_ = (run_lives_exact(agent, enc, lives, W0) if fast else run_lives(agent, enc, lives, W=W0, grad=True, route=True))
        ce, n = 0.0, 0
        for logits, b, *_ in out:
            lab = b["label"] >= 0
            ce, n = ce + torch.nn.functional.cross_entropy(logits[lab], b["label"][lab], reduction="sum"), n + int(lab.sum())
        ce.backward()
        got.append((n, ce.detach(), W.detach(), {k: p.grad for k, p in agent.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}))
    (n0, ce0, Wa, ga), (n1, ce1, Wb, gb) = got
    assert n0 == n1 > 5 and torch.allclose(ce0, ce1, rtol=1e-4) and torch.allclose(Wa, Wb, atol=1e-5)
    assert ga.keys() == gb.keys() and {"v_concept", "write_head.gate_tok.weight", "state_matrix.L"} <= ga.keys()
    for k in ga:
        assert torch.allclose(ga[k], gb[k], rtol=1e-2, atol=1e-4), k

"""The exact statements of docs/math-model.md, checked against the code. If one fails, the document is out of date."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")

from dragonfly.npc.model import CausalWriteHead, NormedStateMatrix  # noqa: E402

D, K, T = 32, 4, 7


def head(**kw):
    torch.manual_seed(0)
    h = CausalWriteHead(D, K, **kw)
    for p in h.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return h.eval()


def sentence(B=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    h, u = (torch.randn(B, T, D, generator=g) for _ in range(2))
    return h, F.normalize(u, dim=-1), torch.ones(B, T), torch.full((B,), T - 1)


@torch.no_grad()
def test_a_write_is_affine_in_the_memory_and_never_expands_it():
    w = head(gate_rank=8, value_pool=True, erase_gate=K)
    h, u, mask, last = sentence()
    W = torch.randn(5, D, K)
    new, _, g = w.write(h, u, mask, last, W, share=True)
    written = w.write(h, u, mask, last, torch.zeros_like(W))[0]  # a v^T: what an empty memory gets
    e = torch.sigmoid(w.erase(F.rms_norm(h, (D,))[:, -1]))  # one number per memory dimension
    A = torch.einsum("bt,bti,btj->bij", g, u, u)
    assert torch.allclose(new, W - e[:, None] * (A @ W) + written, atol=1e-5)
    assert ((new - written).norm(dim=1) <= W.norm(dim=1) + 1e-5).all()
    assert (g.sum(1) <= 1 + 1e-5).all() and torch.linalg.matrix_norm(written).max() < 1


@torch.no_grad()
def test_a_stranger_reads_a_kernel_regression_on_the_people_known():
    w = head(erase_gate=K)
    h, _, mask, last = sentence(B=1)
    names = F.normalize(torch.randn(5, D) + 0.5, dim=1)
    W = torch.zeros(1, D, K)
    for i in range(20):
        W = w.write(h.roll(i, 1), names[torch.randint(5, (T,))][None], mask, last, W)[0]
    s = F.normalize(torch.randn(D) + 0.5, dim=0)
    known = names @ W[0]
    assert torch.allclose(s @ W[0], (names @ s) @ torch.linalg.solve(names @ names.T, known), atol=1e-5)


@torch.no_grad()
def test_repeating_one_sentence_ends_at_value_over_erase():
    w = head(erase_gate=K)
    h, u, mask, last = sentence(B=1)
    u = u[:, :1].expand(-1, T, -1)  # one person
    v = w.write(h, u, mask, last, torch.zeros(1, D, K), share=True)
    gamma, e = v[2].sum(), torch.sigmoid(w.erase(F.rms_norm(h, (D,))[:, -1]))
    W = torch.zeros(1, D, K)
    for _ in range(3000):
        W = w.write(h, u, mask, last, W)[0]
    assert torch.allclose(u[0, :1] @ W[0], (u[0, :1] @ v[0][0]) / gamma / e, atol=1e-5)


@torch.no_grad()
def test_only_the_pointer_lets_later_words_change_whose_name_gets_more():
    h, u, mask, last = sentence(B=64)
    h[:] = h[:1]
    h[:, -1] = torch.randn(64, D)  # the same words, 64 different endings
    W = torch.zeros(64, D, K)
    first = {}
    for rank in (0, 8):
        g = head(gate_rank=rank).write(h, u, mask, last, W, share=True)[2]
        first[rank] = (g[:, 1] > g[:, 3]).float().mean().item()
    assert first[0] in (0.0, 1.0) and 0.0 < first[8] < 1.0


@torch.no_grad()
def test_opposite_drives_differ_by_an_exactly_linear_term():
    m = NormedStateMatrix(D, 3, 4, 2, 16)
    s = torch.randn(6, 3)
    linear = m.phi[2].weight @ m.phi[0].weight
    assert torch.allclose(m.coeffs(s) - m.coeffs(-s), s @ linear.T, atol=1e-5)


@torch.no_grad()
def test_blind_writes_are_affine_in_the_memory_through_the_whole_model():
    from test_npc import batch, tiny_agent

    ids, mask, last, cand = batch()
    for blind in (True, False):
        agent = tiny_agent(gate_rank=4, erase_gate=4, write_blind=blind)
        for p in (agent.v_concept, agent.write_head.erase.weight, agent.write_head.point_k.weight):
            torch.nn.init.normal_(p)
        P, Q = torch.randn(2, 3, 32, 4)
        after = lambda W, s=0.0: agent.step(ids, mask, last, cand, torch.full((3, 3), s), W)[1]
        gap = (after(P + Q) - after(P) - after(Q) + after(0 * P)).abs().max()
        assert (gap < 1e-4) == blind
        assert torch.equal(after(P), after(P, 1.0))  # the drives never enter a write

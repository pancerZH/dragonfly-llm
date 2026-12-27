"""The exact statements of docs/math-model.md, checked against the code. If one fails, the document is out of date.
(Statements about the learned gates are checked at the git tag npc-learned-store.)"""

import itertools
import random

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")

from dragonfly.npc.model import NormedStateMatrix  # noqa: E402
from dragonfly.npc import village as V  # noqa: E402
from dragonfly.npc.store import ExactWriteHead, record_type  # noqa: E402

D, C, K, T = 32, 40, 8, 7


def head():
    torch.manual_seed(0)
    h = ExactWriteHead(D, K, rank=8, caution=-10.0)
    for p in h.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return h.eval()


def sentence(B=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    h, u = torch.randn(B, T, D, generator=g), torch.randn(B, T, C, generator=g)
    return h, F.normalize(u, dim=-1), torch.ones(B, T), torch.full((B,), T - 1)


@torch.no_grad()
def test_a_write_is_affine_in_the_memory():
    w = head()
    h, u, mask, last = sentence()
    record = torch.tensor([[0, 0], [1, 1], [2, 2], [0, 3], [2, 0]])
    W = torch.randn(5, C, K)
    new, g, _ = w.write(h, u, mask, last, W, record)
    free = w.read(h, mask, last)[3]
    add, forget = w.types(*record.unbind(-1), free)
    A = torch.einsum("bt,bti,btj->bij", g, u, u)
    a = torch.einsum("bt,bti->bi", g, u)
    assert torch.allclose(new, W - (A @ W) * forget[:, None] + a[:, :, None] * add[:, None], atol=1e-5)
    assert torch.equal(new[3], W[3])  # nothing happened


@torch.no_grad()
def test_a_stranger_reads_a_kernel_regression_on_the_people_known():
    w = head()
    h, _, mask, last = sentence(B=1)
    names = F.normalize(torch.randn(5, C) + 0.5, dim=1)
    W = torch.zeros(1, C, K)
    for i in range(20):
        W = w.write(h.roll(i, 1), names[torch.randint(5, (T,))][None], mask, last, W, torch.tensor([[i % 3, i % 3]]))[0]
    s = F.normalize(torch.randn(C) + 0.5, dim=0)
    known = names @ W[0]
    assert torch.allclose(s @ W[0], (names @ s) @ torch.linalg.solve(names @ names.T, known), atol=1e-4)


@torch.no_grad()
def test_crosstalk_grows_with_the_people_known_and_not_with_what_happens():
    """3.1: once everybody is known, the error of an impression is N/d * var / (1 + keep), after any number of events."""
    torch.manual_seed(0)
    n, d, w = 40, 2048, ExactWriteHead(D, K)
    names = (torch.randint(0, 2, (n, d)) * 2.0 - 1.0) * d**-0.5
    W, alone, errors = torch.zeros(1, d, K), torch.zeros(n, K), []
    for i in range(6000):
        m = torch.randint(n, (1,))
        deed = torch.tensor([0]), torch.randint(3, (1,)), torch.zeros(1, K - 6)
        W += w.delta(names[m][None], torch.ones(1, 1), *deed, W)
        alone[m] += w.change(*deed, alone[m][None])[0]
        errors.append((names @ W[0] - alone).square().sum(1).mean())
    e = torch.stack(errors)
    law = n / d * (2 / 3) / (1 - w.keep**2) / (1 + w.keep)
    assert e[1000:2000].mean() == pytest.approx(law, rel=0.2) and e[-1000:].mean() == pytest.approx(law, rel=0.2)


@torch.no_grad()
def test_repeating_one_kind_of_news_ends_at_its_size_over_what_is_forgotten():
    w = ExactWriteHead(D, K)
    for source, size in ((0, 1.0), (1, w.heard), (2, 1.0)):
        r = torch.zeros(1, K)
        for _ in range(60):
            r = r + w.change(torch.tensor([source]), torch.tensor([1]), torch.zeros(1, K - 6), r[None])[0]
        assert torch.allclose(r[0, 1 + 3 * (source > 0)], torch.tensor(size / (1 - w.keep)))


@torch.no_grad()
def test_later_words_can_change_whose_name_is_written_to():
    w = head()
    h, u, mask, last = sentence(B=64)
    h[:] = h[:1]
    h[:, -1] = torch.randn(64, D)  # the same words, 64 different endings
    who = w.read(h, mask, last)[0]
    assert 0.0 < (who[:, 1] > who[:, 3]).float().mean().item() < 1.0
    w.point_k.weight.zero_()  # without the pointer the order of two earlier words is settled before the ending
    who = w.read(h, mask, last)[0]
    assert (who[:, 1] > who[:, 3]).float().mean().item() in (0.0, 1.0)


@torch.no_grad()
@pytest.mark.parametrize("keep", [0.3, 0.5, 0.9])
def test_the_six_numbers_decide_like_the_stance_rule_after_any_history(monkeypatch, keep):
    """3.7: the rule's sums are weight * (own + 0.7 * second-hand), whatever the keep: how to act on the numbers does not depend on
    it. Histories within rounding of a tie are left out."""
    for name, v in (("LABEL_DECAY", keep), ("VIOLENT_WEIGHT", 2.0), ("MIXED_MARGIN", 0.5)):
        monkeypatch.setattr(V, name, v)
    rng, w, compared = random.Random(0), ExactWriteHead(D, K, keep=keep), 0
    for _ in range(2000):
        acts, r = [rng.choice(["", "~", "^"]) + rng.choice(V.KINDS) for _ in range(rng.randint(1, 8))], torch.zeros(1, K)
        for a in acts:
            r = r + w.change(*(torch.tensor([x]) for x in record_type(a)), torch.zeros(1, K - 6), r[None])[0]
        k, c, v = (torch.tensor([1.0, 1.0, 2.0]) * (r[0, :3] + 0.7 * r[0, 3:6])).tolist()
        if min(abs(k - 1.5 * c), abs(k - 1.5 * v), abs(v - 1.5 * k), abs(v - c), abs(v - k)) < 1e-4:
            continue
        stance = "violent" if v >= max(k, c) and v >= 1.5 * k else "kind" if k > max(c, v) and k >= 1.5 * max(c, v) else "cheat"
        assert stance == V.attitude(acts), acts
        compared += 1
    assert compared > 1000


def test_a_concept_needs_a_free_number_no_other_concept_uses():
    """6.6: what is left of a concept after 0, 1, 2, ... more deeds spans every free number it was written to, if these fade at
    different paces. So a linear reader that never takes one concept for the other has to look elsewhere."""
    pace = torch.tensor([0.7, 0.8, 0.9, 0.95], dtype=torch.double)
    left = lambda q: torch.stack([pace**m * torch.tensor(q, dtype=torch.double) for m in range(8)])  # noqa: E731
    rank = lambda x: int(torch.linalg.matrix_rank(x, rtol=1e-9))  # noqa: E731
    one, other, apart = left([1.0, -2.0, 0.5, 0.0]), left([1.0, 1.0, 0.0, 0.0]), left([0.0, 0.0, 0.0, 1.0])
    assert rank(one) == 3 and rank(torch.cat([one, other])) == 3  # orthogonal when written? no matter: nothing of `other` is its own
    assert rank(torch.cat([one, apart])) == 4


def test_the_pace_that_remembers_a_concept_best():
    """6.6: through m later deeds, keep^2 = m / (m + 1)."""
    keep = torch.linspace(0.01, 0.999, 990, dtype=torch.double)
    for m in (1, 4, 9, 19):
        snr = keep**m * (1 - keep**2).sqrt()
        assert abs(float(keep[snr.argmax()]) - (m / (m + 1)) ** 0.5) < 2e-3
        assert float(snr.max()) >= (2.718281828 * (m + 1)) ** -0.5


def test_a_misread_sentence_costs_a_count_no_less_than_a_switch_when_asked_whether_it_ever_happened():
    """7.2: with one keep a count is never below a switch; one misreading within L sentences is enough for "yes", 1 - (1 - eps)^L,
    less when misreadings come in runs; the error of a count has mean eps and variance (1 - keep) / (1 + keep) of one reading's."""
    keep, eps, L, T = 0.9, 0.05, 6, 12
    read = torch.tensor(list(itertools.product((0.0, 1.0), repeat=T)), dtype=torch.double)  # every way to misread T quiet sentences
    share = (eps**read * (1 - eps) ** (1 - read)).prod(1)
    ages = keep ** torch.arange(T - 1, -1, -1, dtype=torch.double)
    count, switch, line = read @ ages, (read * ages).amax(1), keep ** (L - 0.5)
    assert (count >= switch - 1e-12).all()
    alone = 1 - (1 - eps) ** L
    assert abs(float(share[switch >= line].sum()) - alone) < 1e-12 and share[count >= line].sum() >= alone - 1e-12
    after = eps * 0.5 / (1 - eps)  # after a quiet sentence read right, when half of the misreadings are followed by another
    assert eps < 1 - (1 - eps) * (1 - after) ** (L - 1) < alone < eps * L
    mean = float(share @ count)
    assert abs(mean - eps * (1 - keep**T) / (1 - keep)) < 1e-12  # keep^T: the start is empty
    var = float(share @ (count - mean) ** 2) * (1 - keep) ** 2
    assert abs(var - (1 - keep) / (1 + keep) * (1 - keep ** (2 * T)) * eps * (1 - eps)) < 1e-12


def test_a_squashed_write_passes_small_differences_on_and_only_a_full_one_smooths_them():
    """6.6: the derivative of y / sqrt(1 + |y|^2)."""
    squash = lambda y: y / (1 + (y**2).sum()).sqrt()  # noqa: E731
    for size in (0.0, 1.0, 20.0):
        y = F.normalize(torch.randn(4, dtype=torch.double), dim=0) * size
        s = (1 + size**2) ** 0.5
        J = torch.autograd.functional.jacobian(squash, y)
        assert torch.allclose(J, (torch.eye(4, dtype=torch.double) - y.outer(y) / s**2) / s)
        assert torch.allclose(torch.linalg.eigvalsh(J), torch.tensor([s**-3, *[1 / s] * 3], dtype=torch.double))


def test_new_numbers_leave_the_old_answers_alone_and_old_answers_as_targets_pull_nowhere():
    """6.6: without a way from the old numbers into the new directions, whoever has none of the new ones is read as before, whatever
    their read becomes. And cross-entropy pulls by p - y: by nothing only if the target is what the model says already."""
    from test_npc import tiny_agent

    agent = tiny_agent(concept_dim=9)
    r = torch.randn(5, 9) * (torch.arange(9) < 6)
    with torch.no_grad():
        agent.read_b[:, :6].normal_()
        before = agent.impression(r) @ agent.v_concept
        agent.v_concept[6:].normal_()
        agent.read_a.weight[:, 6:].normal_()
        assert torch.equal(agent.impression(r) @ agent.v_concept, before)
        agent.read_b[:, 6:].normal_()
        assert not torch.allclose(agent.impression(r) @ agent.v_concept, before)
    z, y = torch.randn(4, 3, dtype=torch.double, requires_grad=True), torch.eye(3, dtype=torch.double)[[0, 1, 2, 0]]
    p = z.softmax(1).detach()
    for target in (y, p):
        pull, = torch.autograd.grad(F.cross_entropy(z, target, reduction="sum"), z)
        assert torch.allclose(pull, p - target, atol=1e-12)


def test_six_marks_are_the_six_slots_but_for_one_rule():
    """6.8: with a mark for each kind done to you and each kind seen, the counts are the store's numbers, but what is only seen also fades the deeds."""
    n, T = 200, 12
    slots, marks = ExactWriteHead(4, 6, keep=0.8), ExactWriteHead(4, 12, keep=0.8, copies=0, update="marks")
    source, kind = 2 * torch.randint(0, 2, (n, T)), torch.randint(0, 3, (n, T))
    source[: n // 2] = source[: n // 2].sort(1, descending=True)[0]  # here nothing is seen after the first deed
    r, m = torch.zeros(n, 6), torch.zeros(n, 12)
    for s, k in zip(source.T, kind.T):
        b = F.one_hot(k + 3 * (s > 0), 6).float()
        r = r + slots.change(s, k, b[:, :0], r[:, None])[:, 0]
        m = m + marks.change(*marks.told(None, b), b, m[:, None])[:, 0]
    assert torch.allclose(m[:, 3:6], r[:, 3:], atol=1e-5) and torch.allclose(m[: n // 2, :6], r[: n // 2], atol=1e-5)
    assert (m[n // 2:, :3] <= r[n // 2:, :3] + 1e-5).all() and not torch.allclose(m[n // 2:, :3], r[n // 2:, :3], atol=1e-2)


def test_only_a_permutation_maps_marks_to_marks():
    """6.8: no other linear map takes the 0/1 vectors one to one onto themselves, so every mark has a meaning of its own."""
    from itertools import product

    n = 3
    cube, found = torch.tensor(list(product((0, 1), repeat=n))), []
    for T in product((-1, 0, 1), repeat=n * n):
        T = torch.tensor(T).view(n, n)
        if {tuple(v) for v in (cube @ T.T).tolist()} == {tuple(v) for v in cube.tolist()}:
            found.append(T)
    assert len(found) == 6 and all((T.sum(0) == 1).all() and (T.sum(1) == 1).all() and T.min() == 0 for T in found)


def test_the_stances_are_not_all_convex_regions():
    """No linear reader of (kind, cheat, violent) sums can be the stance rule: two records that call for avoiding add up to
    one that calls for fleeing."""

    def stance(k, c, v):  # village.attitude on weighted sums, margin 0.5
        return "flee" if v >= max(k, c) and v >= 1.5 * k else "greet" if k > max(c, v) and k >= 1.5 * max(c, v) else "avoid"

    a, b = (1.0, 0.0, 1.4), (0.0, 1.0, 0.95)
    assert stance(*a) == stance(*b) == "avoid" and stance(*(x + y for x, y in zip(a, b))) == "flee"


@torch.no_grad()
def test_opposite_drives_differ_by_an_exactly_linear_term():
    m = NormedStateMatrix(D, 3, 4, 2, 16)
    s = torch.randn(6, 3)
    linear = m.phi[2].weight @ m.phi[0].weight
    assert torch.allclose(m.coeffs(s) - m.coeffs(-s), s @ linear.T, atol=1e-5)


@torch.no_grad()
def test_writes_are_affine_in_the_memory_through_the_whole_model():
    from test_npc import batch, tiny_agent

    ids, mask, last, cand = batch()
    agent = tiny_agent()
    torch.nn.init.normal_(agent.v_concept)
    P, Q = torch.randn(2, 3, 64, 8)
    after = lambda W, s=0.0: agent.step(ids, mask, last, cand, torch.full((3, 3), s), W)[1]
    assert (after(P + Q) - after(P) - after(Q) + after(0 * P)).abs().max() < 1e-4
    assert torch.equal(after(P), after(P, 1.0))  # the drives never enter a write

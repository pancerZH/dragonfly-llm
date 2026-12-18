"""Core invariant and integration tests for dragonfly."""

from __future__ import annotations

import torch

from dragonfly import DragonflyAgent, DragonflyConfig, metabolic_write_weight


def _tiny_cfg(**overrides) -> DragonflyConfig:
    base = dict(
        vocab_size=64,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        d_model=64,
        d_ff=128,
        max_seq_len=64,
        split_layer=0,
        concept_dim=8,
        state_dim=2,
        state_channels=3,
        state_rank=4,
        fb_dim=2,
        action_dim=5,
    )
    base.update(overrides)
    return DragonflyConfig(**base)


def test_neutral_state_exact_identity():
    agent = DragonflyAgent(_tiny_cfg()).eval()
    h = torch.randn(4, 12, 64)
    s0 = torch.zeros(4, 2)
    assert float(agent.state_matrix.coeffs(s0).abs().max().item()) == 0.0
    assert torch.equal(agent.state_matrix(h, s0), h)


def test_write_invariant_to_internal_state_and_bounded():
    torch.manual_seed(0)
    for k in (4, 8):
        agent = DragonflyAgent(_tiny_cfg(concept_dim=k)).eval()
        x0 = torch.randn(3, 16, 64) * 0.02
        W0 = agent.init_W(3, "cpu")
        s_a = torch.tensor([[-0.5, 0.2]] * 3)
        s_b = torch.tensor([[0.6, -0.4]] * 3)
        lg_a, W_a, diag_a = agent.forward_embeds(x0, s_a, W0, write=True, return_diag=True)
        lg_b, W_b, _ = agent.forward_embeds(x0, s_b, W0, write=True, return_diag=True)

        # Fact before drive: identical W_next across internal states, different logits
        assert torch.allclose(W_a, W_b, atol=0.0, rtol=0.0)
        assert not torch.allclose(lg_a, lg_b, atol=1e-6)
        # Dimension-invariant spherical bound & contractive write gate
        assert float(diag_a["v"].norm(dim=-1).max().item()) < 1.0
        assert float(diag_a["g"].sum(dim=-1).max().item()) <= 1.0 + 1e-6
        assert float(diag_a["g_raw_sum"].item()) > 0.0


def test_joint_bptt_gradients_and_zero_ood_drift():
    torch.manual_seed(1)
    for key_mode in ("x0", "l1_proj"):
        cfg = _tiny_cfg(key_mode=key_mode, tied_action_ids=(1, 2, 3, 4), action_dim=4)
        agent = DragonflyAgent(cfg)
        opt_muon, opt_adam = agent.make_optimizers()
        init_emb = agent.base.tok_emb.weight.detach().clone()

        codes = torch.randint(5, 20, (2, 4, 10))
        r_phys = torch.randn(2, 4, 2)
        states = torch.randn(2, 4, 2) * 0.5
        targets = torch.randint(0, 4, (2, 4))

        W = agent.init_W(2, "cpu")
        loss = torch.tensor(0.0)
        for t in range(4):
            x0 = agent.embed_tokens(codes[:, t], r_phys=r_phys[:, t], fb_pos=-2)
            lg, W, diag = agent.forward_embeds(x0, states[:, t], W, write=True, return_diag=True)
            loss = loss + torch.nn.functional.cross_entropy(lg, targets[:, t]) + 0.01 * diag["g_raw_sum"]
        loss.backward()

        assert agent.v_concept.grad.abs().sum().item() > 0
        assert agent.write_head.v_proj.weight.grad.abs().sum().item() > 0
        assert agent.write_head.gate_proj.weight.grad.abs().sum().item() > 0
        assert agent.state_matrix.R.grad.abs().sum().item() > 0
        assert agent.fb_proj.weight.grad.abs().sum().item() > 0

        # Untouched OOD tokens (>= 20) have exact zero gradient and zero weight drift after step
        assert float(agent.base.tok_emb.weight.grad[20:].abs().max().item()) == 0.0
        opt_muon.step()
        opt_adam.step()
        assert torch.equal(agent.base.tok_emb.weight.detach()[20:], init_emb[20:])


def test_metabolic_schedule_and_checkpoint_roundtrip(tmp_path):
    assert metabolic_write_weight(0) == 0.0
    assert metabolic_write_weight(499) == 0.0
    assert abs(metabolic_write_weight(999) - 0.01) < 1e-9
    assert metabolic_write_weight(2000) == 0.01

    cfg = _tiny_cfg(tied_action_ids=(1, 2, 3, 4))
    agent = DragonflyAgent(cfg)
    ckpt = tmp_path / "dragonfly.pt"
    agent.save_checkpoint(ckpt, meta={"tag": "clean-start"})
    loaded, meta = DragonflyAgent.load_checkpoint(ckpt, device="cpu")
    assert loaded.cfg == cfg
    assert meta["tag"] == "clean-start"

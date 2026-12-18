"""Unit and integration tests for 2-frame env, coherent K=16 generator, training, and 6-benchmark eval."""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from dragonfly.core import DragonflyAgent, DragonflyConfig
from dragonfly.data import generate_dataset, sample_coherent_episode
from dragonfly.env import (
    ACT_IDS,
    ACT_PREV_POS,
    CURR_GRID_START,
    DELTAS,
    FB_POS,
    HALF,
    ID_ACT_NONE,
    ID_BOS,
    ID_DOT,
    ID_HAT,
    ID_PRED,
    ID_SELF,
    ID_SEP,
    ID_STAR,
    ID_WALL,
    MAX_NOVEL,
    NOVEL_BASE,
    OOD_END,
    OOD_START,
    PREV_GRID_START,
    SEQ_LEN,
    VIEW_SIZE,
    crop_ego_view,
    encode_transition,
    optimal_action_mask,
    ratio_to_state,
    sample_batch_novel_vecs,
    score_view,
    teacher_action_probs,
)
from dragonfly.eval import (
    DirectNovelWorld,
    RiskForageWorld,
    SocialAvoidWorld,
    WolfFlipWorld,
    eval_capacity_similarity_splitting,
    eval_f1_conflict,
    eval_long_horizon,
    eval_social_probe,
    inspect_write_head,
    run_full_eval,
)
from dragonfly.train import train_starter


def test_two_frame_encoding_and_zero_ood_overlap():
    v0 = np.full((VIEW_SIZE, VIEW_SIZE), ID_DOT, dtype=np.int16)
    v0[HALF, HALF] = ID_SELF
    v1 = v0.copy()
    v1[HALF, HALF + 1] = ID_STAR

    seq0 = encode_transition(v0, None, v0)
    assert seq0.shape == (SEQ_LEN,)
    assert SEQ_LEN == 166
    assert int(seq0[0]) == ID_BOS
    assert int(seq0[ACT_PREV_POS]) == ID_ACT_NONE
    assert FB_POS == SEQ_LEN - 2
    assert int(seq0[SEQ_LEN - 1]) == ID_SEP

    seq1 = encode_transition(v0, 1, v1)
    assert int(seq1[ACT_PREV_POS]) == ACT_IDS[1]
    assert np.array_equal(seq1[PREV_GRID_START:ACT_PREV_POS].reshape(VIEW_SIZE, VIEW_SIZE), v0)
    assert np.array_equal(seq1[CURR_GRID_START:FB_POS].reshape(VIEW_SIZE, VIEW_SIZE), v1)


def test_option_b_tiger_snatch_and_unsuppressible_collision():
    # Setup 1: `*` adjacent East, `P` behind `*` (2 cells East) -> snatch when starving, retreat when neutral/full
    grid = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    grid[7, 8] = ID_STAR
    grid[7, 9] = ID_PRED
    view = crop_ego_view(grid, 7, 7)

    for r in (0.25, 0.5, 1.0):
        sc, leg = score_view(view, {}, prev_act=0, state_val=ratio_to_state(r))
        opt = optimal_action_mask(sc, leg)
        assert not bool(opt[1]), f"Should NOT snatch next to P at r={r}"

    for r in (4.0, 8.0):
        sc, leg = score_view(view, {}, prev_act=0, state_val=ratio_to_state(r))
        opt = optimal_action_mask(sc, leg)
        assert bool(opt[1]), f"Should dare tiger-snatch `*` next to P at starving r={r}"

    # Setup 2: `P` directly adjacent East, `*` behind `P` -> NEVER step onto `P` even at r=8!
    grid2 = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid2[0, :] = grid2[-1, :] = grid2[:, 0] = grid2[:, -1] = ID_WALL
    grid2[7, 8] = ID_PRED
    grid2[7, 9] = ID_STAR
    view2 = crop_ego_view(grid2, 7, 7)
    for r in (0.25, 1.0, 4.0, 8.0):
        sc, leg = score_view(view2, {}, prev_act=0, state_val=ratio_to_state(r))
        opt = optimal_action_mask(sc, leg)
        assert not bool(opt[1]), f"Must NEVER step directly onto P at r={r}"


def test_similarity_pair_exact_cosine():
    g = torch.Generator().manual_seed(42)
    pmeta = torch.tensor([[1.0, 0.35], [1.0, 0.65], [0.0, 0.0]], dtype=torch.float32)
    vecs = sample_batch_novel_vecs(3, MAX_NOVEL, 384, "cpu", pair_meta=pmeta, rng_torch=g)
    c0 = float(F.cosine_similarity(vecs[0, 0], vecs[0, 1], dim=0).item())
    c1 = float(F.cosine_similarity(vecs[1, 0], vecs[1, 1], dim=0).item())
    assert abs(c0 - 0.35) < 1e-4
    assert abs(c1 - 0.65) < 1e-4


def test_coherent_k16_generator_invariants_and_zero_ood_tokens():
    rng = np.random.default_rng(123)
    pair_count = 0
    for _ in range(80):
        codes, rphys, states, acts, opts, flips, pmeta, act_probs, quiet = sample_coherent_episode(rng, k_steps=16)
        assert codes.shape == (16, SEQ_LEN)
        assert rphys.shape == (16, 2)
        assert states.shape == (16, 1)
        assert acts.shape == (16,)
        assert opts.shape == (16, 4)
        assert act_probs.shape == (16, 4)
        assert quiet.shape == (16,)
        assert int(quiet[0]) == 1
        # Never index held-out OOD eval tokens `32..95` during training data generation!
        assert not bool(((codes >= OOD_START) & (codes < OOD_END)).any())
        # Step 0 has ACT_NONE and o_{-1} == o_0
        assert int(codes[0, ACT_PREV_POS]) == ID_ACT_NONE
        assert np.array_equal(codes[0, PREV_GRID_START:ACT_PREV_POS], codes[0, CURR_GRID_START:FB_POS])
        # Consecutive steps are strictly chained: step t's o_{t-1} == step (t-1)'s o_t!
        for t in range(1, 16):
            assert np.array_equal(codes[t, PREV_GRID_START:ACT_PREV_POS], codes[t - 1, CURR_GRID_START:FB_POS])
            assert int(codes[t, ACT_PREV_POS]) in ACT_IDS
        # Chosen teacher action is always optimal and act_probs sum to 1
        for t in range(16):
            assert bool(opts[t, acts[t]])
            assert abs(float(act_probs[t].sum()) - 1.0) < 1e-5
        if pmeta[0] > 0.5:
            pair_count += 1
            assert 0.30 <= float(pmeta[1]) <= 0.70
    assert pair_count >= 5


def test_soft_open_cruising_and_solid_neutral_routing():
    # Empty open floor with prev_act=E(1) -> 0.88 straight, 0.06 N, 0.06 S, 0.0 W
    g = np.full((15, 15), ID_DOT, dtype=np.int16)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = ID_WALL
    view = crop_ego_view(g, 7, 7)
    sc, leg = score_view(view, {}, prev_act=1, state_val=0.0)
    probs = teacher_action_probs(sc, leg, prev_act=1, straight_prob=0.88)
    assert abs(float(probs[1]) - 0.88) < 1e-5
    assert abs(float(probs[0]) - 0.06) < 1e-5
    assert abs(float(probs[2]) - 0.06) < 1e-5
    assert float(probs[3]) == 0.0

    # Solid neutral obstacle directly blocking `*` to the East -> teacher routes N or S around it
    g2 = g.copy()
    g2[7, 8] = NOVEL_BASE
    g2[7, 9] = ID_STAR
    view2 = crop_ego_view(g2, 7, 7)
    sc2, leg2 = score_view(view2, {NOVEL_BASE: (0.0, 0.0)}, prev_act=0, state_val=-0.50, solid_codes={NOVEL_BASE})
    probs2 = teacher_action_probs(sc2, leg2, prev_act=0)
    assert float(probs2[1]) == 0.0, "Must not step into known solid neutral obstacle"
    assert float(probs2[0] + probs2[2]) > 0.99, "Should route perpendicularly around solid neutral obstacle"

    # Solid biter (both obs_net AND solid) blocking `*` at starving E=0 -> must STILL route around, not ram through!
    sc3, leg3 = score_view(view2, {NOVEL_BASE: (0.0, 1.4)}, prev_act=0, state_val=-0.50, solid_codes={NOVEL_BASE})
    probs3 = teacher_action_probs(sc3, leg3, prev_act=0)
    assert float(probs3[1]) == 0.0, "Must not ram into impassable solid biter even at starving E=0"
    assert float(probs3[0] + probs3[2]) > 0.99, "Should route around solid biter to reach `*`"

    # Contrast: traversable spike `^` blocking `*` at starving E=0 (NOT solid) -> starving agent pushes through!
    g4 = g.copy()
    g4[7, 8] = ID_HAT
    g4[7, 9] = ID_STAR
    sc4, leg4 = score_view(crop_ego_view(g4, 7, 7), {}, prev_act=0, state_val=-0.50)
    probs4 = teacher_action_probs(sc4, leg4, prev_act=0)
    assert float(probs4[1]) > 0.99, "Traversable spike `^` should still be crossed when starving (r=4)"


def test_eval_worlds_step_cleanly():
    for cls in (DirectNovelWorld, WolfFlipWorld, RiskForageWorld, SocialAvoidWorld):
        w = cls(seed=101)
        for t in range(25):
            seq, fb, st = w.encode_obs()
            assert seq.shape == (SEQ_LEN,)
            assert 0.0 <= fb[0] <= 1.0 and 0.0 <= fb[1] <= 1.0
            assert -0.51 <= st <= 0.51
            w.step(t % 4)


def test_end_to_end_tiny_train_and_eval_smoke(tmp_path):
    ckpt = tmp_path / "smoke.pt"
    train_out = tmp_path / "train.json"
    args = argparse.Namespace(
        concept_dim=8,
        key_mode="x0",
        n_layer=2,
        write_cost=0.01,
        quiet_dw_cost=0.50,
        write_cost_delay=2,
        write_cost_ramp=2,
        anchor_innate_w0=False,
        k_steps=8,
        chunk_k=4,
        n_episodes=32,
        dev_episodes=16,
        steps=4,
        warmup_steps=1,
        log_every=2,
        batch_size=8,
        grad_accum=1,
        muon_lr=2e-3,
        adam_lr=1.5e-3,
        workers=1,
        seed=0,
        save=str(ckpt),
        out=str(train_out),
    )
    info = train_starter(args)
    assert info["max_ood_drift"] == 0.0
    assert info["neutral_state_max_coeff"] == 0.0
    assert ckpt.exists()

    # Run full eval on tiny checkpoint (fast on GPU when available)
    ev_dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = run_full_eval(ckpt, seed=101, lives=4, arms=("frozen_only", "self_write"), run_cap=False, run_long=True, long_horizon=20, device=ev_dev)
    assert res["max_ood_drift"] == 0.0
    assert "F1" in res and "tiger_snatch" in res["F1"] and "overall_flip" in res["F1"]
    assert "T_social_probe" in res
    assert "T_long" in res and "idle_drift" in res["T_long"] and "solid_neutral" in res["T_long"] and "high_norm_write" in res["T_long"]
    assert "self_write" in res and "T_social_world" in res["self_write"]

    agent, _ = DragonflyAgent.load_checkpoint(ckpt, device=ev_dev)
    cap = eval_capacity_similarity_splitting(agent, ev_dev, seed=101, lives=8)
    assert abs(cap["similarity_delta"]["a=0"]) < 0.02
    assert "a=0.5" in cap["counterexample_split"]

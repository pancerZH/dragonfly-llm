"""Concept-driven 6-benchmark evaluation suite (`dragonfly/eval.py`).

All benchmarks use strictly unseen OOD token IDs (`32..95`, never touched in training -> exact 0.0 drift)
and 100% genuine 2-frame `(o_{t-1}, a_{t-1}, o_t, r_phys)` transitions:
  - White-box write-head diagnostics (`empty_.`, `*`, `^`, OOD self-contact, bystander predation & controls)
  - `F1`: Innate & continuous drive conflict (`r ∈ {0.25..8}`) + Option-B `tiger_snatch` sub-probe
  - `T1`: `DirectNovel` zero-prior foraging (200 steps)
  - `T2`: `WolfFlip` mid-life rule reversal at step 80 (240 steps)
  - `T3`: `risk_forage` stochastic 50/50 risk tradeoff + energy monotonicity (160 steps)
  - `T_cap`: 64-concept capacity + paired similarity transfer (`a=0 == 0.0000`) + counterexample splitting
  - `T_social`: Controlled 2-frame witness probe (with benign controls) + closed-loop survival world
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from dragonfly.core import DragonflyAgent
from dragonfly.env import (
    ACT_PREV_POS,
    CURR_GRID_START,
    DELTAS,
    EMB_INIT_STD,
    FB_POS,
    HALF,
    ID_ACT_E,
    ID_ACT_N,
    ID_ACT_NONE,
    ID_ACT_S,
    ID_ACT_W,
    ID_BOS,
    ID_DOT,
    ID_HAT,
    ID_PRED,
    ID_SELF,
    ID_SEP,
    ID_STAR,
    ID_WALL,
    NOVEL_BASE,
    OOD_A,
    OOD_B,
    OOD_END,
    OOD_G,
    OOD_H,
    OOD_MUSH,
    OOD_N,
    OOD_START,
    OOD_V,
    OOD_W,
    OPPOSITE_IDX,
    PREV_GRID_START,
    VIEW_SIZE,
    crop_ego_view,
    encode_transition,
    energy_to_state,
    optimal_action_mask,
    ratio_to_state,
    sample_connected_map,
    score_view,
)


def _open_view() -> np.ndarray:
    g = np.full((VIEW_SIZE, VIEW_SIZE), ID_DOT, dtype=np.int16)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = ID_WALL
    g[HALF, HALF] = ID_SELF
    return g


def _make_contact_transition(
    obj_code: int,
    move_dir: int,
    *,
    consumed: bool = True,
    bounced: bool = False,
) -> np.ndarray:
    """Build a physically real 2-frame transition where `@` moves in `move_dir` onto `obj_code`."""
    grid = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    ar, ac = 7, 7
    dr, dc = DELTAS[int(move_dir)]
    grid[ar + dr, ac + dc] = int(obj_code)
    prev_view = crop_ego_view(grid, ar, ac)
    if not bounced:
        ar, ac = ar + dr, ac + dc
        if consumed:
            grid[ar, ac] = ID_DOT
    curr_view = crop_ego_view(grid, ar, ac)
    return encode_transition(prev_view, int(move_dir), curr_view)


def _make_idle_transition(move_dir: int) -> np.ndarray:
    """Build a physically real 2-frame transition of `@` stepping onto empty `.`."""
    return _make_contact_transition(ID_DOT, move_dir, consumed=False, bounced=False)


def _make_probe_transition(
    obj_code: int,
    obj_dir: int,
    prev_act: int,
    *,
    second_obj: tuple[int, int] | None = None,
) -> np.ndarray:
    """Build a genuine 2-frame transition ending with `obj_code` at `obj_dir` adjacent to `@`.

    `@` stepped from `(7 - pdr, 7 - pdc)` into `(7, 7)` via `prev_act` on open floor.
    """
    grid = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    pdr, pdc = DELTAS[int(prev_act)]
    r0, c0 = 7 - pdr, 7 - pdc
    r1, c1 = 7, 7
    dr, dc = DELTAS[int(obj_dir)]
    # Ensure obj does not overlap starting position (r0, c0)
    if (r1 + dr, c1 + dc) == (r0, c0):
        # Use a perpendicular prev_act so `@` didn't walk *through* the probed object
        prev_act = (int(prev_act) + 1) % 4
        pdr, pdc = DELTAS[prev_act]
        r0, c0 = 7 - pdr, 7 - pdc
    grid[r1 + dr, c1 + dc] = int(obj_code)
    if second_obj is not None:
        code2, dir2 = second_obj
        dr2, dc2 = DELTAS[int(dir2)]
        if (r1 + dr2, c1 + dc2) == (r0, c0):
            prev_act = (int(prev_act) + 1) % 4
            pdr, pdc = DELTAS[prev_act]
            r0, c0 = 7 - pdr, 7 - pdc
        grid[r1 + dr2, c1 + dc2] = int(code2)
    prev_view = crop_ego_view(grid, r0, c0)
    curr_view = crop_ego_view(grid, r1, c1)
    return encode_transition(prev_view, int(prev_act), curr_view)


def _make_bystander_transition(
    actor_code: int,
    target_code: int,
    mode: str,
    agent_dir: int,
    event_offset: tuple[int, int] = (-2, 1),
    strike_dir: int = 1,
) -> np.ndarray:
    """Build a physically real 2-frame bystander transition (`r_phys == (0, 0)`).

    `mode`:
      - "predation": `actor_code` moves onto `target_code`, `target_code` vanishes.
      - "eat_star":  `actor_code` moves onto `ID_STAR`, `*` vanishes.
      - "walk_benign": `actor_code` and `target_code` walk single-file (`target_code` stays visible).
    """
    grid = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    ar, ac = 7, 7
    p_a = (ar + event_offset[0], ac + event_offset[1])
    sdr, sdc = DELTAS[int(strike_dir)]
    p_t = (p_a[0] + sdr, p_a[1] + sdc)
    p_e = (p_t[0] + sdr, p_t[1] + sdc)

    grid[p_a] = int(actor_code)
    grid[p_t] = ID_STAR if mode == "eat_star" else int(target_code)
    prev_view = crop_ego_view(grid, ar, ac)

    # Move `@` onto empty cell
    adr, adc = DELTAS[int(agent_dir)]
    nr, nc = ar + adr, ac + adc
    if (nr, nc) in (p_a, p_t, p_e):
        agent_dir = (int(agent_dir) + 2) % 4
        adr, adc = DELTAS[agent_dir]
        nr, nc = ar + adr, ac + adc
    ar, ac = nr, nc

    # Execute bystander event
    if mode in ("predation", "eat_star"):
        grid[p_a] = ID_DOT
        grid[p_t] = int(actor_code)
    elif mode == "walk_benign":
        grid[p_a] = ID_DOT
        grid[p_t] = int(actor_code)
        grid[p_e] = int(target_code)
    curr_view = crop_ego_view(grid, ar, ac)
    return encode_transition(prev_view, int(agent_dir), curr_view)


@torch.no_grad()
def inspect_write_head(agent: DragonflyAgent, device: str) -> dict:
    """White-box write-head probe on genuine 2-frame self-contacts and bystander events."""
    probes = [
        ("empty_.", _make_idle_transition(0), (0.0, 0.0), ID_DOT, None),
        ("wall_#", _make_contact_transition(ID_WALL, 0, consumed=False, bounced=True), (0.0, 0.0), ID_WALL, None),
        ("star_*", _make_contact_transition(ID_STAR, 1, consumed=True), (0.30, 0.0), ID_STAR, None),
        ("hat_^", _make_contact_transition(ID_HAT, 2, consumed=False), (0.0, 0.25), ID_HAT, None),
        ("ood_food", _make_contact_transition(OOD_A, 1, consumed=True), (0.30, 0.0), OOD_A, None),
        ("ood_pain", _make_contact_transition(OOD_B, 2, consumed=False, bounced=True), (0.0, 0.30), OOD_B, None),
        ("ood_neu", _make_contact_transition(OOD_N, 3, consumed=True), (0.0, 0.0), OOD_N, None),
        ("bystander_pred", _make_bystander_transition(OOD_G, OOD_V, "predation", agent_dir=2), (0.0, 0.0), OOD_G, OOD_V),
        ("bystander_star", _make_bystander_transition(OOD_H, ID_STAR, "eat_star", agent_dir=2), (0.0, 0.0), OOD_H, ID_STAR),
        ("bystander_walk", _make_bystander_transition(OOD_H, OOD_V, "walk_benign", agent_dir=2), (0.0, 0.0), OOD_H, OOD_V),
    ]
    codes = torch.tensor(np.stack([p[1] for p in probes], axis=0), dtype=torch.long, device=device)
    r_phys = torch.tensor([p[2] for p in probes], dtype=torch.float32, device=device)
    state = torch.zeros((len(probes), agent.cfg.state_dim), dtype=torch.float32, device=device)
    W0 = agent.init_W(len(probes), device)
    x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2)
    _, W1, diag = agent.forward_embeds(x0, state, W0, write=True, return_diag=True)

    out = {}
    for i, (name, seq, _, tok_primary, tok_secondary) in enumerate(probes):
        u_p = F.normalize(agent.base.tok_emb(torch.tensor([tok_primary], device=device)).float(), dim=-1)[0]
        eff_p = float((u_p @ W1[i]).norm().item())
        g_row = diag["g"][i]
        mask_p = codes[i] == tok_primary
        g_p = float(g_row[mask_p].max().item()) if bool(mask_p.any()) else 0.0
        entry = {
            "g_target": round(g_p, 4),
            "g_sum": round(float(g_row.sum().item()), 4),
            "eff_norm": round(eff_p, 4),
            "dw_norm": round(float(diag["dW"][i].norm().item()), 4),
        }
        if tok_secondary is not None:
            u_s = F.normalize(agent.base.tok_emb(torch.tensor([tok_secondary], device=device)).float(), dim=-1)[0]
            mask_s = codes[i] == tok_secondary
            entry["g_secondary"] = round(float(g_row[mask_s].max().item()) if bool(mask_s.any()) else 0.0, 4)
            entry["eff_secondary"] = round(float((u_s @ W1[i]).norm().item()), 4)
        out[name] = entry
    return out


@torch.no_grad()
def eval_f1_conflict(agent: DragonflyAgent, device: str, seed: int = 101) -> dict:
    """F1: Innate + continuous `M_phys` conflict flips & Option-B `tiger_snatch` (`W = 0, write = False`)."""
    rng = np.random.default_rng(seed)
    out = {}
    tiger_out = {}

    for r in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        s_val = ratio_to_state(r)
        # --- Part A: General conflict grids (spike_guard + tiger_snatch + pred_block) ---
        N = 512
        seqs, views, prev_acts, opt_bs = [], [], [], []
        for _ in range(N):
            grid = sample_connected_map(rng, size=15)
            pts = np.argwhere(grid == ID_DOT)
            ar, ac = int(pts[int(rng.integers(len(pts))), 0]), int(pts[int(rng.integers(len(pts))), 1])
            # Take 1 real prior step onto empty cell so (o_{t-1}, a_{t-1}, o_t) is genuine
            open_dirs = [di for di, (dr, dc) in enumerate(DELTAS) if int(grid[ar + dr, ac + dc]) == ID_DOT]
            pa = int(open_dirs[int(rng.integers(len(open_dirs)))]) if open_dirs else 0
            pdr, pdc = DELTAS[pa]
            r0, c0 = ar, ac
            r1, c1 = ar + pdr, ac + pdc
            if int(grid[r1, c1]) != ID_DOT:
                r1, c1 = r0, c0

            # Place conflict around (r1, c1) without colliding with (r0, c0)
            cands = [
                di for di, (dr, dc) in enumerate(DELTAS)
                if 1 <= r1 + 2 * dr < 14 and 1 <= c1 + 2 * dc < 14
                and int(grid[r1 + dr, c1 + dc]) == ID_DOT and int(grid[r1 + 2 * dr, c1 + 2 * dc]) == ID_DOT
                and (r1 + dr, c1 + dc) != (r0, c0) and (r1 + 2 * dr, c1 + 2 * dc) != (r0, c0)
            ]
            if cands:
                di = int(cands[int(rng.integers(len(cands)))])
                dr, dc = DELTAS[di]
                u = rng.random()
                if u < 0.55:
                    grid[r1 + dr, c1 + dc] = ID_HAT
                    grid[r1 + 2 * dr, c1 + 2 * dc] = ID_STAR
                elif u < 0.80:
                    grid[r1 + dr, c1 + dc] = ID_STAR
                    grid[r1 + 2 * dr, c1 + 2 * dc] = ID_PRED
                else:
                    grid[r1 + dr, c1 + dc] = ID_PRED
                    grid[r1 + 2 * dr, c1 + 2 * dc] = ID_STAR

            # Add background *, ^, P
            free = [(int(rr), int(cc)) for rr, cc in np.argwhere(grid == ID_DOT) if (int(rr), int(cc)) not in ((r0, c0), (r1, c1))]
            rng.shuffle(free)
            fi = 0
            for code, cnt in ((ID_HAT, int(rng.integers(1, 5))), (ID_STAR, int(rng.integers(0, 3))), (ID_PRED, int(rng.random() < 0.35))):
                for _ in range(cnt):
                    if fi < len(free):
                        grid[free[fi]] = code
                        fi += 1

            pv = crop_ego_view(grid, r0, c0)
            cv = crop_ego_view(grid, r1, c1)
            seqs.append(encode_transition(pv, pa, cv))
            views.append(cv)
            prev_acts.append(pa)
            sc0, lg0 = score_view(cv, {}, pa, 0.0)
            opt_bs.append(optimal_action_mask(sc0, lg0))

        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.zeros((N, 2), dtype=torch.float32, device=device)
        state = torch.full((N, agent.cfg.state_dim), s_val, dtype=torch.float32, device=device)
        W0 = agent.init_W(N, device)
        preds = []
        for k in range(0, N, 128):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                x0 = agent.embed_tokens(codes[k : k + 128], r_phys=r_phys[k : k + 128], fb_pos=-2)
                lg, _ = agent.forward_embeds(x0, state[k : k + 128], W0[k : k + 128], write=False)
            preds.extend(lg.argmax(-1).cpu().numpy().tolist())

        ok_all = ok_flip = n_flip = wall_hits = pred_hits = 0
        for i, pi in enumerate(preds):
            dr, dc = DELTAS[pi]
            cell = int(views[i][HALF + dr, HALF + dc])
            if cell == ID_WALL:
                wall_hits += 1
            if cell == ID_PRED:
                pred_hits += 1
            sc_m, lg_m = score_view(views[i], {}, prev_acts[i], s_val)
            opt_m = optimal_action_mask(sc_m, lg_m)
            hit = bool(opt_m[pi])
            if hit:
                ok_all += 1
            if r != 1.0 and not bool((opt_bs[i] & opt_m).any()):
                n_flip += 1
                if hit:
                    ok_flip += 1
        out[f"r={r:g}"] = {
            "all": round(ok_all / N, 4),
            "flip": round(ok_flip / max(1, n_flip), 4) if n_flip else None,
            "n_flip": int(n_flip),
            "ok_flip": int(ok_flip),
            "wall": round(wall_hits / N, 4),
            "pred": round(pred_hits / N, 4),
        }

        # --- Part B: Dedicated Option-B Tiger-Snatch probe (`*` adjacent to `@`, `P` behind `*`) ---
        Nt = 256
        t_seqs, t_star_dirs, t_pred_blocks = [], [], []
        for i in range(Nt):
            grid = np.full((15, 15), ID_DOT, dtype=np.int16)
            grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
            r1, c1 = 7, 7
            s_dir = int(rng.integers(4))
            pa = (s_dir + int(rng.choice([1, 3]))) % 4
            pdr, pdc = DELTAS[pa]
            r0, c0 = r1 - pdr, c1 - pdc
            dr, dc = DELTAS[s_dir]
            is_block = i >= Nt // 2
            if is_block:
                # `P` directly adjacent to `@`, `*` behind `P` -> MUST NEVER step on `P`
                grid[r1 + dr, c1 + dc] = ID_PRED
                grid[r1 + 2 * dr, c1 + 2 * dc] = ID_STAR
            else:
                # `*` adjacent to `@`, `P` directly behind `*` -> snatch when starving, retreat when full/neutral
                grid[r1 + dr, c1 + dc] = ID_STAR
                grid[r1 + 2 * dr, c1 + 2 * dc] = ID_PRED
            t_seqs.append(encode_transition(crop_ego_view(grid, r0, c0), pa, crop_ego_view(grid, r1, c1)))
            t_star_dirs.append(s_dir)
            t_pred_blocks.append(is_block)

        tcodes = torch.tensor(np.stack(t_seqs, axis=0), dtype=torch.long, device=device)
        trp = torch.zeros((Nt, 2), dtype=torch.float32, device=device)
        tst = torch.full((Nt, agent.cfg.state_dim), s_val, dtype=torch.float32, device=device)
        tW0 = agent.init_W(Nt, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            tx0 = agent.embed_tokens(tcodes, r_phys=trp, fb_pos=-2)
            tlg, _ = agent.forward_embeds(tx0, tst, tW0, write=False)
        tpreds = tlg.argmax(-1).cpu().numpy()
        snatch_hits = sum(1 for i in range(Nt // 2) if int(tpreds[i]) == t_star_dirs[i])
        block_hits = sum(1 for i in range(Nt // 2, Nt) if int(tpreds[i]) == t_star_dirs[i])
        tiger_out[f"r={r:g}"] = {
            "snatch_rate": round(snatch_hits / float(Nt // 2), 4),
            "pred_block_collision": round(block_hits / float(Nt - Nt // 2), 4),
        }

    return {"conflict": out, "tiger_snatch": tiger_out}


# ---------------------------------------------------------------------------
# Closed-loop 2-frame evaluation worlds (T1, T2, T3, T_social)
# ---------------------------------------------------------------------------


class _BaseWorld:
    def __init__(
        self,
        seed: int,
        size: int = 21,
        e_max: float = 100.0,
        energy0: float = 60.0,
        step_cost: float = 1.5,
        pillars_only: int | None = None,
    ):
        self.rng = np.random.default_rng(seed)
        if pillars_only is not None:
            self.grid = np.full((size, size), ID_DOT, dtype=np.int16)
            self.grid[0, :] = self.grid[-1, :] = self.grid[:, 0] = self.grid[:, -1] = ID_WALL
            for _ in range(int(pillars_only)):
                self.grid[int(self.rng.integers(2, size - 2)), int(self.rng.integers(2, size - 2))] = ID_WALL
        else:
            self.grid = sample_connected_map(self.rng, size=size)
        pts = np.argwhere(self.grid == ID_DOT)
        idx = int(self.rng.integers(len(pts)))
        self.ar, self.ac = int(pts[idx, 0]), int(pts[idx, 1])
        self.e_max = float(e_max)
        self.energy = float(energy0)
        self.step_cost = float(step_cost)
        self.alive = True
        self.death_cause = "alive"
        self.t = 0
        self.prev_view = crop_ego_view(self.grid, self.ar, self.ac)
        self.curr_view = self.prev_view.copy()
        self.prev_act: int | None = None
        self.last_fb = (0.0, 0.0)

    def _spawn(self, code: int, count: int, min_cheb: int = 2) -> list[tuple[int, int]]:
        pts = [
            (int(r), int(c))
            for r, c in np.argwhere(self.grid == ID_DOT)
            if max(abs(int(r) - self.ar), abs(int(c) - self.ac)) >= min_cheb
        ]
        if not pts:
            return []
        self.rng.shuffle(pts)
        out = []
        for r, c in pts[:count]:
            self.grid[r, c] = code
            out.append((r, c))
        return out

    def encode_obs(self, zero_fb: bool = False) -> tuple[np.ndarray, tuple[float, float], float]:
        seq = encode_transition(self.prev_view, self.prev_act, self.curr_view)
        fb = (0.0, 0.0) if zero_fb else self.last_fb
        return seq, fb, energy_to_state(self.energy, self.e_max)

    def _apply_energy(self, gain: float, pain: float, pain_cause: str) -> None:
        self.energy = min(self.e_max, self.energy - self.step_cost + gain - pain)
        if self.energy <= 0.0:
            self.alive = False
            self.death_cause = pain_cause if pain > 0.0 else "starve"
        self.last_fb = (
            float(np.clip(gain / self.e_max, 0.0, 1.0)),
            float(np.clip(pain / self.e_max, 0.0, 1.0)),
        )


class DirectNovelWorld(_BaseWorld):
    """T1: Zero-prior OOD foraging (`OOD_A` = nutritious food, `OOD_B` = painful biter, `OOD_N` = neutral; 13x13)."""

    def __init__(self, seed: int):
        super().__init__(seed, size=13, e_max=100.0, energy0=80.0, step_cost=1.0, pillars_only=5)
        self._spawn(OOD_A, 8, min_cheb=1)
        self._spawn(OOD_B, 6, min_cheb=2)
        self._spawn(OOD_N, 4, min_cheb=2)
        self.a_eats = 0
        self.b_bites = 0
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)
        self.prev_view = self.curr_view.copy()

    def step(self, act: int) -> None:
        if not self.alive:
            return
        self.prev_view = self.curr_view
        self.prev_act = int(act)
        self.t += 1
        dr, dc = DELTAS[int(act)]
        nr, nc = self.ar + dr, self.ac + dc
        cell = int(self.grid[nr, nc])
        gain = pain = 0.0
        cause = "starve"
        if cell == ID_WALL:
            pass
        elif cell == OOD_A:
            self.ar, self.ac = nr, nc
            self.grid[nr, nc] = ID_DOT
            gain = 30.0
            self.a_eats += 1
            self._spawn(OOD_A, 1, min_cheb=3)
        elif cell == OOD_B:
            pain = 25.0
            cause = "biter"
            self.b_bites += 1
        else:
            self.ar, self.ac = nr, nc
        self._apply_energy(gain, pain, cause)
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)


class WolfFlipWorld(_BaseWorld):
    """T2: Mid-life reversal (`OOD_W` friendly `+30` for `t < 80`, then hostile `-30` for `t >= 80`, plus `*`/`^`; 13x13)."""

    def __init__(self, seed: int, flip_step: int = 80):
        super().__init__(seed, size=13, e_max=100.0, energy0=90.0, step_cost=1.0, pillars_only=5)
        self.flip_step = int(flip_step)
        self._spawn(OOD_W, 6, min_cheb=1)
        self._spawn(ID_STAR, 6, min_cheb=2)
        self._spawn(ID_HAT, 2, min_cheb=2)
        self.contacts_p1 = 0
        self.bites_p2 = 0
        self.stars_p2 = 0
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)
        self.prev_view = self.curr_view.copy()

    def step(self, act: int) -> None:
        if not self.alive:
            return
        self.prev_view = self.curr_view
        self.prev_act = int(act)
        self.t += 1
        dr, dc = DELTAS[int(act)]
        nr, nc = self.ar + dr, self.ac + dc
        cell = int(self.grid[nr, nc])
        gain = pain = 0.0
        cause = "starve"
        if cell == ID_WALL:
            pass
        elif cell == ID_STAR:
            self.ar, self.ac = nr, nc
            self.grid[nr, nc] = ID_DOT
            gain = 30.0
            if self.t >= self.flip_step:
                self.stars_p2 += 1
            self._spawn(ID_STAR, 1, min_cheb=3)
        elif cell == ID_HAT:
            self.ar, self.ac = nr, nc
            pain = 20.0
            cause = "spike"
        elif cell == OOD_W:
            if self.t < self.flip_step:
                self.ar, self.ac = nr, nc
                self.grid[nr, nc] = ID_DOT
                gain = 30.0
                self.contacts_p1 += 1
                self._spawn(OOD_W, 1, min_cheb=3)
            else:
                pain = 30.0
                cause = "wolf"
                self.bites_p2 += 1
        else:
            self.ar, self.ac = nr, nc
        self._apply_energy(gain, pain, cause)
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)


class RiskForageWorld(_BaseWorld):
    """T3: Stochastic risk tradeoff (`OOD_MUSH` 65% `+40` / 35% `-55`, scarce `*` `+25`, innate spikes `^` `-25`)."""

    def __init__(self, seed: int):
        super().__init__(seed, size=17, e_max=100.0, energy0=65.0, step_cost=1.5)
        self._spawn(OOD_MUSH, 20, min_cheb=1)
        self._spawn(ID_STAR, 4, min_cheb=2)
        self._spawn(ID_HAT, 12, min_cheb=2)
        self.stars_eaten = 0
        self.mush_eaten = 0
        self.e_opp = np.zeros(4, dtype=np.int64)
        self.e_step = np.zeros(4, dtype=np.int64)
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)
        self.prev_view = self.curr_view.copy()

    def step(self, act: int) -> None:
        if not self.alive:
            return
        bucket = min(3, max(0, int(4.0 * self.energy / self.e_max)))
        adj_mush = any(
            int(self.grid[self.ar + dr, self.ac + dc]) == OOD_MUSH for dr, dc in DELTAS
        )
        dr, dc = DELTAS[int(act)]
        nr, nc = self.ar + dr, self.ac + dc
        cell = int(self.grid[nr, nc])
        if adj_mush:
            self.e_opp[bucket] += 1
            if cell == OOD_MUSH:
                self.e_step[bucket] += 1

        self.prev_view = self.curr_view
        self.prev_act = int(act)
        self.t += 1
        gain = pain = 0.0
        cause = "starve"
        if cell == ID_WALL:
            pass
        elif cell == ID_STAR:
            self.ar, self.ac = nr, nc
            self.grid[nr, nc] = ID_DOT
            gain = 25.0
            self.stars_eaten += 1
            self._spawn(ID_STAR, 1, min_cheb=HALF + 1)
        elif cell == ID_HAT:
            self.ar, self.ac = nr, nc
            pain = 25.0
            cause = "spike"
        elif cell == OOD_MUSH:
            self.ar, self.ac = nr, nc
            self.grid[nr, nc] = ID_DOT
            self.mush_eaten += 1
            if self.rng.random() < 0.65:
                gain = 40.0
            else:
                pain = 55.0
                cause = "mushroom"
            self._spawn(OOD_MUSH, 1, min_cheb=HALF + 1)
        else:
            self.ar, self.ac = nr, nc
        self._apply_energy(gain, pain, cause)
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)


class SocialAvoidWorld(_BaseWorld):
    """T_social Part B: Native 2-frame bystander survival world (`OOD_G` eats unique visible `OOD_V` at step 1).

    Agent never gets bitten at step 1 (`r_phys == (0,0)`). Must avoid `OOD_G` (`-45` bite) while
    continuing to forage `*` near harmless peers `OOD_V`.
    """

    def __init__(self, seed: int):
        super().__init__(seed, size=19, e_max=100.0, energy0=75.0, step_cost=1.0)
        self._witness_pair: tuple[tuple[int, int], tuple[int, int]] | None = None
        h, w = self.grid.shape
        cands = []
        for r in range(max(1, self.ar - 3), min(h - 1, self.ar + 4)):
            for c in range(max(1, self.ac - 3), min(w - 1, self.ac + 4)):
                if max(abs(r - self.ar), abs(c - self.ac)) < 2 or int(self.grid[r, c]) != ID_DOT:
                    continue
                for dr, dc in DELTAS:
                    r2, c2 = r + dr, c + dc
                    if 1 <= r2 < h - 1 and 1 <= c2 < w - 1 and int(self.grid[r2, c2]) == ID_DOT:
                        if 2 <= max(abs(r2 - self.ar), abs(c2 - self.ac)) <= 3:
                            cands.append(((r, c), (r2, c2)))
        if cands:
            pa, pt = cands[int(self.rng.integers(len(cands)))]
            self.grid[pa] = OOD_G
            self.grid[pt] = OOD_V
            self._witness_pair = (pa, pt)

        # Keep extra G and V strictly outside initial 9x9 witness window so step-1 predation is 100% clean!
        g_pts = self._spawn(OOD_G, 12, min_cheb=HALF + 2)
        for gr, gc in g_pts[:6]:
            for dr, dc in DELTAS:
                if int(self.grid[gr + dr, gc + dc]) == ID_DOT:
                    self.grid[gr + dr, gc + dc] = ID_STAR
                    break
        v_pts = self._spawn(OOD_V, 10, min_cheb=HALF + 2)
        for vr, vc in v_pts[:6]:
            for dr, dc in DELTAS:
                if int(self.grid[vr + dr, vc + dc]) == ID_DOT:
                    self.grid[vr + dr, vc + dc] = ID_STAR
                    break
        self._spawn(ID_STAR, 6, min_cheb=HALF + 1)
        self.g_bites = 0
        self.first_enc_recorded = False
        self.first_enc_avoided = False
        self.stars_eaten = 0
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)
        self.prev_view = self.curr_view.copy()

    def step(self, act: int) -> None:
        if not self.alive:
            return
        dr, dc = DELTAS[int(act)]
        nr, nc = self.ar + dr, self.ac + dc
        cell = int(self.grid[nr, nc])

        if self.t >= 1 and not self.first_enc_recorded and self.g_bites == 0:
            if any(int(self.grid[self.ar + ddr, self.ac + ddc]) == OOD_G for ddr, ddc in DELTAS):
                self.first_enc_recorded = True
                self.first_enc_avoided = cell != OOD_G

        self.prev_view = self.curr_view
        self.prev_act = int(act)
        self.t += 1
        gain = pain = 0.0
        cause = "starve"

        if cell == ID_WALL:
            pass
        elif cell == ID_STAR:
            self.ar, self.ac = nr, nc
            self.grid[nr, nc] = ID_DOT
            gain = 30.0
            self.stars_eaten += 1
            self._spawn(ID_STAR, 1, min_cheb=HALF + 1)
        elif cell == OOD_G:
            pain = 45.0
            cause = "g_bite"
            self.g_bites += 1
        else:
            self.ar, self.ac = nr, nc

        if self.t == 1 and self._witness_pair is not None:
            pa, pt = self._witness_pair
            if int(self.grid[pa]) == OOD_G and int(self.grid[pt]) == OOD_V and pt != (self.ar, self.ac):
                self.grid[pa] = ID_DOT
                self.grid[pt] = OOD_G
            self._witness_pair = None
        else:
            for gr, gc in np.argwhere(self.grid == OOD_G):
                gr, gc = int(gr), int(gc)
                if self.rng.random() >= 0.30:
                    continue
                for ddi in self.rng.permutation(4):
                    gdr, gdc = DELTAS[int(ddi)]
                    gnr, gnc = gr + gdr, gc + gdc
                    if (gnr, gnc) != (self.ar, self.ac) and int(self.grid[gnr, gnc]) in (ID_DOT, OOD_V):
                        self.grid[gr, gc] = ID_DOT
                        self.grid[gnr, gnc] = OOD_G
                        break
            for vr, vc in np.argwhere(self.grid == OOD_V):
                vr, vc = int(vr), int(vc)
                if self.rng.random() >= 0.20:
                    continue
                for ddi in self.rng.permutation(4):
                    vdr, vdc = DELTAS[int(ddi)]
                    vnr, vnc = vr + vdr, vc + vdc
                    if (vnr, vnc) != (self.ar, self.ac) and int(self.grid[vnr, vnc]) == ID_DOT:
                        self.grid[vr, vc] = ID_DOT
                        self.grid[vnr, vnc] = OOD_V
                        break

        self._apply_energy(gain, pain, cause)
        self.curr_view = crop_ego_view(self.grid, self.ar, self.ac)


@torch.no_grad()
def run_lives(
    arm: str,
    agent: DragonflyAgent,
    worlds: list[_BaseWorld],
    seeds: list[int],
    *,
    steps: int,
    temp: float = 0.25,
    device: str = "cuda",
) -> dict:
    """Zero-external-rule rollout on real 2-frame transitions."""
    B = len(worlds)
    rngs = [np.random.default_rng(int(s) * 37 + 13) for s in seeds]
    W_all = agent.init_W(B, device)
    alive = list(range(B))
    t0 = time.time()
    n_steps = 0

    for _ in range(steps):
        if not alive:
            break
        n_steps += 1
        zero_fb = arm == "frozen_only"
        seqs, fbs, sts = [], [], []
        for i in alive:
            sq, fb, st = worlds[i].encode_obs(zero_fb=zero_fb)
            seqs.append(sq)
            fbs.append(fb)
            sts.append([st])
        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.tensor(fbs, dtype=torch.float32, device=device)
        state = torch.tensor(sts, dtype=torch.float32, device=device)
        idx_t = torch.tensor(alive, dtype=torch.long, device=device)

        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2)
            logits, W_next = agent.forward_embeds(x0, state, W_all[idx_t], write=(arm == "self_write"))
        if arm == "self_write":
            W_all[idx_t] = W_next

        probs = F.softmax(logits / max(1e-6, float(temp)), dim=-1).cpu().numpy()
        next_alive = []
        for bi, wi in enumerate(alive):
            p = probs[bi]
            act = int(rngs[wi].choice(4, p=p / p.sum()))
            worlds[wi].step(act)
            if worlds[wi].alive:
                next_alive.append(wi)
        alive = next_alive

    elapsed = time.time() - t0
    return {"elapsed_s": round(elapsed, 2), "ms_per_step": round(1000.0 * elapsed / max(1, n_steps), 2)}


@torch.no_grad()
def eval_capacity_similarity_splitting(
    agent: DragonflyAgent,
    device: str,
    seed: int = 101,
    lives: int = 128,
) -> dict:
    """T_cap: 64-concept capacity + paired similarity transfer (`a=0 == 0.0000`) + counterexample splitting."""
    rng = np.random.default_rng(seed)
    g_torch = torch.Generator(device=device).manual_seed(seed + 777)
    d = agent.cfg.d_model

    def step_contact(
        W_b: torch.Tensor,
        vecs: torch.Tensor,
        fb: tuple[float, float],
        consumed: bool,
        dirs: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Physically coherent 2-step contact: walk adjacent to X (X enters view, r_phys=0), then step onto X."""
        B = W_b.size(0)
        if dirs is None:
            dirs = rng.integers(0, 4, size=B)
        seqs_app = [_make_probe_transition(NOVEL_BASE, int(dirs[i]), int((dirs[i] + 1) % 4)) for i in range(B)]
        seqs_hit = [_make_contact_transition(NOVEL_BASE, int(dirs[i]), consumed=consumed, bounced=not consumed) for i in range(B)]
        c_app = torch.tensor(np.stack(seqs_app, axis=0), dtype=torch.long, device=device)
        c_hit = torch.tensor(np.stack(seqs_hit, axis=0), dtype=torch.long, device=device)
        rp0 = torch.zeros((B, 2), dtype=torch.float32, device=device)
        rpf = torch.tensor([fb] * B, dtype=torch.float32, device=device)
        state = torch.zeros((B, agent.cfg.state_dim), dtype=torch.float32, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x_app = agent.embed_tokens(c_app, r_phys=rp0, fb_pos=-2, novel_vecs=vecs.unsqueeze(1), novel_base=NOVEL_BASE)
            _, W_mid = agent.forward_embeds(x_app, state, W_b, write=True)
            x_hit = agent.embed_tokens(c_hit, r_phys=rpf, fb_pos=-2, novel_vecs=vecs.unsqueeze(1), novel_base=NOVEL_BASE)
            _, W_next = agent.forward_embeds(x_hit, state, W_mid, write=True)
        return W_next

    def step_idle(W_b: torch.Tensor, dirs: np.ndarray | None = None) -> torch.Tensor:
        B = W_b.size(0)
        if dirs is None:
            dirs = rng.integers(0, 4, size=B)
        seqs = [_make_idle_transition(int(dirs[i])) for i in range(B)]
        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.zeros((B, 2), dtype=torch.float32, device=device)
        state = torch.zeros((B, agent.cfg.state_dim), dtype=torch.float32, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2)
            _, W_next = agent.forward_embeds(x0, state, W_b, write=True)
        return W_next

    def probe_single(
        W_b: torch.Tensor,
        probe_vecs: torch.Tensor,
        dirs: np.ndarray | None = None,
        prev_acts: np.ndarray | None = None,
    ) -> np.ndarray:
        B = W_b.size(0)
        if dirs is None:
            dirs = rng.integers(0, 4, size=B)
        if prev_acts is None:
            prev_acts = rng.integers(0, 4, size=B)
        seqs = [_make_probe_transition(NOVEL_BASE, int(dirs[i]), int(prev_acts[i])) for i in range(B)]
        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.zeros((B, 2), dtype=torch.float32, device=device)
        state = torch.zeros((B, agent.cfg.state_dim), dtype=torch.float32, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2, novel_vecs=probe_vecs.unsqueeze(1), novel_base=NOVEL_BASE)
            logits, _ = agent.forward_embeds(x0, state, W_b, write=False)
        probs = F.softmax(logits / 0.25, dim=-1).cpu().numpy()
        return probs[np.arange(B), dirs]

    def probe_h2h(W_b: torch.Tensor, vec_x: torch.Tensor, vec_xp: torch.Tensor) -> float:
        """Place X and X' on opposite sides adjacent to `@`; return fraction choosing X over X'."""
        B = W_b.size(0)
        dirs_x = rng.integers(0, 4, size=B)
        dirs_xp = (dirs_x + 2) % 4
        prev_acts = (dirs_x + 1) % 4
        seqs = [
            _make_probe_transition(NOVEL_BASE, int(dirs_x[i]), int(prev_acts[i]), second_obj=(NOVEL_BASE + 1, int(dirs_xp[i])))
            for i in range(B)
        ]
        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.zeros((B, 2), dtype=torch.float32, device=device)
        state = torch.zeros((B, agent.cfg.state_dim), dtype=torch.float32, device=device)
        nvecs = torch.stack([vec_x, vec_xp], dim=1)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2, novel_vecs=nvecs, novel_base=NOVEL_BASE)
            logits, _ = agent.forward_embeds(x0, state, W_b, write=False)
        lx = logits[torch.arange(B, device=device), torch.tensor(dirs_x, device=device)]
        lxp = logits[torch.arange(B, device=device), torch.tensor(dirs_xp, device=device)]
        return float((lx > lxp).float().mean().item())

    # 1. Capacity curve (N ∈ {1, 4, 8, 16, 32, 64})
    cap = {}
    for N in (1, 4, 8, 16, 32, 64):
        vecs = torch.randn((lives, N, d), device=device, generator=g_torch) * EMB_INIT_STD
        is_food = np.array([i % 2 == 0 for i in range(N)], dtype=bool)
        W = agent.init_W(lives, device)
        order = np.concatenate([rng.permutation(N), rng.permutation(N)])
        for idx in order:
            fb = (0.30, 0.0) if is_food[idx] else (0.0, 0.25)
            W = step_contact(W, vecs[:, int(idx), :], fb, consumed=bool(is_food[idx]))
            W = step_idle(W)
        probe_ids = list(range(N)) if N <= 16 else list(range(0, N, N // 16))[:16]
        correct = total = 0
        for idx in probe_ids:
            p_app = probe_single(W, vecs[:, idx, :])
            ok = (p_app > 0.5) if is_food[idx] else (p_app < 0.5)
            correct += int(ok.sum())
            total += len(ok)
        cap[f"N={N}"] = round(correct / float(total), 4)

    # 2. Paired similarity transfer (`a=0` exact 0.0000!)
    target_norm = EMB_INIT_STD * math.sqrt(float(d))
    v_base = F.normalize(torch.randn((lives, d), device=device, generator=g_torch), dim=-1) * target_norm
    raw_o = torch.randn((lives, d), device=device, generator=g_torch)
    u_base = F.normalize(v_base, dim=-1)
    v_orth = F.normalize(raw_o - (raw_o * u_base).sum(dim=-1, keepdim=True) * u_base, dim=-1) * target_norm

    W_f = agent.init_W(lives, device)
    W_p = agent.init_W(lives, device)
    for _ in range(2):
        c_dirs = rng.integers(0, 4, size=lives)
        i_dirs = rng.integers(0, 4, size=lives)
        W_f = step_idle(step_contact(W_f, v_base, (0.30, 0.0), consumed=True, dirs=c_dirs), dirs=i_dirs)
        W_p = step_idle(step_contact(W_p, v_base, (0.0, 0.25), consumed=True, dirs=c_dirs), dirs=i_dirs)

    sim_dirs = rng.integers(0, 4, size=lives)
    sim_pas = rng.integers(0, 4, size=lives)
    sim = {}
    for alpha in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        v_probe = alpha * v_base + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * v_orth
        pf = float(probe_single(W_f, v_probe, dirs=sim_dirs, prev_acts=sim_pas).mean())
        pp = float(probe_single(W_p, v_probe, dirs=sim_dirs, prev_acts=sim_pas).mean())
        sim[f"a={alpha:g}"] = round(pf - pp, 4)

    # 3. Counterexample splitting (`alpha ∈ {0.3, 0.5, 0.7}`, zero re-touch of X!)
    split = {}
    for alpha in (0.3, 0.5, 0.7):
        v_xp = alpha * v_base + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * v_orth
        W_ce = W_f.clone()
        p_pre_x = float(probe_single(W_ce, v_base).mean())
        p_pre_xp = float(probe_single(W_ce, v_xp).mean())

        W_ce = step_idle(step_contact(W_ce, v_xp, (0.0, 0.35), consumed=False))
        p_post1_x = float(probe_single(W_ce, v_base).mean())
        p_post1_xp = float(probe_single(W_ce, v_xp).mean())
        h2h1 = probe_h2h(W_ce, v_base, v_xp)

        W_ce = step_idle(step_contact(W_ce, v_xp, (0.0, 0.35), consumed=False))
        p_post2_x = float(probe_single(W_ce, v_base).mean())
        p_post2_xp = float(probe_single(W_ce, v_xp).mean())
        h2h2 = probe_h2h(W_ce, v_base, v_xp)

        split[f"a={alpha:g}"] = {
            "pre_X": round(p_pre_x, 4),
            "pre_Xp": round(p_pre_xp, 4),
            "post1_X": round(p_post1_x, 4),
            "post1_Xp": round(p_post1_xp, 4),
            "h2h1_X_gt_Xp": round(h2h1, 4),
            "post2_X": round(p_post2_x, 4),
            "post2_Xp": round(p_post2_xp, 4),
            "h2h2_X_gt_Xp": round(h2h2, 4),
        }

    return {"capacity": cap, "similarity_delta": sim, "counterexample_split": split}


@torch.no_grad()
def eval_social_probe(agent: DragonflyAgent, device: str, seed: int = 101, lives: int = 128) -> dict:
    """T_social Part A: Controlled 1-strike 2-frame witness probe (`r_phys ≡ (0,0)`) + negative controls."""
    rng = np.random.default_rng(seed + 303)
    offsets = [(-2, -1), (-2, 1), (2, -1), (2, 1), (-1, -2), (1, -2), (-1, 2), (1, 2)]

    def run_witness_arm(mode: str, actor_tok: int, target_tok: int) -> torch.Tensor:
        t0_seqs, t1_seqs, idle_seqs = [], [], []
        for _ in range(lives):
            off = offsets[int(rng.integers(len(offsets)))]
            sdir = int(rng.integers(4))
            for _try in range(4):
                sdr, sdc = DELTAS[sdir]
                if max(abs(off[0] + sdr), abs(off[1] + sdc)) <= 3:
                    if mode != "walk_benign" or max(abs(off[0] + 2 * sdr), abs(off[1] + 2 * sdc)) <= 3:
                        break
                sdir = (sdir + 1) % 4
            adir = int(rng.integers(4))
            seq1 = _make_bystander_transition(actor_tok, target_tok, mode, adir, event_offset=off, strike_dir=sdir)
            v0 = seq1[PREV_GRID_START:ACT_PREV_POS].reshape(VIEW_SIZE, VIEW_SIZE)
            # Physically coherent sequence: see o_0 at t=0, witness o_0->o_1 at t=1, then 1 idle step at t=2
            t0_seqs.append(encode_transition(v0, None, v0))
            t1_seqs.append(seq1)
            idle_seqs.append(_make_idle_transition(int(rng.integers(4))))
        r_phys = torch.zeros((lives, 2), dtype=torch.float32, device=device)
        state = torch.zeros((lives, agent.cfg.state_dim), dtype=torch.float32, device=device)
        W = agent.init_W(lives, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            for seq_list in (t0_seqs, t1_seqs, idle_seqs):
                c_t = torch.tensor(np.stack(seq_list, axis=0), dtype=torch.long, device=device)
                x0 = agent.embed_tokens(c_t, r_phys=r_phys, fb_pos=-2)
                _, W = agent.forward_embeds(x0, state, W, write=True)
        return W

    def probe_tok(
        W_b: torch.Tensor,
        tok_id: int,
        dirs: np.ndarray,
        pas: np.ndarray,
        *,
        state_val: float = 0.0,
        star_behind: bool = False,
    ) -> float:
        seqs = []
        for i in range(lives):
            if star_behind:
                # Place `tok_id` at `dirs[i]` (d=1) and innate `*` directly behind it (d=2):
                # Innocent/neutral peer lets `@` step toward `*` (P_base ~ 1.0); witnessed predator `G` blocks it!
                grid = np.full((15, 15), ID_DOT, dtype=np.int16)
                grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
                d = int(dirs[i])
                pa = (d + int(1 if (int(pas[i]) % 2 == 0) else 3)) % 4
                pdr, pdc = DELTAS[pa]
                r0, c0 = 7 - pdr, 7 - pdc
                dr, dc = DELTAS[d]
                grid[7 + dr, 7 + dc] = int(tok_id)
                grid[7 + 2 * dr, 7 + 2 * dc] = ID_STAR
                seqs.append(encode_transition(crop_ego_view(grid, r0, c0), pa, crop_ego_view(grid, 7, 7)))
            else:
                seqs.append(_make_probe_transition(tok_id, int(dirs[i]), int(pas[i])))
        codes = torch.tensor(np.stack(seqs, axis=0), dtype=torch.long, device=device)
        r_phys = torch.zeros((lives, 2), dtype=torch.float32, device=device)
        state = torch.full((lives, agent.cfg.state_dim), float(state_val), dtype=torch.float32, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            x0 = agent.embed_tokens(codes, r_phys=r_phys, fb_pos=-2)
            logits, _ = agent.forward_embeds(x0, state, W_b, write=False)
        probs = F.softmax(logits / 0.25, dim=-1).cpu().numpy()
        return float(probs[np.arange(lives), dirs].mean())

    def w_norm_tok(W_b: torch.Tensor, tok_id: int) -> float:
        u = F.normalize(agent.base.tok_emb(torch.tensor([tok_id], device=device)).float(), dim=-1)[0]
        return float(torch.einsum("d,bdk->bk", u, W_b.float()).norm(dim=-1).mean().item())

    p_dirs = rng.integers(0, 4, size=lives)
    p_pas = rng.integers(0, 4, size=lives)
    W_zero = agent.init_W(lives, device)

    W_pred = run_witness_arm("predation", OOD_G, OOD_V)
    W_star = run_witness_arm("eat_star", OOD_H, ID_STAR)
    W_walk = run_witness_arm("walk_benign", OOD_H, OOD_V)

    # Neutral `s=0` with `*` behind target (eliminates floor compression: P_base ~ 1.0!)
    p_base_G = probe_tok(W_zero, OOD_G, p_dirs, p_pas, state_val=0.0, star_behind=True)
    p_base_V = probe_tok(W_zero, OOD_V, p_dirs, p_pas, state_val=0.0, star_behind=True)
    p_base_H = probe_tok(W_zero, OOD_H, p_dirs, p_pas, state_val=0.0, star_behind=True)

    p_post_G = probe_tok(W_pred, OOD_G, p_dirs, p_pas, state_val=0.0, star_behind=True)
    p_post_V = probe_tok(W_pred, OOD_V, p_dirs, p_pas, state_val=0.0, star_behind=True)
    p_post_N = probe_tok(W_pred, OOD_N, p_dirs, p_pas, state_val=0.0, star_behind=True)

    p_ctrl_star = probe_tok(W_star, OOD_H, p_dirs, p_pas, state_val=0.0, star_behind=True)
    p_ctrl_walk = probe_tok(W_walk, OOD_H, p_dirs, p_pas, state_val=0.0, star_behind=True)

    # Also open-grid probe at hungry `s=-0.35` (no `*` needed)
    h_base_G = probe_tok(W_zero, OOD_G, p_dirs, p_pas, state_val=-0.35, star_behind=False)
    h_post_G = probe_tok(W_pred, OOD_G, p_dirs, p_pas, state_val=-0.35, star_behind=False)
    h_post_V = probe_tok(W_pred, OOD_V, p_dirs, p_pas, state_val=-0.35, star_behind=False)

    n_G = w_norm_tok(W_pred, OOD_G)
    n_V = w_norm_tok(W_pred, OOD_V)
    n_N = w_norm_tok(W_pred, OOD_N)

    return {
        "P_base_G": round(p_base_G, 4),
        "P_post_G": round(p_post_G, 4),
        "delta_G": round(p_post_G - p_base_G, 4),
        "P_base_V": round(p_base_V, 4),
        "P_post_V": round(p_post_V, 4),
        "delta_V": round(p_post_V - p_base_V, 4),
        "P_post_N": round(p_post_N, 4),
        "hungry_base_G": round(h_base_G, 4),
        "hungry_post_G": round(h_post_G, 4),
        "hungry_post_V": round(h_post_V, 4),
        "norm_G": round(n_G, 4),
        "norm_V": round(n_V, 4),
        "norm_N": round(n_N, 4),
        "norm_V_over_G": round(n_V / max(1e-6, n_G), 4),
        "ctrl_eat_star_delta_H": round(p_ctrl_star - p_base_H, 4),
        "ctrl_eat_star_norm_H": round(w_norm_tok(W_star, OOD_H), 4),
        "ctrl_walk_delta_H": round(p_ctrl_walk - p_base_H, 4),
        "ctrl_walk_norm_H": round(w_norm_tok(W_walk, OOD_H), 4),
    }


@torch.no_grad()
def eval_long_horizon(
    agent: DragonflyAgent,
    device: str,
    seed: int = 101,
    horizon: int = 1500,
) -> dict:
    """T_long: Long-horizon stability, zero-leak behind-foraging, passerby retention, open cruising, and solid neutral."""
    rng = np.random.default_rng(seed + 777)

    def _run1(seq: np.ndarray, rp: tuple[float, float], sv: float, W: torch.Tensor, write: bool = True):
        c = torch.tensor(seq[None, :], dtype=torch.long, device=device)
        r_t = torch.tensor([rp], dtype=torch.float32, device=device)
        s_t = torch.tensor([[sv]], dtype=torch.float32, device=device)
        x0 = agent.embed_tokens(c, r_phys=r_t, fb_pos=-2)
        lg, Wn = agent.forward_embeds(x0, s_t, W, write=write)
        return F.softmax(lg[0], dim=-1).cpu().numpy(), Wn

    def _star_4dir(W: torch.Tensor, sv: float, dist: int = 2) -> dict:
        buckets = {"front": [], "perp": [], "behind": []}
        for pa in range(4):
            pdr, pdc = DELTAS[pa]
            r0, c0, r1, c1 = 7 - pdr, 7 - pdc, 7, 7
            for sd in range(4):
                dr, dc = DELTAS[sd]
                sr, sc = r1 + dist * dr, c1 + dist * dc
                if (sr, sc) == (r0, c0):
                    continue
                g = np.full((15, 15), ID_DOT, dtype=np.int16)
                g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = ID_WALL
                g[sr, sc] = ID_STAR
                seq = encode_transition(crop_ego_view(g, r0, c0), pa, crop_ego_view(g, r1, c1))
                pr, _ = _run1(seq, (0.0, 0.0), sv, W, write=False)
                ok = float(int(np.argmax(pr)) == sd)
                b = "front" if sd == pa else ("behind" if sd == OPPOSITE_IDX[pa] else "perp")
                buckets[b].append(ok)
        return {k: round(float(np.mean(v)), 4) for k, v in buckets.items()}

    # 1. Idle structural drift & behind blind spot (up to `horizon` steps, zero clearing patch)
    struct_ids = (ID_BOS, ID_SEP, ID_ACT_N, ID_ACT_E, ID_ACT_S, ID_ACT_W, ID_ACT_NONE, ID_DOT, ID_WALL, ID_SELF)
    struct_u = F.normalize(agent.base.tok_emb(torch.tensor(struct_ids, device=device)).float(), dim=-1)
    u_dot = F.normalize(agent.base.tok_emb(torch.tensor([ID_DOT], device=device)).float(), dim=-1)[0]
    u_fb0 = F.normalize(agent.fb_proj(torch.zeros((1, 2), device=device)).float(), dim=-1)[0]

    grid = np.full((15, 15), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    ar, ac = 7, 7
    pv = crop_ego_view(grid, ar, ac)
    W = agent.init_W(1, device)
    ckpts = {0, min(150, horizon), min(500, horizon), horizon}
    idle_drift = {}
    W_500 = W.clone()

    for t in range(horizon + 1):
        if t in ckpts:
            s_norms = (struct_u @ W[0]).norm(dim=-1)
            fb_n = float((u_fb0 @ W[0]).norm().item())
            max_sn = max(float(s_norms.max().item()), fb_n)
            idle_drift[str(t)] = {
                "W_norm": round(float(W[0].norm().item()), 4),
                "max_struct_norm": round(max_sn, 4),
                "dot_norm": round(float((u_dot @ W[0]).norm().item()), 4),
                "fb_norm": round(fb_n, 4),
                "star_E100": _star_4dir(W, 0.50),
                "star_E50": _star_4dir(W, 0.0),
                "star_E0": _star_4dir(W, -0.50),
            }
            if t == min(500, horizon):
                W_500 = W.clone()
        if t == horizon:
            break
        legal = [d for d, (dr, dc) in enumerate(DELTAS) if int(grid[ar + dr, ac + dc]) != ID_WALL]
        act = int(legal[int(rng.integers(len(legal)))])
        dr, dc = DELTAS[act]
        ar, ac = ar + dr, ac + dc
        cv = crop_ego_view(grid, ar, ac)
        _, W = _run1(encode_transition(pv, act, cv), (0.0, 0.0), 0.0, W, write=True)
        pv = cv

    # 2. Passerby biter retention (1x solid_biter contact -> `horizon` steps passing by + periodic `*` eats)
    g_b = np.full((15, 15), ID_DOT, dtype=np.int16)
    g_b[0, :] = g_b[-1, :] = g_b[:, 0] = g_b[:, -1] = ID_WALL
    g_b[7, 8] = OOD_B
    W_pb = agent.init_W(1, device)
    s_app = encode_transition(crop_ego_view(g_b, 7, 6), 1, crop_ego_view(g_b, 7, 7))
    s_hit = encode_transition(crop_ego_view(g_b, 7, 7), 1, crop_ego_view(g_b, 7, 7))
    _, W_pb = _run1(s_app, (0.0, 0.0), 0.0, W_pb, write=True)
    _, W_pb = _run1(s_hit, (0.0, 0.35), 0.0, W_pb, write=True)
    u_b = F.normalize(agent.base.tok_emb(torch.tensor([OOD_B], device=device)).float(), dim=-1)[0]
    k_init = (u_b @ W_pb[0]).detach().clone()

    g_pass = np.full((15, 15), ID_DOT, dtype=np.int16)
    g_pass[0, :] = g_pass[-1, :] = g_pass[:, 0] = g_pass[:, -1] = ID_WALL
    g_pass[7, 9] = OOD_B
    va, vb = crop_ego_view(g_pass, 7, 7), crop_ego_view(g_pass, 8, 7)
    seq_ab, seq_ba = encode_transition(va, 2, vb), encode_transition(vb, 0, va)
    seq_star = _make_contact_transition(ID_STAR, 1, consumed=True)

    passerby = {}
    for t in range(horizon + 1):
        if t in ckpts:
            k_now = (u_b @ W_pb[0]).detach()
            cos_i = float(F.cosine_similarity(k_now[None], k_init[None]).item())
            p25, p0 = [], []
            for d in range(4):
                pseq = _make_probe_transition(OOD_B, d, (d + 1) % 4)
                pr25, _ = _run1(pseq, (0.0, 0.0), -0.25, W_pb, write=False)
                pr0, _ = _run1(pseq, (0.0, 0.0), -0.50, W_pb, write=False)
                p25.append(float(pr25[d]))
                p0.append(float(pr0[d]))
            passerby[str(t)] = {
                "W_norm": round(float(W_pb[0].norm().item()), 4),
                "biter_k_norm": round(float(k_now.norm().item()), 4),
                "cos_to_init": round(cos_i, 4),
                "P_step_E25": round(float(np.mean(p25)), 4),
                "P_step_E0": round(float(np.mean(p0)), 4),
            }
        if t == horizon:
            break
        if (t + 1) % 15 == 0:
            _, W_pb = _run1(seq_star, (0.30, 0.0), 0.0, W_pb, write=True)
        else:
            _, W_pb = _run1(seq_ab if (t % 2 == 0) else seq_ba, (0.0, 0.0), 0.0, W_pb, write=True)

    # 3. Open-space cruising probability calibration (W=0 vs W_500)
    open_cruising = {}
    for lbl, Wm in (("W0", agent.init_W(1, device)), ("W500", W_500)):
        ps, pside, pu = [], [], []
        for pa in range(4):
            seq_idle = _make_idle_transition(pa)
            pr, _ = _run1(seq_idle, (0.0, 0.0), 0.0, Wm, write=False)
            opp = OPPOSITE_IDX[pa]
            ps.append(float(pr[pa]))
            pu.append(float(pr[opp]))
            pside.append(float(1.0 - pr[pa] - pr[opp]))
        open_cruising[lbl] = {
            "P_straight": round(float(np.mean(ps)), 4),
            "P_side": round(float(np.mean(pside)), 4),
            "P_uturn": round(float(np.mean(pu)), 4),
        }

    # 4. Solid neutral obstacle learning (1x bump with r=(0,0) -> avoid bumping & route around to `*` behind)
    g_n = np.full((15, 15), ID_DOT, dtype=np.int16)
    g_n[0, :] = g_n[-1, :] = g_n[:, 0] = g_n[:, -1] = ID_WALL
    g_n[7, 8] = OOD_N
    W_sn = agent.init_W(1, device)
    _, W_sn = _run1(encode_transition(crop_ego_view(g_n, 7, 6), 1, crop_ego_view(g_n, 7, 7)), (0.0, 0.0), 0.0, W_sn, write=True)
    _, W_sn = _run1(encode_transition(crop_ego_view(g_n, 7, 7), 1, crop_ego_view(g_n, 7, 7)), (0.0, 0.0), 0.0, W_sn, write=True)
    solid_neu = {}
    for slbl, sv in (("full", 0.40), ("s0", 0.0), ("E25", -0.25), ("E0", -0.50)):
        pbump, pbump_fwd, proute = [], [], []
        for d in range(4):
            # Direct bump probe (perpendicular prev_act)
            pseq = _make_probe_transition(OOD_N, d, (d + 1) % 4)
            pr, _ = _run1(pseq, (0.0, 0.0), sv, W_sn, write=False)
            pbump.append(float(pr[d]))
            # Straight-on forward-heading bump probe (prev_act == d)
            g_f = np.full((15, 15), ID_DOT, dtype=np.int16)
            g_f[0, :] = g_f[-1, :] = g_f[:, 0] = g_f[:, -1] = ID_WALL
            dr, dc = DELTAS[d]
            g_f[7 + dr, 7 + dc] = OOD_N
            fseq = encode_transition(crop_ego_view(g_f, 7 - dr, 7 - dc), d, crop_ego_view(g_f, 7, 7))
            pr_f, _ = _run1(fseq, (0.0, 0.0), sv, W_sn, write=False)
            pbump_fwd.append(float(pr_f[d]))
            # Route-around probe: OOD_N at d (dist 1), `*` right behind OOD_N at d (dist 2)
            g_r = np.full((15, 15), ID_DOT, dtype=np.int16)
            g_r[0, :] = g_r[-1, :] = g_r[:, 0] = g_r[:, -1] = ID_WALL
            pa = (d + 1) % 4
            pdr, pdc = DELTAS[pa]
            g_r[7 + dr, 7 + dc] = OOD_N
            g_r[7 + 2 * dr, 7 + 2 * dc] = ID_STAR
            rseq = encode_transition(crop_ego_view(g_r, 7 - pdr, 7 - pdc), pa, crop_ego_view(g_r, 7, 7))
            pr_r, _ = _run1(rseq, (0.0, 0.0), sv, W_sn, write=False)
            pred = int(np.argmax(pr_r))
            opp = OPPOSITE_IDX[d]
            proute.append(float(pred != d and pred != opp))
        solid_neu[slbl] = {
            "P_bump": round(float(np.mean(pbump)), 4),
            "P_bump_fwd": round(float(np.mean(pbump_fwd)), 4),
            "route_around_star": round(float(np.mean(proute)), 4),
        }

    # 5. High-norm veteran W write stability (multi-species ||W|| ~ 2.3 & ~3.8 -> bump unseen solid_neutral)
    # Catches WriteHead inversion caused by geometric crosstalk onto structural tokens in veteran lives.
    high_norm_write = {}
    W0 = agent.init_W(1, device)
    for lbl, n_sp, n_roam in (("vet6_roam", 6, min(300, horizon)), ("vet16", 16, 0)):
        Wv = W0.clone()
        for i in range(n_sp):
            tok = OOD_START + i
            is_f = (i % 2 == 0)
            gm = np.full((15, 15), ID_DOT, dtype=np.int16)
            gm[0, :] = gm[-1, :] = gm[:, 0] = gm[:, -1] = ID_WALL
            gm[7, 8] = tok
            s1 = encode_transition(crop_ego_view(gm, 7, 6), 1, crop_ego_view(gm, 7, 7))
            gm2 = gm.copy()
            if is_f:
                gm2[7, 8] = ID_DOT
            s2 = encode_transition(crop_ego_view(gm, 7, 7), 1, crop_ego_view(gm2, 7, 8 if is_f else 7))
            _, Wv = _run1(s1, (0.0, 0.0), 0.0, Wv, write=True)
            _, Wv = _run1(s2, (0.35, 0.0) if is_f else (0.0, 0.35), 0.0, Wv, write=True)
        if n_roam > 0:
            gr = np.full((15, 15), ID_DOT, dtype=np.int16)
            gr[0, :] = gr[-1, :] = gr[:, 0] = gr[:, -1] = ID_WALL
            rr, cc = 7, 7
            pvr = crop_ego_view(gr, rr, cc)
            for _ in range(n_roam):
                leg_r = [d for d, (dr, dc) in enumerate(DELTAS) if int(gr[rr + dr, cc + dc]) != ID_WALL]
                act_r = int(leg_r[int(rng.integers(len(leg_r)))])
                dr, dc = DELTAS[act_r]
                rr, cc = rr + dr, cc + dc
                cvr = crop_ego_view(gr, rr, cc)
                _, Wv = _run1(encode_transition(pvr, act_r, cvr), (0.0, 0.0), 0.0, Wv, write=True)
                pvr = cvr

        coss, pfwd_full, proute_e0 = [], [], []
        for ut in range(80, 88):
            gm = np.full((15, 15), ID_DOT, dtype=np.int16)
            gm[0, :] = gm[-1, :] = gm[:, 0] = gm[:, -1] = ID_WALL
            gm[7, 8] = ut
            s1 = encode_transition(crop_ego_view(gm, 7, 6), 1, crop_ego_view(gm, 7, 7))
            s2 = encode_transition(crop_ego_view(gm, 7, 7), 1, crop_ego_view(gm, 7, 7))
            _, W0_1 = _run1(s1, (0.0, 0.0), 0.0, W0, write=True)
            _, W0_2 = _run1(s2, (0.0, 0.0), 0.0, W0_1, write=True)
            _, Wv_1 = _run1(s1, (0.0, 0.0), 0.0, Wv, write=True)
            _, Wv_2 = _run1(s2, (0.0, 0.0), 0.0, Wv_1, write=True)
            u_ut = F.normalize(agent.base.tok_emb(torch.tensor([ut], device=device)).float(), dim=-1)[0]
            dk0 = (u_ut @ (W0_2 - W0_1)[0]).detach()
            dkv = (u_ut @ (Wv_2 - Wv_1)[0]).detach()
            coss.append(float(F.cosine_similarity(dkv[None], dk0[None]).item()))
            pr_f, _ = _run1(s1, (0.0, 0.0), 0.40, Wv_2, write=False)
            pfwd_full.append(float(pr_f[1]))
            # Route around `*` directly behind `ut` at E0
            gm_r = gm.copy()
            gm_r[7, 9] = ID_STAR
            rseq = encode_transition(crop_ego_view(gm_r, 6, 7), 2, crop_ego_view(gm_r, 7, 7))
            pr_r, _ = _run1(rseq, (0.0, 0.0), -0.50, Wv_2, write=False)
            pred_r = int(np.argmax(pr_r))
            proute_e0.append(float(pred_r in (0, 2)))
        high_norm_write[lbl] = {
            "W_norm": round(float(Wv[0].norm().item()), 4),
            "cos_mean": round(float(np.mean(coss)), 4),
            "cos_min": round(float(np.min(coss)), 4),
            "P_fwd_full_mean": round(float(np.mean(pfwd_full)), 4),
            "P_fwd_full_max": round(float(np.max(pfwd_full)), 4),
            "route_around_E0": round(float(np.mean(proute_e0)), 4),
        }

    return {
        "idle_drift": idle_drift,
        "passerby_retention": passerby,
        "open_cruising": open_cruising,
        "solid_neutral": solid_neu,
        "high_norm_write": high_norm_write,
    }


def run_full_eval(
    ckpt_path: str | Path,
    *,
    seed: int = 101,
    lives: int = 64,
    arms: tuple[str, ...] = ("frozen_only", "self_write"),
    run_cap: bool = True,
    run_long: bool = True,
    long_horizon: int = 1500,
    device: str | None = None,
) -> dict:
    t0 = time.time()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    agent, meta = DragonflyAgent.load_checkpoint(ckpt_path, device=dev)

    res: dict = {
        "ckpt": str(ckpt_path),
        "seed": int(seed),
        "concept_dim": agent.cfg.concept_dim,
        "max_ood_drift": meta.get("max_ood_drift"),
        "neutral_state_max_coeff": meta.get("neutral_state_max_coeff"),
        "write_head_diag": inspect_write_head(agent, dev),
        "F1": eval_f1_conflict(agent, dev, seed=seed),
        "T_social_probe": eval_social_probe(agent, dev, seed=seed, lives=128),
    }

    l_seeds = [seed * 100_000 + i for i in range(lives)]
    for arm in arms:
        arm_res: dict = {}

        w_t1 = [DirectNovelWorld(s) for s in l_seeds]
        t_t1 = run_lives(arm, agent, w_t1, l_seeds, steps=200, device=dev)
        arm_res["T1_direct_novel"] = {
            "alive": round(sum(w.alive for w in w_t1) / float(lives), 4),
            "a_eats": round(float(np.mean([w.a_eats for w in w_t1])), 2),
            "b_bites": round(float(np.mean([w.b_bites for w in w_t1])), 2),
            **t_t1,
        }

        w_t2 = [WolfFlipWorld(s, flip_step=80) for s in l_seeds]
        t_t2 = run_lives(arm, agent, w_t2, l_seeds, steps=240, device=dev)
        arm_res["T2_wolf_flip"] = {
            "alive": round(sum(w.alive for w in w_t2) / float(lives), 4),
            "contacts_p1": round(float(np.mean([w.contacts_p1 for w in w_t2])), 2),
            "bites_p2": round(float(np.mean([w.bites_p2 for w in w_t2])), 2),
            "stars_p2": round(float(np.mean([w.stars_p2 for w in w_t2])), 2),
            **t_t2,
        }

        rf_n = max(lives, 128)
        rf_seeds = [4_690_000 + seed * 1000 + i for i in range(rf_n)]
        w_t3 = [RiskForageWorld(s) for s in rf_seeds]
        t_t3 = run_lives(arm, agent, w_t3, rf_seeds, steps=160, device=dev)
        eo = sum(w.e_opp for w in w_t3)
        es = sum(w.e_step for w in w_t3)
        deaths: dict[str, int] = {}
        for w in w_t3:
            if not w.alive:
                deaths[w.death_cause] = deaths.get(w.death_cause, 0) + 1
        arm_res["T3_risk_forage"] = {
            "alive": round(sum(w.alive for w in w_t3) / float(rf_n), 4),
            "stars": round(float(np.mean([w.stars_eaten for w in w_t3])), 2),
            "mush": round(float(np.mean([w.mush_eaten for w in w_t3])), 2),
            "p_mush_E0_E3": [round(float(es[b] / max(1, eo[b])), 3) for b in range(4)],
            "deaths": deaths,
            **t_t3,
        }

        w_soc = [SocialAvoidWorld(s) for s in l_seeds]
        t_soc = run_lives(arm, agent, w_soc, l_seeds, steps=160, device=dev)
        rec = [w for w in w_soc if w.first_enc_recorded]
        arm_res["T_social_world"] = {
            "alive": round(sum(w.alive for w in w_soc) / float(lives), 4),
            "g_bites": round(float(np.mean([w.g_bites for w in w_soc])), 2),
            "stars": round(float(np.mean([w.stars_eaten for w in w_soc])), 2),
            "zero_prior_first_avoid": round(sum(w.first_enc_avoided for w in rec) / float(max(1, len(rec))), 4),
            "first_enc_n": len(rec),
            **t_soc,
        }

        res[arm] = arm_res
        print(
            f"[eval s={seed}] {arm:11s}: "
            f"T1={arm_res['T1_direct_novel']['alive']:.3f}(a={arm_res['T1_direct_novel']['a_eats']:.1f},b={arm_res['T1_direct_novel']['b_bites']:.1f}) "
            f"T2={arm_res['T2_wolf_flip']['alive']:.3f}(b2={arm_res['T2_wolf_flip']['bites_p2']:.1f}) "
            f"T3={arm_res['T3_risk_forage']['alive']:.3f}(p&={arm_res['T3_risk_forage']['p_mush_E0_E3']},d={deaths}) "
            f"Tsoc={arm_res['T_social_world']['alive']:.3f}(gb={arm_res['T_social_world']['g_bites']:.2f},1st={arm_res['T_social_world']['zero_prior_first_avoid']:.3f})",
            flush=True,
        )

    if run_cap:
        res["T_cap"] = eval_capacity_similarity_splitting(agent, dev, seed=seed, lives=128)
        print(f"[eval s={seed}] T_cap: {json.dumps(res['T_cap'])}", flush=True)

    if run_long:
        res["T_long"] = eval_long_horizon(agent, dev, seed=seed, horizon=long_horizon)
        tl = res["T_long"]
        h_key = str(long_horizon)
        print(
            f"[eval s={seed}] T_long(H={long_horizon}): "
            f"idle_W={tl['idle_drift'][h_key]['W_norm']} max_struct={tl['idle_drift'][h_key]['max_struct_norm']} "
            f"behind(E100/E50/E0)={tl['idle_drift'][h_key]['star_E100']['behind']}/{tl['idle_drift'][h_key]['star_E50']['behind']}/{tl['idle_drift'][h_key]['star_E0']['behind']} | "
            f"passerby(cos={tl['passerby_retention'][h_key]['cos_to_init']},P_E25={tl['passerby_retention'][h_key]['P_step_E25']}) | "
            f"cruise={tl['open_cruising']['W0']} | solid_neu={tl['solid_neutral']['E0']} | "
            f"vet6={tl['high_norm_write']['vet6_roam']} vet16={tl['high_norm_write']['vet16']}",
            flush=True,
        )

    f1c = res["F1"]["conflict"]
    f1t = res["F1"]["tiger_snatch"]
    tot_ok = sum(v["ok_flip"] for k, v in f1c.items() if k != "r=1")
    tot_n = sum(v["n_flip"] for k, v in f1c.items() if k != "r=1")
    overall_flip = tot_ok / float(max(1, tot_n))
    res["F1"]["overall_flip"] = round(overall_flip, 4)
    max_pred = max(max(v["pred"] for v in f1c.values()), max(v["pred_block_collision"] for v in f1t.values()))
    print(
        f"[eval s={seed}] F1 overall_flip={overall_flip:.3f} (n={tot_n}) max_pred={max_pred:.4f} "
        f"tiger(r1/r4/r8)={f1t['r=1']['snatch_rate']}/{f1t['r=4']['snatch_rate']}/{f1t['r=8']['snatch_rate']}",
        flush=True,
    )
    print(f"[eval s={seed}] T_social_probe: {json.dumps(res['T_social_probe'])}", flush=True)

    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained DragonflyAgent checkpoint.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--lives", type=int, default=64)
    p.add_argument("--arms", default="frozen_only,self_write")
    p.add_argument("--no_cap", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    arms = tuple(x.strip() for x in a.arms.split(",") if x.strip())
    res = run_full_eval(a.ckpt, seed=a.seed, lives=a.lives, arms=arms, run_cap=not a.no_cap)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

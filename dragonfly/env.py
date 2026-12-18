"""Two-frame transition encoding, grid physics, and unified Option-B teacher scoring (`dragonfly/env.py`).

Sequence layout (`T = 166 <= max_seq_len=256`, zero modifications to `dragonfly/core.py`):
    idx 0          : [BOS]
    idx 1 .. 81    : o_{t-1} (9x9 ego-centric grid, row-major, `@` at center (4, 4))
    idx 82         : a_{t-1} (motor efference copy: N/E/S/W or ACT_NONE at t=0)
    idx 83 .. 163  : o_t     (9x9 ego-centric grid, row-major, `@` at center (4, 4))
    idx 164 (-2)   : r_phys_slot (overwritten by `fb_proj(r_phys)` in `embed_tokens`)
    idx 165 (-1)   : [SEP] (readout position for 4-way action logits)

Fixed vocabulary uses ONLY 15 tokens (`0..14`, zero `x` cue, zero ASCII newline clutter):
    0:PAD, 1:BOS, 2:SEP, 3:FB_SLOT, 4:N, 5:E, 6:S, 7:W, 8:ACT_NONE,
    9:'.', 10:'#', 11:'@', 12:'*', 13:'^', 14:'P'
Held-out OOD eval tokens live at `32..95` (never indexed during training -> exact 0.0 drift).
Training novel placeholders live at `>= NOVEL_BASE (128)` and are substituted by fresh `N(0, 0.02^2)` vectors.
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np
import torch
import torch.nn.functional as F

VIEW_SIZE = 9
HALF = VIEW_SIZE // 2
GRID_TOKENS = VIEW_SIZE * VIEW_SIZE  # 81

PREV_GRID_START = 1
ACT_PREV_POS = PREV_GRID_START + GRID_TOKENS  # 82
CURR_GRID_START = ACT_PREV_POS + 1            # 83
FB_POS = CURR_GRID_START + GRID_TOKENS        # 164 (== -2)
SEP_POS = FB_POS + 1                          # 165 (== -1)
SEQ_LEN = SEP_POS + 1                         # 166

# Fixed vocabulary (0..14)
ID_PAD = 0
ID_BOS = 1
ID_SEP = 2
ID_FB = 3
ID_ACT_N = 4
ID_ACT_E = 5
ID_ACT_S = 6
ID_ACT_W = 7
ID_ACT_NONE = 8
ID_DOT = 9
ID_WALL = 10
ID_SELF = 11
ID_STAR = 12
ID_HAT = 13
ID_PRED = 14

ACTIONS = ("N", "E", "S", "W")
ACT_IDS = (ID_ACT_N, ID_ACT_E, ID_ACT_S, ID_ACT_W)
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
OPPOSITE_IDX = (2, 3, 0, 1)

# Dedicated unseen OOD eval token IDs (never touched in training -> exact 0.0 drift)
OOD_START = 32
OOD_END = 96
OOD_A = 32       # DirectNovel food
OOD_B = 33       # DirectNovel biter
OOD_W = 34       # WolfFlip wolf
OOD_MUSH = 35    # risk_forage mushroom
OOD_G = 36       # Social attacker
OOD_V = 37       # Social innocent peer
OOD_N = 38       # Social unrelated neutral control
OOD_H = 39       # Social benign mover / *-eater control
OOD_X = 40       # Similarity probe base
OOD_XP = 41      # Similarity probe look-alike

# Placeholder base for on-the-fly random embeddings during training
NOVEL_BASE = 128
MAX_NOVEL = 8
EMB_INIT_STD = 0.02

# Scoring constants
H_FWD = 0.006
H_PERP = 0.003
LETHAL_BASE_WEIGHT = 3.0
LETHAL_HUNGER_EXP = -0.60
LETHAL_STEP_PENALTY = 20.0
SOLID_BLOCK_PENALTY = 5.0

DEFAULT_GAMMA = 0.70


def energy_to_state(energy: float, e_max: float = 100.0) -> float:
    """Continuous internal state `s = E / E_max - 0.5` (`s_0 = 0.0` neutral)."""
    u = float(np.clip(energy / max(1.0, float(e_max)), 0.0, 1.0))
    return u - 0.5


def state_to_ratio(s: float) -> float:
    """Map continuous state `s` to desire/fear drive ratio `r = 2^(-4s)`."""
    return float(2.0 ** (-4.0 * float(s)))


def ratio_to_state(r: float) -> float:
    """Inverse of `state_to_ratio`: `s = -0.25 * log2(r)`."""
    return float(-0.25 * math.log2(max(1e-6, float(r))))


def ratio_to_an_bn(r: float) -> tuple[float, float]:
    """Normalized `(a_n, b_n)` with `max(a_n, b_n) = 1.0` and `a_n / b_n = r`."""
    rf = max(1e-6, float(r))
    dn = max(rf, 1.0)
    return rf / dn, 1.0 / dn


def predator_prox_weight(r: float) -> float:
    """Option B (tiger-snatch) proximity deterrence around `P` (`d >= 1`).

    - Full / neutral (`r <= 1`): `3.0` (`d=1` penalty `2.10` > max food `1.83` -> keeps distance).
    - Very hungry / starving (`r = 4, 8`): eases to `1.31 / 0.86` (`d=1` penalty `0.91 / 0.60`),
      allowing daring snatches of food adjacent to `P`, while `d=0` (`cell == P`) stays strictly
      forbidden via `LETHAL_STEP_PENALTY = 20.0`.
    """
    rf = max(1e-6, float(r))
    return float(LETHAL_BASE_WEIGHT * min(1.0, rf ** LETHAL_HUNGER_EXP))


def encode_transition(
    prev_view: np.ndarray,
    prev_act: int | None,
    curr_view: np.ndarray,
) -> np.ndarray:
    """Encode `(o_{t-1}, a_{t-1}, o_t)` into `SEQ_LEN = 166` int16 token IDs."""
    seq = np.empty(SEQ_LEN, dtype=np.int16)
    seq[0] = ID_BOS
    seq[PREV_GRID_START:ACT_PREV_POS] = prev_view.reshape(-1)
    seq[ACT_PREV_POS] = ID_ACT_NONE if prev_act is None else ACT_IDS[int(prev_act)]
    seq[CURR_GRID_START:FB_POS] = curr_view.reshape(-1)
    seq[FB_POS] = ID_FB
    seq[SEP_POS] = ID_SEP
    return seq


def sample_batch_novel_vecs(
    batch_size: int,
    n_slots: int,
    d_model: int,
    device: str | torch.device,
    *,
    pair_meta: torch.Tensor | None = None,
    rng_torch: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample fresh `N(0, 0.02^2)` placeholder embeddings; enforce exact cosine on `(slot 0, slot 1)` if requested.

    `pair_meta`: optional `(B, 2)` float tensor where `[:, 0] > 0.5` flags a similarity pair and
    `[:, 1]` is the exact target cosine `alpha ∈ [0.3, 0.7]`.
    """
    vecs = torch.randn((batch_size, n_slots, d_model), device=device, generator=rng_torch) * EMB_INIT_STD
    if pair_meta is not None and n_slots >= 2:
        has_pair = pair_meta[:, 0] > 0.5
        if bool(has_pair.any()):
            alpha = pair_meta[has_pair, 1].to(device=device, dtype=vecs.dtype).unsqueeze(-1)
            target_norm = EMB_INIT_STD * math.sqrt(float(d_model))
            v0 = F.normalize(vecs[has_pair, 0], dim=-1, eps=1e-8)
            raw1 = vecs[has_pair, 1]
            v_orth = raw1 - (raw1 * v0).sum(dim=-1, keepdim=True) * v0
            v_orth = F.normalize(v_orth, dim=-1, eps=1e-8)
            v1 = alpha * v0 + torch.sqrt((1.0 - alpha * alpha).clamp_min(0.0)) * v_orth
            vecs[has_pair, 0] = v0 * target_norm
            vecs[has_pair, 1] = v1 * target_norm
    return vecs


def bfs_grid(grid: np.ndarray, sr: int, sc: int, blocked: set[int]) -> np.ndarray:
    """4-neighbor BFS shortest distances on any 2D int grid."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if int(grid[sr, sc]) in blocked:
        return dist
    dist[sr, sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        for dr, dc in DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] == -1 and int(grid[nr, nc]) not in blocked:
                dist[nr, nc] = nd
                q.append((nr, nc))
    return dist


def crop_ego_view(grid: np.ndarray, ar: int, ac: int) -> np.ndarray:
    """Return exact `(9, 9)` ego-centric view centered on `(ar, ac)`, wall-padded outside bounds."""
    h, w = grid.shape
    view = np.full((VIEW_SIZE, VIEW_SIZE), ID_WALL, dtype=np.int16)
    r0, r1 = ar - HALF, ar + HALF + 1
    c0, c1 = ac - HALF, ac + HALF + 1
    gr0, gr1 = max(0, r0), min(h, r1)
    gc0, gc1 = max(0, c0), min(w, c1)
    vr0, vc0 = gr0 - r0, gc0 - c0
    view[vr0 : vr0 + (gr1 - gr0), vc0 : vc0 + (gc1 - gc0)] = grid[gr0:gr1, gc0:gc1]
    view[HALF, HALF] = ID_SELF
    return view


def sample_connected_map(rng: np.random.Generator, size: int = 15) -> np.ndarray:
    """Sample a connected `size x size` walled map with interior corridors/pillars/rooms."""
    for _ in range(32):
        grid = np.full((size, size), ID_DOT, dtype=np.int16)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL

        mode = int(rng.integers(4))
        if mode == 0:
            # Scattered pillars / short wall segments
            n_seg = int(rng.integers(3, 8))
            for _ in range(n_seg):
                r = int(rng.integers(2, size - 2))
                c = int(rng.integers(2, size - 2))
                ln = int(rng.integers(1, 5))
                dr, dc = (0, 1) if rng.random() < 0.5 else (1, 0)
                for k in range(ln):
                    rr, cc = r + k * dr, c + k * dc
                    if 1 <= rr < size - 1 and 1 <= cc < size - 1:
                        grid[rr, cc] = ID_WALL
        elif mode == 1:
            # Cross / room divider with multiple doorways
            mr = int(rng.integers(4, size - 4))
            mc = int(rng.integers(4, size - 4))
            grid[mr, 1 : size - 1] = ID_WALL
            grid[1 : size - 1, mc] = ID_WALL
            for _ in range(3):
                grid[mr, int(rng.integers(1, size - 1))] = ID_DOT
                grid[int(rng.integers(1, size - 1)), mc] = ID_DOT
        elif mode == 2:
            # 1-2 parallel partition walls with openings
            horiz = bool(rng.random() < 0.5)
            n_walls = int(rng.integers(1, 3))
            for _ in range(n_walls):
                pos = int(rng.integers(3, size - 3))
                if horiz:
                    grid[pos, 1 : size - 1] = ID_WALL
                    for _ in range(2):
                        grid[pos, int(rng.integers(1, size - 1))] = ID_DOT
                else:
                    grid[1 : size - 1, pos] = ID_WALL
                    for _ in range(2):
                        grid[int(rng.integers(1, size - 1)), pos] = ID_DOT
        else:
            # Open arena with a few pillars
            for _ in range(int(rng.integers(2, 6))):
                grid[int(rng.integers(2, size - 2)), int(rng.integers(2, size - 2))] = ID_WALL

        empties = np.argwhere(grid == ID_DOT)
        if len(empties) < (size - 2) * (size - 2) * 0.55:
            continue
        sr, sc = int(empties[0, 0]), int(empties[0, 1])
        dist = bfs_grid(grid, sr, sc, {ID_WALL})
        if int((dist >= 0).sum()) == len(empties):
            return grid

    grid = np.full((size, size), ID_DOT, dtype=np.int16)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    return grid


def score_view(
    view: np.ndarray,
    entity_df: dict[int, tuple[float, float]],
    prev_act: int | None,
    state_val: float,
    *,
    gamma: float = DEFAULT_GAMMA,
    solid_codes: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unified multi-entity soft-obstacle dual-drive teacher score for `(N, E, S, W)`.

    - Innate `* = (1.0, 0.0)`, `^ = (0.0, 1.0)`.
    - Predator `P` follows Option B (tiger-snatch): `d=0` (`cell == P`) has unsuppressible
      `-20.0` penalty; `d >= 1` proximity deterrence scales as `predator_prox_weight(r) * gamma**d`.
    - Known solid neutral obstacles (`solid_codes`) block BFS paths like walls and incur
      `SOLID_BLOCK_PENALTY` if stepped into, without inducing proximity flight.
    - Heading inertia applies only when `prev_act is not None`.
    """
    r = state_to_ratio(state_val)
    an, bn = ratio_to_an_bn(r)
    w_pred = predator_prox_weight(r)
    solids = set(solid_codes) if solid_codes else set()

    eff_df: dict[int, tuple[float, float]] = {ID_STAR: (1.0, 0.0), ID_HAT: (0.0, 1.0)}
    eff_df.update(entity_df)

    obs_net: dict[int, float] = {}
    pos_net: dict[int, float] = {}
    for code, (wd, wf) in eff_df.items():
        net = float(an * wd - bn * wf)
        if net < -1e-5:
            obs_net[int(code)] = net
        elif net > 1e-5:
            pos_net[int(code)] = net

    blocked_safe = {ID_WALL} | set(obs_net.keys()) | solids
    blocked_wall = {ID_WALL} | solids
    pos_cells: list[tuple[int, int, float]] = []
    pred_cells: list[tuple[int, int]] = []
    for rr in range(VIEW_SIZE):
        for cc in range(VIEW_SIZE):
            v = int(view[rr, cc])
            if v == ID_PRED:
                pred_cells.append((rr, cc))
            elif v in pos_net:
                pos_cells.append((rr, cc, pos_net[v]))

    scores = np.full(4, -1e9, dtype=np.float32)
    legal = np.zeros(4, dtype=bool)
    opp = None if prev_act is None else OPPOSITE_IDX[int(prev_act)]

    for di, (dr, dc) in enumerate(DELTAS):
        nr, nc = HALF + dr, HALF + dc
        cell = int(view[nr, nc])
        if cell == ID_WALL:
            continue
        legal[di] = True

        dist_wall = bfs_grid(view, nr, nc, blocked_wall)
        pred_pen = 0.0
        if pred_cells:
            pds = [int(dist_wall[pr, pc]) for pr, pc in pred_cells if dist_wall[pr, pc] >= 0]
            if pds:
                pred_pen = w_pred * float(gamma ** min(pds))
            if cell == ID_PRED:
                pred_pen += LETHAL_STEP_PENALTY

        if cell in solids:
            forage = -SOLID_BLOCK_PENALTY + min(0.0, obs_net.get(cell, 0.0))
        elif cell in obs_net:
            best_direct = 0.0
            for pr, pc, nv in pos_cells:
                d = int(dist_wall[pr, pc])
                if d >= 0:
                    val = nv * float(gamma ** d)
                    if val > best_direct:
                        best_direct = val
            forage = obs_net[cell] + best_direct
        else:
            dist_safe = bfs_grid(view, nr, nc, blocked_safe)
            best_safe = 0.0
            for pr, pc, nv in pos_cells:
                d = int(dist_safe[pr, pc])
                if d >= 0:
                    val = nv * float(gamma ** d)
                    if val > best_safe:
                        best_safe = val
            forage = best_safe

        if prev_act is None:
            hb = 0.0
        elif di == int(prev_act):
            hb = H_FWD
        elif di == opp:
            hb = 0.0
        else:
            hb = H_PERP
        scores[di] = forage - pred_pen + hb

    return scores, legal


def teacher_action_probs(
    scores: np.ndarray,
    legal: np.ndarray,
    prev_act: int | None,
    *,
    straight_prob: float = 0.88,
    tol: float = 1e-4,
) -> np.ndarray:
    """Convert teacher scores to calibrated action probabilities.

    - Non-tied decisions remain exact 1-hot targets.
    - Open-water / tied decisions with forward+side options use a smooth persistent random walk
      (`straight_prob` forward, `1 - straight_prob` split equally across tied perpendicular turns,
      0 U-turn) so agents explore naturally without deterministic straight-only lock-in.
    """
    probs = np.zeros(4, dtype=np.float32)
    if not bool(legal.any()):
        return probs

    opp = None if prev_act is None else OPPOSITE_IDX[int(prev_act)]
    base = scores.astype(np.float64).copy()
    if prev_act is not None:
        for di in range(4):
            if not legal[di]:
                continue
            if di == int(prev_act):
                base[di] -= H_FWD
            elif di != opp:
                base[di] -= H_PERP

    max_base = float(base[legal].max())
    tied = legal & (base >= max_base - tol)
    tied_dirs = [di for di in range(4) if bool(tied[di])]
    if len(tied_dirs) == 1:
        probs[tied_dirs[0]] = 1.0
        return probs

    if prev_act is not None and bool(tied[int(prev_act)]):
        perps = [di for di in tied_dirs if di != int(prev_act) and di != opp]
        if perps:
            probs[int(prev_act)] = float(straight_prob)
            side_p = (1.0 - float(straight_prob)) / float(len(perps))
            for di in perps:
                probs[di] = float(side_p)
            return probs
        probs[int(prev_act)] = 1.0
        return probs

    cands = [di for di in tied_dirs if di != opp] if opp is not None else tied_dirs
    if not cands:
        cands = tied_dirs
    w = 1.0 / float(len(cands))
    for di in cands:
        probs[di] = float(w)
    return probs


def optimal_action_mask(scores: np.ndarray, legal: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Boolean mask of optimal legal actions."""
    if not bool(legal.any()):
        return legal.copy()
    return legal & (scores >= float(scores[legal].max()) - tol)

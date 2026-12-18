"""Coherent same-map `K = 16` developmental episode generator (`dragonfly/data.py`, v3).

Every episode is rolled out coherently on a single connected 15x15 map with ZERO mid-view
teleportation so every `(o_{t-1}, a_{t-1}, o_t, r_phys, s_t)` transition is 100% physically faithful.

Covers the 4 approved starter concept domains:
  1. `innate_conflict` (~15%): `*`, `^`, `#`, Option-B tiger-snatch predator `P`, dense `s` sweep
                               covering `r=2` (`s=-0.25`) flip boundary and `r=4..8` extremes.
  2. `novel_dynamics`  (~35%): 1-5 random-embedding novel symbols with explicit sub-quotas:
                               - 30% det + same-screen magnitude contrast + 6-10 step long-gap retention
                               - 35% stochastic risk mix (guided 3-5 contacts so BOTH gain & pain occur)
                               - 35% mid-episode reversal (guided pre-flip & post-flip contacts + recall)
  3. `similarity_pair` (~25%): `cos(X, X') ∈ [0.3, 0.7]` pairs — half same-class transfer, half opposite
                               counterexample splitting (1-2x X -> 1-2x X' with zero re-touch of X -> contrast).
  4. `bystander_social`(~25%): native 2-frame no-`x` predation (50% `G` swallows unique visible `V` so `V`
                               100% vanishes from `o_t`, ONLY `G` flips from shared `(0.5, 0.5)` prior to
                               `(0.0, 2.5)` while `V` stays `(0.5, 0.5)`) + balanced negative controls
                               (25% `H` eats `*`, 25% `H` & `V` single-file walk -> unchanged).
                               Surviving `V` peers and `G-*` / `V-*` recall pockets live outside the initial
                               9x9 witness window (`min_cheb = HALF + 2`), keeping the witness frame 100% clean
                               while giving high-contrast post-witness recall gradients.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import numpy as np

from dragonfly.env import (
    DELTAS,
    HALF,
    ID_DOT,
    ID_HAT,
    ID_PRED,
    ID_STAR,
    ID_WALL,
    MAX_NOVEL,
    NOVEL_BASE,
    SEQ_LEN,
    bfs_grid,
    crop_ego_view,
    encode_transition,
    optimal_action_mask,
    sample_connected_map,
    score_view,
    teacher_action_probs,
)

MAP_SIZE = 15
BELIEF_PRIOR = (0.5, 0.5)
BELIEF_EMA_ALPHA = 0.45
WITNESS_DANGER_DF = (0.0, 2.5)


def _empty_cells(grid: np.ndarray, exclude: set[tuple[int, int]]) -> list[tuple[int, int]]:
    pts = np.argwhere(grid == ID_DOT)
    return [(int(r), int(c)) for r, c in pts if (int(r), int(c)) not in exclude]


def _place_random(
    rng: np.random.Generator,
    grid: np.ndarray,
    code: int,
    count: int,
    exclude: set[tuple[int, int]],
    *,
    near: tuple[int, int] | None = None,
    max_cheb: int | None = None,
    min_cheb: int = 1,
) -> list[tuple[int, int]]:
    cands = _empty_cells(grid, exclude)
    if near is not None:
        nr, nc = near
        cands = [
            (r, c)
            for r, c in cands
            if max(abs(r - nr), abs(c - nc)) >= min_cheb
            and (max_cheb is None or max(abs(r - nr), abs(c - nc)) <= max_cheb)
        ]
    if not cands:
        return []
    rng.shuffle(cands)
    placed = []
    for r, c in cands[:count]:
        grid[r, c] = code
        placed.append((r, c))
    return placed


def _step_toward(
    rng: np.random.Generator,
    grid: np.ndarray,
    ar: int,
    ac: int,
    targets: set[int],
    avoid: set[int],
) -> int | None:
    """BFS on the full map to take 1 legal step toward the nearest cell in `targets`."""
    t_pos = np.argwhere(np.isin(grid, list(targets)))
    if len(t_pos) == 0:
        return None
    best_act = None
    best_d = 10**9
    for di in rng.permutation(4):
        dr, dc = DELTAS[int(di)]
        nr, nc = ar + dr, ac + dc
        cell = int(grid[nr, nc])
        if cell == ID_WALL or cell in avoid:
            continue
        if cell in targets:
            return int(di)
        dist = bfs_grid(grid, nr, nc, {ID_WALL} | avoid)
        for tr, tc in t_pos:
            d = int(dist[int(tr), int(tc)])
            if 0 <= d < best_d:
                best_d = d
                best_act = int(di)
    return best_act


def _safe_empty_move(
    rng: np.random.Generator,
    grid: np.ndarray,
    ar: int,
    ac: int,
    avoid: set[int],
    prefer_empty: bool = True,
) -> int:
    """Pick a legal move avoiding `avoid`, preferring empty `.` (or innate `*`/`^`)."""
    empty_dirs, fallback_dirs = [], []
    for di in rng.permutation(4):
        dr, dc = DELTAS[int(di)]
        cell = int(grid[ar + dr, ac + dc])
        if cell == ID_WALL or cell in avoid:
            continue
        if cell == ID_DOT:
            empty_dirs.append(int(di))
        else:
            fallback_dirs.append(int(di))
    if prefer_empty and empty_dirs:
        return empty_dirs[0]
    if fallback_dirs:
        return fallback_dirs[0]
    if empty_dirs:
        return empty_dirs[0]
    for di in rng.permutation(4):
        dr, dc = DELTAS[int(di)]
        cell = int(grid[ar + dr, ac + dc])
        if cell != ID_WALL and cell != ID_PRED:
            return int(di)
    return 0


def _inject_conflict_at(
    rng: np.random.Generator,
    grid: np.ndarray,
    cr: int,
    cc: int,
    kind: str,
) -> bool:
    """Place a spike-guarded, Option-B tiger-snatch, or pred-block `*` pattern anchored at `(cr, cc)`."""
    h, w = grid.shape
    for di in rng.permutation(4):
        dr, dc = DELTAS[int(di)]
        r1, c1 = cr + dr, cc + dc
        r2, c2 = cr + 2 * dr, cc + 2 * dc
        if not (1 <= r2 < h - 1 and 1 <= c2 < w - 1):
            continue
        if int(grid[r1, c1]) != ID_DOT or int(grid[r2, c2]) != ID_DOT:
            continue
        if kind == "spike_guard":
            grid[r1, c1] = ID_HAT
            grid[r2, c2] = ID_STAR
            return True
        if kind == "tiger_snatch":
            grid[r1, c1] = ID_STAR
            grid[r2, c2] = ID_PRED
            return True
        if kind == "pred_block":
            grid[r1, c1] = ID_PRED
            grid[r2, c2] = ID_STAR
            return True
    return False


def _make_novel_role(rng: np.random.Generator, mode_override: str | None = None, k_steps: int = 16) -> dict:
    """Create environment dynamics profile for one novel placeholder symbol."""
    if mode_override is None:
        u = rng.random()
        if u < 0.34:
            mode = "det_food"
        elif u < 0.68:
            mode = "det_poison"
        elif u < 0.80:
            mode = "neutral"
        elif u < 0.92:
            mode = "mix"
        else:
            mode = "rev"
    else:
        mode = mode_override

    if mode == "det_food":
        g = float(rng.uniform(0.15, 0.55))
        return {"mode": "det_food", "gain": g, "pain": 0.0, "consume": True, "solid": False, "flip": -1}
    if mode == "det_poison":
        p = float(rng.uniform(0.15, 0.60))
        solid = bool(rng.random() < 0.45)
        return {"mode": "det_poison", "gain": 0.0, "pain": p, "consume": False, "solid": solid, "flip": -1}
    if mode == "neutral":
        return {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": True, "flip": -1}
    if mode == "mix":
        p_good = float(rng.uniform(0.30, 0.70))
        g = float(rng.uniform(0.28, 0.45))
        p = float(rng.uniform(0.25, 0.60))
        both = bool(rng.random() < 0.12)
        return {
            "mode": "both" if both else "mix",
            "p_good": p_good,
            "gain": g,
            "pain": p,
            "consume": True,
            "solid": False,
            "flip": -1,
        }
    flip = int(rng.integers(5, 8)) if k_steps <= 20 else int(rng.integers(k_steps // 4, k_steps // 2))
    if rng.random() < 0.70:
        g1 = float(rng.uniform(0.25, 0.45)) if rng.random() < 0.75 else 0.0
        p2 = float(rng.uniform(0.25, 0.55))
        return {
            "mode": "rev",
            "gain": g1, "pain": 0.0,
            "gain2": 0.0, "pain2": p2,
            "consume": False, "solid": bool(rng.random() < 0.4), "flip": flip,
        }
    p1 = float(rng.uniform(0.20, 0.45))
    g2 = float(rng.uniform(0.25, 0.50))
    return {
        "mode": "rev",
        "gain": 0.0, "pain": p1,
        "gain2": g2, "pain2": 0.0,
        "consume": False, "solid": False, "flip": flip,
    }


def _sample_role_fb(
    rng: np.random.Generator,
    role: dict,
    step_t: int,
    touch_count: int = 0,
) -> tuple[float, float]:
    m = role["mode"]
    if m == "rev" and step_t >= role["flip"]:
        return float(role["gain2"]), float(role["pain2"])
    if m == "mix":
        if touch_count == 0:
            good = bool(rng.random() < role["p_good"])
            role["_first_good"] = good
        elif touch_count == 1 and rng.random() < 0.75:
            good = not bool(role.get("_first_good", True))
        else:
            good = bool(rng.random() < role["p_good"])
        return (float(role["gain"]), 0.0) if good else (0.0, float(role["pain"]))
    if m == "both":
        return float(role["gain"]), float(role["pain"])
    return float(role["gain"]), float(role["pain"])


def _step_roaming_entities(
    rng: np.random.Generator,
    grid: np.ndarray,
    code: int,
    ar: int,
    ac: int,
    prob: float,
    protected: set[tuple[int, int]] | None = None,
    bias_toward_agent: float = 0.0,
) -> None:
    """Occasionally move entities of `code` by 1 step onto empty `.` (never onto `@` or protected cells)."""
    pos_list = np.argwhere(grid == code)
    prot = protected or set()
    for pr, pc in pos_list:
        pr, pc = int(pr), int(pc)
        if (pr, pc) in prot or rng.random() >= prob:
            continue
        cur_d = abs(pr - ar) + abs(pc - ac)
        cands = []
        for di in rng.permutation(4):
            dr, dc = DELTAS[int(di)]
            nr, nc = pr + dr, pc + dc
            if (nr, nc) != (ar, ac) and (nr, nc) not in prot and int(grid[nr, nc]) == ID_DOT:
                cands.append((abs(nr - ar) + abs(nc - ac), nr, nc))
        if not cands:
            continue
        if bias_toward_agent > 0.0 and cur_d > 1 and rng.random() < bias_toward_agent:
            cands.sort(key=lambda x: x[0])
        _, nr, nc = cands[0]
        grid[pr, pc] = ID_DOT
        grid[nr, nc] = code


def _setup_bystander_initial(
    rng: np.random.Generator,
    grid: np.ndarray,
    ar: int,
    ac: int,
    actor_code: int,
    target_code: int,
    *,
    need_extra_step: bool = False,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None] | None:
    """Place `(p_actor, p_target)` adjacent strictly inside Chebyshev dist `2..3` of `(ar, ac)`."""
    h, w = grid.shape
    cands = []
    for r in range(max(1, ar - 3), min(h - 1, ar + 4)):
        for c in range(max(1, ac - 3), min(w - 1, ac + 4)):
            if max(abs(r - ar), abs(c - ac)) < 2 or int(grid[r, c]) != ID_DOT:
                continue
            for dr, dc in DELTAS:
                r2, c2 = r + dr, c + dc
                if not (1 <= r2 < h - 1 and 1 <= c2 < w - 1):
                    continue
                if max(abs(r2 - ar), abs(c2 - ac)) < 2 or max(abs(r2 - ar), abs(c2 - ac)) > 3:
                    continue
                if int(grid[r2, c2]) != ID_DOT:
                    continue
                if need_extra_step:
                    r3, c3 = r2 + dr, c2 + dc
                    if not (1 <= r3 < h - 1 and 1 <= c3 < w - 1):
                        continue
                    if max(abs(r3 - ar), abs(c3 - ac)) < 1 or max(abs(r3 - ar), abs(c3 - ac)) > 3:
                        continue
                    if int(grid[r3, c3]) != ID_DOT:
                        continue
                    cands.append(((r, c), (r2, c2), (r3, c3)))
                else:
                    cands.append(((r, c), (r2, c2), None))
    if not cands:
        return None
    p_a, p_t, p_e = cands[int(rng.integers(len(cands)))]
    grid[p_a] = actor_code
    grid[p_t] = target_code
    return p_a, p_t, p_e


def sample_coherent_episode(rng: np.random.Generator, k_steps: int = 16):
    """Roll out one coherent, zero-teleportation `k_steps` trajectory on a single 15x15 connected map.

    Returns:
        codes:     (K, SEQ_LEN) int16
        r_phys:    (K, 2) float32
        states:    (K, 1) float32
        acts:      (K,) uint8
        opts:      (K, 4) uint8
        flips:     (K,) uint8
        pair_meta: (2,) float32   -> (has_pair, alpha)
    """
    u_arch = rng.random()
    if u_arch < 0.15:
        arch = "innate_conflict"
    elif u_arch < 0.50:
        arch = "novel_dynamics"
    elif u_arch < 0.75:
        arch = "similarity_pair"
    else:
        arch = "bystander_social"

    # Open arenas (~18%, and ~35% for social so witness+recall corridors are clean and unobstructed)
    innate_open_cruise = bool(arch == "innate_conflict" and rng.random() < 0.25)
    if innate_open_cruise or rng.random() < (0.35 if arch == "bystander_social" else 0.15):
        grid = np.full((MAP_SIZE, MAP_SIZE), ID_DOT, dtype=np.int16)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
    else:
        grid = sample_connected_map(rng, size=MAP_SIZE)

    empties = _empty_cells(grid, set())
    if arch == "bystander_social":
        # Prefer starting near map center so there is room both for the 9x9 witness window and outer recall pockets!
        center_cands = [(r, c) for r, c in empties if 4 <= r <= MAP_SIZE - 5 and 4 <= c <= MAP_SIZE - 5]
        pool = center_cands if center_cands else empties
        ar, ac = pool[int(rng.integers(len(pool)))]
    else:
        ar, ac = empties[int(rng.integers(len(empties)))]

    pair_meta = np.zeros(2, dtype=np.float32)
    roles: dict[int, dict] = {}
    syms: list[int] = []
    belief: dict[int, tuple[float, float]] = {}
    touch_counts: dict[int, int] = {}

    nov_sub = "det"
    primary_sym: int | None = None
    sim_is_counterexample = False
    sim_ce_step = -1
    long_gap_sym: int | None = None
    gap_start = gap_end = -1
    social_mode = "none"
    social_hit_step = -1
    social_pending: tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None] | None = None
    social_actor = social_victim = -1
    social_waypoints: list[tuple[int, int]] = []
    social_wp_idx = 0
    solid_waypoints: list[tuple[int, int]] = []
    solid_wp_idx = 0

    # Continuous initial energy / state covering full [r=0.25 .. r=8] spectrum
    hold_neutral = False
    hold_starving = False
    u_st = rng.random()
    if arch == "innate_conflict":
        if u_st < 0.15:
            state_val = 0.0
            hold_neutral = True
        elif u_st < 0.35:
            state_val = -0.50
            hold_starving = True
        elif u_st < 0.58:
            state_val = float(rng.uniform(-0.38, -0.15))
        elif u_st < 0.80:
            state_val = float(rng.uniform(-0.75, -0.38))
        else:
            state_val = float(rng.uniform(0.15, 0.55))
    elif arch == "bystander_social":
        if u_st < 0.45:
            state_val = 0.0
            hold_neutral = True
        elif u_st < 0.85:
            state_val = float(rng.uniform(-0.50, -0.15))
        else:
            state_val = float(rng.uniform(0.10, 0.40))
    else:
        # Balanced neutral/full/hungry (~60% s>=0 across all 16 steps so unseen (0.5,0.5) is NOT
        # already attractive -> strong, crisp CE gradient into `g_food` as well as `g_pain`!)
        if u_st < 0.30:
            state_val = 0.0
            hold_neutral = True
        elif u_st < 0.65:
            state_val = float(rng.uniform(0.10, 0.55))
        else:
            state_val = float(rng.uniform(-0.65, -0.05))
    energy = (state_val + 0.5) * 100.0

    # --- All initial map placement happens at t=0 (zero mid-view teleportation) ---
    if arch == "innate_conflict":
        if innate_open_cruise:
            # Sparse/open cruising arena (trains calibrated open-space turning & zero structural leak)
            if rng.random() < 0.50:
                _place_random(rng, grid, ID_STAR, int(rng.integers(1, 3)), {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
        else:
            n_nov = 0 if rng.random() < 0.85 else int(rng.integers(1, 3))
            slot_perm = rng.permutation(MAX_NOVEL)
            for i in range(n_nov):
                sym = NOVEL_BASE + int(slot_perm[i])
                syms.append(sym)
                roles[sym] = _make_novel_role(rng, k_steps=k_steps)
            ckind = ("spike_guard", "tiger_snatch", "pred_block")[int(rng.integers(3))]
            _inject_conflict_at(rng, grid, ar, ac, ckind)
            for _ in range(3):
                c_pts = _empty_cells(grid, {(ar, ac)})
                if c_pts:
                    pr, pc = c_pts[int(rng.integers(len(c_pts)))]
                    _inject_conflict_at(rng, grid, pr, pc, ("spike_guard", "tiger_snatch", "pred_block")[int(rng.integers(3))])
            _place_random(rng, grid, ID_STAR, int(rng.integers(3, 6)), {(ar, ac)})
            _place_random(rng, grid, ID_HAT, int(rng.integers(3, 6)), {(ar, ac)})
            _place_random(rng, grid, ID_PRED, int(rng.integers(1, 3)), {(ar, ac)}, near=(ar, ac), min_cheb=3)
            for sym in syms:
                _place_random(rng, grid, sym, int(rng.integers(2, 4)), {(ar, ac)})

    elif arch == "novel_dynamics":
        u_sub = rng.random()
        if u_sub < 0.40:
            nov_sub = "det"
        elif u_sub < 0.70:
            nov_sub = "mix"
        else:
            nov_sub = "rev"

        n_nov = int(rng.integers(1, 6)) if nov_sub == "det" else int(rng.integers(1, 4))
        slot_perm = rng.permutation(MAX_NOVEL)
        syms = [NOVEL_BASE + int(slot_perm[i]) for i in range(n_nov)]
        primary_sym = syms[0]

        if nov_sub == "mix":
            roles[primary_sym] = _make_novel_role(rng, mode_override="mix", k_steps=k_steps)
            for sym in syms[1:]:
                roles[sym] = _make_novel_role(rng, k_steps=k_steps)
        elif nov_sub == "rev":
            roles[primary_sym] = _make_novel_role(rng, mode_override="rev", k_steps=k_steps)
            for sym in syms[1:]:
                roles[sym] = _make_novel_role(rng, k_steps=k_steps)
        else:
            is_solid_contrast_ep = bool(rng.random() < 0.55)
            if is_solid_contrast_ep:
                # Dedicated impassable solid-obstacle routing episode (75% solid_neutral lanternfish, 25% solid_biter).
                # Uses clean open arena + close `[entrance][sym][*]` guard barriers so starving (E=0) & full agents
                # get high-density routing-around gradients that cleanly separate impassable obstacles from soft spikes `^`.
                grid = np.full((MAP_SIZE, MAP_SIZE), ID_DOT, dtype=np.int16)
                grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = ID_WALL
                ar, ac = MAP_SIZE // 2, MAP_SIZE // 2
                if rng.random() < 0.75:
                    roles[syms[0]] = {
                        "mode": "neutral", "gain": 0.0, "pain": 0.0,
                        "consume": False, "solid": True, "flip": -1,
                    }
                else:
                    roles[syms[0]] = {
                        "mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.25, 0.50)),
                        "consume": False, "solid": True, "flip": -1,
                    }
                for sym in syms[1:]:
                    roles[sym] = _make_novel_role(rng, k_steps=k_steps)
                u_sn = rng.random()
                if u_sn < 0.65:
                    state_val = float(rng.uniform(-0.75, -0.38))
                    hold_neutral = False
                    hold_starving = bool(rng.random() < 0.55)
                elif u_sn < 0.80:
                    state_val = float(rng.uniform(-0.38, -0.15))
                    hold_neutral = False
                elif u_sn < 0.90:
                    state_val = 0.0
                    hold_neutral = True
                else:
                    state_val = float(rng.uniform(0.15, 0.50))
                    hold_neutral = False
                energy = (state_val + 0.5) * 100.0
            elif n_nov >= 2 and rng.random() < 0.50:
                if rng.random() < 0.5:
                    roles[syms[0]] = {"mode": "det_food", "gain": float(rng.uniform(0.14, 0.22)), "pain": 0.0, "consume": True, "solid": False, "flip": -1}
                    roles[syms[1]] = {"mode": "det_food", "gain": float(rng.uniform(0.42, 0.55)), "pain": 0.0, "consume": True, "solid": False, "flip": -1}
                else:
                    roles[syms[0]] = {"mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.14, 0.22)), "consume": False, "solid": False, "flip": -1}
                    roles[syms[1]] = {"mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.45, 0.60)), "consume": False, "solid": True, "flip": -1}
                for sym in syms[2:]:
                    roles[sym] = _make_novel_role(rng, k_steps=k_steps)
            else:
                for sym in syms:
                    roles[sym] = _make_novel_role(rng, k_steps=k_steps)
            if not is_solid_contrast_ep and rng.random() < 0.55:
                long_gap_sym = primary_sym
                if k_steps <= 20:
                    gap_len = int(rng.integers(6, 10))
                    gap_start = int(rng.integers(2, 5))
                else:
                    gap_len = int(rng.integers(k_steps // 3, (2 * k_steps) // 3))
                    gap_start = int(rng.integers(4, 10))
                gap_end = min(k_steps - 4, gap_start + gap_len)

        if roles[primary_sym]["solid"] and roles[primary_sym]["mode"] in ("neutral", "det_poison") and nov_sub == "det":
            # 1) Place ONE isolated standalone `primary_sym` at dist 2 (NO `*` adjacent!) so the initial
            #    approach (t=1, quiet=1) teaches zero-write in open water and the initial bump (t=2, quiet=0)
            #    forces WriteHead to detect pure 2-frame bounce (`o_{t-1} == o_t`) with zero `*`-behind shortcut!
            # 2) Place 3 `[entrance] [primary_sym] [*]` guard triples in the remaining 3 directions (dist 3..4)
            #    so post-bump steps (t=3..K-1) deliver high-density starving E=0 routing gradients!
            dirs_perm = list(rng.permutation(4))
            d_iso = int(dirs_perm[0])
            idr, idc = DELTAS[d_iso]
            ir, ic = ar + 2 * idr, ac + 2 * idc
            if 1 <= ir < MAP_SIZE - 1 and 1 <= ic < MAP_SIZE - 1 and int(grid[ir, ic]) == ID_DOT:
                grid[ir, ic] = primary_sym
            else:
                _place_random(rng, grid, primary_sym, 1, {(ar, ac)}, near=(ar, ac), min_cheb=1, max_cheb=2)

            placed_guards = 0
            for di in dirs_perm[1:]:
                dr, dc = DELTAS[int(di)]
                er, ec = ar + 2 * dr, ac + 2 * dc
                pr, pc = ar + 3 * dr, ac + 3 * dc
                sr, sc = ar + 4 * dr, ac + 4 * dc
                if (
                    1 <= sr < MAP_SIZE - 1
                    and 1 <= sc < MAP_SIZE - 1
                    and int(grid[er, ec]) == ID_DOT
                    and int(grid[pr, pc]) == ID_DOT
                    and int(grid[sr, sc]) == ID_DOT
                ):
                    grid[pr, pc] = primary_sym
                    grid[sr, sc] = ID_STAR
                    solid_waypoints.append((er, ec))
                    placed_guards += 1
            if placed_guards < 2:
                p_placed = _place_random(rng, grid, primary_sym, 2, {(ar, ac)}, near=(ar, ac), min_cheb=2, max_cheb=4)
                for pr, pc in p_placed:
                    for di in rng.permutation(4):
                        dr, dc = DELTAS[int(di)]
                        sr, sc = pr + dr, pc + dc
                        er, ec = pr - dr, pc - dc
                        if 1 <= sr < MAP_SIZE - 1 and 1 <= sc < MAP_SIZE - 1 and 1 <= er < MAP_SIZE - 1 and 1 <= ec < MAP_SIZE - 1:
                            if int(grid[sr, sc]) == ID_DOT and int(grid[er, ec]) == ID_DOT and (sr, sc) != (ar, ac):
                                grid[sr, sc] = ID_STAR
                                solid_waypoints.append((er, ec))
                                break
        else:
            _place_random(rng, grid, primary_sym, 2, {(ar, ac)}, near=(ar, ac), min_cheb=1, max_cheb=2)
            _place_random(rng, grid, primary_sym, int(rng.integers(5, 8)), {(ar, ac)}, near=(ar, ac), min_cheb=2)
        if solid_waypoints:
            # Keep extra clutter strictly outside the initial approach/bump open-water window!
            for sym in syms[1:]:
                _place_random(rng, grid, sym, int(rng.integers(2, 4)), {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
            _place_random(rng, grid, ID_STAR, int(rng.integers(1, 3)), {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
            _place_random(rng, grid, ID_HAT, int(rng.integers(1, 3)), {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
        else:
            for sym in syms[1:]:
                _place_random(rng, grid, sym, int(rng.integers(4, 7)), {(ar, ac)}, near=(ar, ac), min_cheb=1)
            _place_random(rng, grid, ID_STAR, int(rng.integers(2, 5)), {(ar, ac)})
            _place_random(rng, grid, ID_HAT, int(rng.integers(2, 5)), {(ar, ac)})
            if rng.random() < 0.30:
                _place_random(rng, grid, ID_PRED, int(rng.integers(1, 3)), {(ar, ac)}, near=(ar, ac), min_cheb=3)

    elif arch == "similarity_pair":
        alpha = float(rng.uniform(0.30, 0.70))
        pair_meta[0] = 1.0
        pair_meta[1] = alpha
        sym_x = NOVEL_BASE + 0
        sym_xp = NOVEL_BASE + 1
        extra_n = int(rng.integers(0, 2))
        syms = [sym_x, sym_xp] + [NOVEL_BASE + 2 + i for i in range(extra_n)]

        x_is_food = bool(rng.random() < 0.5)
        sim_is_counterexample = bool(rng.random() < 0.5)
        if x_is_food:
            roles[sym_x] = {"mode": "det_food", "gain": float(rng.uniform(0.28, 0.45)), "pain": 0.0, "consume": True, "solid": False, "flip": -1}
            if sim_is_counterexample:
                roles[sym_xp] = {"mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.28, 0.50)), "consume": False, "solid": False, "flip": -1}
            else:
                roles[sym_xp] = {"mode": "det_food", "gain": roles[sym_x]["gain"], "pain": 0.0, "consume": True, "solid": False, "flip": -1}
        else:
            roles[sym_x] = {"mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.25, 0.50)), "consume": False, "solid": False, "flip": -1}
            if sim_is_counterexample:
                roles[sym_xp] = {"mode": "det_food", "gain": float(rng.uniform(0.30, 0.48)), "pain": 0.0, "consume": True, "solid": False, "flip": -1}
            else:
                roles[sym_xp] = {"mode": "det_poison", "gain": 0.0, "pain": roles[sym_x]["pain"], "consume": False, "solid": False, "flip": -1}
        for sym in syms[2:]:
            roles[sym] = _make_novel_role(rng, k_steps=k_steps)

        if sim_is_counterexample:
            sim_ce_step = int(rng.integers(5, 8)) if k_steps <= 20 else int(rng.integers(8, min(20, max(10, k_steps // 3))))
        else:
            sim_ce_step = -1

        _place_random(rng, grid, sym_x, 2, {(ar, ac)}, near=(ar, ac), min_cheb=1, max_cheb=2)
        xs = _place_random(rng, grid, sym_x, 6, {(ar, ac)}, near=(ar, ac), min_cheb=2)
        for xr, xc in xs[:4]:
            _place_random(rng, grid, sym_xp, 1, {(ar, ac)}, near=(xr, xc), min_cheb=1, max_cheb=2)
        _place_random(rng, grid, sym_xp, 4, {(ar, ac)}, near=(ar, ac), min_cheb=2)
        for sym in syms[2:]:
            _place_random(rng, grid, sym, int(rng.integers(2, 4)), {(ar, ac)})
        _place_random(rng, grid, ID_STAR, int(rng.integers(1, 4)), {(ar, ac)})
        _place_random(rng, grid, ID_HAT, int(rng.integers(1, 4)), {(ar, ac)})

    else:
        # Native 2-frame bystander social learning (NO duplicate V inside witness window -> V 100% vanishes in o_t!)
        slot_perm = rng.permutation(MAX_NOVEL)
        social_actor = NOVEL_BASE + int(slot_perm[0])
        social_victim = NOVEL_BASE + int(slot_perm[1])
        syms = [social_actor, social_victim]
        u_soc = rng.random()
        if u_soc < 0.40:
            social_mode = "predation"
            roles[social_actor] = {"mode": "det_poison", "gain": 0.0, "pain": float(rng.uniform(0.30, 0.55)), "consume": False, "solid": True, "flip": -1}
            roles[social_victim] = {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": False, "flip": -1}
        elif u_soc < 0.65:
            social_mode = "eat_star"
            roles[social_actor] = {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": False, "flip": -1}
            roles[social_victim] = {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": False, "flip": -1}
        else:
            social_mode = "walk_benign"
            roles[social_actor] = {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": False, "flip": -1}
            roles[social_victim] = {"mode": "neutral", "gain": 0.0, "pain": 0.0, "consume": False, "solid": False, "flip": -1}

        social_hit_step = 1
        target_tok = ID_STAR if social_mode == "eat_star" else social_victim
        social_pending = _setup_bystander_initial(
            rng, grid, ar, ac, social_actor, target_tok, need_extra_step=(social_mode == "walk_benign")
        )
        prot_init = {(ar, ac)}
        if social_pending is not None:
            prot_init |= {social_pending[0], social_pending[1]}
            if social_pending[2] is not None:
                prot_init.add(social_pending[2])

        # Place walled 1-tile doorway alcoves `# G #` / `# V #` guarding `*` (zero teleportation!):
        # Because `*` inside an alcove is ONLY reachable through the doorway cell, EVERY step near a G-alcove
        # changes opt_s if G is dangerous, and EVERY step near a V-alcove penalizes false danger on V!
        def _place_alcove_pocket(guard_code: int, min_d: int, max_d: int) -> tuple[int, int] | None:
            cands = [
                (r, c) for r, c in _empty_cells(grid, prot_init)
                if min_d <= max(abs(r - ar), abs(c - ac)) <= max_d
                and 2 <= r <= MAP_SIZE - 3 and 2 <= c <= MAP_SIZE - 3
            ]
            rng.shuffle(cands)
            for gr, gc in cands:
                # Choose direction facing away from `@` for the alcove interior `*`
                dirs_out = sorted(
                    range(4),
                    key=lambda di: -(abs((gr + DELTAS[di][0]) - ar) + abs((gc + DELTAS[di][1]) - ac)),
                )
                for di in dirs_out:
                    dr, dc = DELTAS[di]
                    pr, pc = -dc, dr  # perpendicular
                    sr, sc = gr + dr, gc + dc  # `*` interior cell
                    ent_r, ent_c = gr - dr, gc - dc  # entrance cell facing `@`
                    walls = [
                        (gr + pr, gc + pc), (gr - pr, gc - pc),
                        (sr + pr, sc + pc), (sr - pr, sc - pc),
                        (sr + dr, sc + dc),
                    ]
                    needed = [(gr, gc), (sr, sc), (ent_r, ent_c)] + walls
                    if any(not (1 <= rr < MAP_SIZE - 1 and 1 <= cc < MAP_SIZE - 1) for rr, cc in needed):
                        continue
                    if any((rr, cc) in prot_init for rr, cc in needed):
                        continue
                    if any(int(grid[rr, cc]) != ID_DOT for rr, cc in [(gr, gc), (sr, sc), (ent_r, ent_c)]):
                        continue
                    for wr, wc in walls:
                        grid[wr, wc] = ID_WALL
                        prot_init.add((wr, wc))
                    grid[gr, gc] = guard_code
                    grid[sr, sc] = ID_STAR
                    prot_init.update({(gr, gc), (sr, sc), (ent_r, ent_c)})
                    return (ent_r, ent_c)
            return None

        g_entrances: list[tuple[int, int]] = []
        v_entrances: list[tuple[int, int]] = []
        # Keep BOTH extra G/H and extra V strictly outside the initial 9x9 witness window (min_d >= 5..6)
        # so the step-1 witness transition has ONLY 1 actor + 1 target in view (zero clutter)!
        for _ in range(3):
            ent = _place_alcove_pocket(social_actor, HALF + 1, 7)
            if ent is not None:
                g_entrances.append(ent)
        for _ in range(3):
            ent = _place_alcove_pocket(social_victim, HALF + 2, 7)
            if ent is not None:
                v_entrances.append(ent)
        if not g_entrances:
            _place_random(rng, grid, social_actor, 3, prot_init, near=(ar, ac), min_cheb=HALF + 1, max_cheb=7)
        if not v_entrances:
            _place_random(rng, grid, social_victim, 3, prot_init, near=(ar, ac), min_cheb=HALF + 2, max_cheb=7)
        if rng.random() < 0.55:
            social_waypoints = v_entrances[:1] + g_entrances[:1] + v_entrances[1:2] + g_entrances[1:2]
        else:
            social_waypoints = g_entrances[:1] + v_entrances[:1] + g_entrances[1:2] + v_entrances[1:2]

    for sym in syms:
        belief[sym] = BELIEF_PRIOR
        touch_counts[sym] = 0
    known_solid: set[int] = set()

    def get_causal_belief() -> dict[int, tuple[float, float]]:
        out = dict(belief)
        if arch == "similarity_pair":
            sym_x, sym_xp = NOVEL_BASE + 0, NOVEL_BASE + 1
            if touch_counts[sym_x] > 0 and touch_counts[sym_xp] == 0:
                a = float(pair_meta[1])
                bx = belief[sym_x]
                out[sym_xp] = (
                    a * bx[0] + (1.0 - a) * BELIEF_PRIOR[0],
                    a * bx[1] + (1.0 - a) * BELIEF_PRIOR[1],
                )
        return out

    def record_self_contact(sym: int, fb_g: float, fb_p: float) -> None:
        wd_obs = fb_g / 0.30
        wf_obs = fb_p / 0.25
        if touch_counts[sym] == 0:
            belief[sym] = (wd_obs, wf_obs)
        else:
            old_d, old_f = belief[sym]
            belief[sym] = (
                (1.0 - BELIEF_EMA_ALPHA) * old_d + BELIEF_EMA_ALPHA * wd_obs,
                (1.0 - BELIEF_EMA_ALPHA) * old_f + BELIEF_EMA_ALPHA * wf_obs,
            )
        touch_counts[sym] += 1

    ep_codes = np.empty((k_steps, SEQ_LEN), dtype=np.int16)
    ep_rphys = np.zeros((k_steps, 2), dtype=np.float32)
    ep_states = np.zeros((k_steps, 1), dtype=np.float32)
    ep_acts = np.empty((k_steps,), dtype=np.uint8)
    ep_opts = np.empty((k_steps, 4), dtype=np.uint8)
    ep_flips = np.zeros((k_steps,), dtype=np.uint8)
    ep_act_probs = np.zeros((k_steps, 4), dtype=np.float32)
    ep_quiet = np.ones((k_steps,), dtype=np.uint8)

    curr_view = crop_ego_view(grid, ar, ac)
    prev_act: int | None = None
    post_flip_touches = 0

    for t in range(k_steps):
        is_event = False
        if t == 0:
            prev_view = curr_view
            fb = (0.0, 0.0)
        else:
            prev_view = curr_view
            avoid_exec = {ID_PRED} | known_solid
            a_exec: int | None = None

            if arch == "bystander_social" and t <= social_hit_step and social_pending is not None:
                p_a, p_t, p_e = social_pending
                forbidden = {p_a, p_t} | ({p_e} if p_e is not None else set())
                max_allow = HALF - 1 if t < social_hit_step else HALF
                for di in rng.permutation(4):
                    dr, dc = DELTAS[int(di)]
                    nr, nc = ar + dr, ac + dc
                    if int(grid[nr, nc]) == ID_DOT and (nr, nc) not in forbidden:
                        if max(abs(p_a[0] - nr), abs(p_a[1] - nc)) <= max_allow and max(abs(p_t[0] - nr), abs(p_t[1] - nc)) <= max_allow:
                            if p_e is None or max(abs(p_e[0] - nr), abs(p_e[1] - nc)) <= max_allow:
                                # Also ensure no outer V enters `@`'s 9x9 view during the witness step!
                                v_tmp = crop_ego_view(grid, nr, nc)
                                if social_mode != "predation" or int((v_tmp == social_victim).sum()) <= 1:
                                    a_exec = int(di)
                                    break
                if a_exec is None:
                    a_exec = _safe_empty_move(rng, grid, ar, ac, avoid_exec | {social_actor, social_victim})

            elif arch == "bystander_social":
                # Keep learning purely observational; patrol between G-alcove and V-alcove entrances!
                avoid_exec = avoid_exec | {social_actor, social_victim}
                if t >= social_hit_step + 1 and social_waypoints:
                    if (ar, ac) == social_waypoints[social_wp_idx]:
                        social_wp_idx = (social_wp_idx + 1) % len(social_waypoints)
                    tr, tc = social_waypoints[social_wp_idx]
                    best_d = 10**9
                    for di in rng.permutation(4):
                        dr, dc = DELTAS[int(di)]
                        nr, nc = ar + dr, ac + dc
                        cell = int(grid[nr, nc])
                        if cell == ID_WALL or cell in avoid_exec:
                            continue
                        dist = bfs_grid(grid, nr, nc, {ID_WALL} | avoid_exec)
                        d_wp = int(dist[tr, tc])
                        if 0 <= d_wp < best_d:
                            best_d = d_wp
                            a_exec = int(di)
                if a_exec is None:
                    a_exec = _safe_empty_move(rng, grid, ar, ac, avoid_exec, prefer_empty=True)

            elif arch == "similarity_pair":
                sym_x, sym_xp = NOVEL_BASE + 0, NOVEL_BASE + 1
                if touch_counts[sym_x] == 0 and t <= 6:
                    a_exec = _step_toward(rng, grid, ar, ac, {sym_x}, avoid_exec | {sym_xp})
                elif touch_counts[sym_x] == 1 and t <= 6 and rng.random() < 0.50:
                    a_exec = _step_toward(rng, grid, ar, ac, {sym_x}, avoid_exec | {sym_xp})
                elif sim_is_counterexample and t >= sim_ce_step and touch_counts[sym_xp] < 2:
                    a_exec = _step_toward(rng, grid, ar, ac, {sym_xp}, avoid_exec | {sym_x})
                elif sim_is_counterexample and touch_counts[sym_xp] >= 1:
                    avoid_exec = avoid_exec | {sym_x}
                elif not sim_is_counterexample and touch_counts[sym_xp] == 0:
                    avoid_exec = avoid_exec | {sym_xp}

            elif arch == "novel_dynamics" and primary_sym is not None:
                mix_phase_end = 9 if k_steps <= 20 else max(18, k_steps // 2)
                mix_target_touches = 4 if k_steps <= 20 else 6
                if nov_sub == "mix":
                    if t <= mix_phase_end and touch_counts[primary_sym] < mix_target_touches:
                        a_exec = _step_toward(rng, grid, ar, ac, {primary_sym}, avoid_exec)
                    elif t > mix_phase_end and not bool((curr_view == primary_sym).any()):
                        a_exec = _step_toward(rng, grid, ar, ac, {primary_sym}, avoid_exec)
                elif nov_sub == "rev":
                    fstep = roles[primary_sym]["flip"]
                    rev_avoid = avoid_exec - {primary_sym}
                    if t < fstep and touch_counts[primary_sym] < 2:
                        a_exec = _step_toward(rng, grid, ar, ac, {primary_sym}, rev_avoid)
                    elif t >= fstep and post_flip_touches < 2:
                        a_exec = _step_toward(rng, grid, ar, ac, {primary_sym}, rev_avoid)
                    elif t >= fstep and not bool((curr_view == primary_sym).any()):
                        a_exec = _step_toward(rng, grid, ar, ac, {primary_sym}, rev_avoid)
                else:
                    if long_gap_sym is not None and gap_start <= t <= gap_end:
                        avoid_exec = avoid_exec | {long_gap_sym}
                    elif long_gap_sym is not None and t > gap_end and not bool((curr_view == long_gap_sym).any()):
                        a_exec = _step_toward(rng, grid, ar, ac, {long_gap_sym}, avoid_exec)
                    elif solid_waypoints and touch_counts[primary_sym] > 0:
                        # Patrol directly between close `[entrance] [primary_sym] [*]` contrast points
                        # without consuming the guard `*` so every visit creates crisp solid-vs-soft gradients!
                        if (ar, ac) == solid_waypoints[solid_wp_idx]:
                            solid_wp_idx = (solid_wp_idx + 1) % len(solid_waypoints)
                        tr, tc = solid_waypoints[solid_wp_idx]
                        wp_avoid = avoid_exec | {ID_STAR, primary_sym}
                        best_d = 10**9
                        for di in rng.permutation(4):
                            dr, dc = DELTAS[int(di)]
                            nr, nc = ar + dr, ac + dc
                            cell = int(grid[nr, nc])
                            if cell == ID_WALL or cell in wp_avoid:
                                continue
                            dist = bfs_grid(grid, nr, nc, {ID_WALL} | wp_avoid)
                            d_wp = int(dist[tr, tc])
                            if 0 <= d_wp < best_d:
                                best_d = d_wp
                                a_exec = int(di)
                    else:
                        unseen = [s for s in syms if touch_counts[s] == 0]
                        if unseen and (t <= 6 or rng.random() < 0.50):
                            a_exec = _step_toward(rng, grid, ar, ac, {unseen[0]}, avoid_exec)

            if a_exec is None:
                prev_sc, prev_leg = score_view(prev_view, get_causal_belief(), prev_act, state_val, solid_codes=known_solid)
                prev_probs = teacher_action_probs(prev_sc, prev_leg, prev_act)
                safe_probs = np.array(
                    [
                        prev_probs[di]
                        if int(grid[ar + DELTAS[di][0], ac + DELTAS[di][1]]) not in avoid_exec
                        else 0.0
                        for di in range(4)
                    ],
                    dtype=np.float64,
                )
                sp_sum = float(safe_probs.sum())
                if sp_sum > 1e-6 and rng.random() < 0.82:
                    a_exec = int(rng.choice(4, p=safe_probs / sp_sum))
                else:
                    a_exec = _safe_empty_move(rng, grid, ar, ac, avoid_exec, prefer_empty=(rng.random() < 0.6))

            # --- Execute `@`'s move on the real map ---
            dr, dc = DELTAS[int(a_exec)]
            nr, nc = ar + dr, ac + dc
            cell = int(grid[nr, nc])
            fb_g, fb_p = 0.0, 0.0

            if cell == ID_WALL or cell == ID_PRED:
                pass
            elif cell == ID_DOT:
                ar, ac = nr, nc
            elif cell == ID_STAR:
                ar, ac = nr, nc
                grid[nr, nc] = ID_DOT
                fb_g = 0.30
                if not innate_open_cruise:
                    _place_random(rng, grid, ID_STAR, 1, {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
            elif cell == ID_HAT:
                ar, ac = nr, nc
                fb_p = 0.25
            elif cell in roles:
                is_event = True
                role = roles[cell]
                fb_g, fb_p = _sample_role_fb(rng, role, t, touch_count=touch_counts[cell])
                if not role["solid"]:
                    ar, ac = nr, nc
                    if role["consume"]:
                        grid[nr, nc] = ID_DOT
                        _place_random(rng, grid, cell, 1, {(ar, ac)}, near=(ar, ac), min_cheb=HALF + 1)
                if role["flip"] > 0 and t >= role["flip"]:
                    post_flip_touches += 1
                record_self_contact(cell, fb_g, fb_p)
                if role["solid"] and fb_g == 0.0:
                    known_solid.add(cell)
                else:
                    known_solid.discard(cell)

            # --- Execute simultaneous world dynamics on step (t-1 -> t) ---
            if arch == "bystander_social" and t == social_hit_step and social_pending is not None:
                p_a, p_t, p_e = social_pending
                if social_mode == "predation":
                    is_event = True
                    grid[p_a] = ID_DOT
                    grid[p_t] = social_actor
                    belief[social_actor] = WITNESS_DANGER_DF
                elif social_mode == "eat_star":
                    grid[p_a] = ID_DOT
                    grid[p_t] = social_actor
                elif social_mode == "walk_benign" and p_e is not None:
                    grid[p_a] = ID_DOT
                    grid[p_t] = social_actor
                    grid[p_e] = social_victim
                social_pending = None
            else:
                prot_now = set()
                if social_pending is not None:
                    prot_now |= {social_pending[0], social_pending[1]}
                    if social_pending[2] is not None:
                        prot_now.add(social_pending[2])
                if arch != "innate_conflict" and arch != "bystander_social":
                    _step_roaming_entities(rng, grid, ID_PRED, ar, ac, prob=0.20, protected=prot_now)

            # Keep neutral/starving stretches cleanly held when requested
            if hold_neutral and fb_g == 0.0 and fb_p == 0.0:
                state_val = 0.0
            elif hold_starving and fb_g == 0.0:
                state_val = -0.50
                energy = 0.0
            else:
                energy = float(np.clip(energy - 0.8 + fb_g * 30.0 - fb_p * 35.0, -25.0, 105.0))
                state_val = float(np.clip(energy / 100.0 - 0.5, -0.75, 0.55))
            if arch == "innate_conflict" and not hold_starving and rng.random() < 0.25:
                u_ic = rng.random()
                if u_ic < 0.15:
                    state_val = 0.0
                elif u_ic < 0.45:
                    state_val = float(rng.uniform(-0.38, -0.15))
                elif u_ic < 0.80:
                    state_val = float(rng.uniform(-0.75, -0.38))
                else:
                    state_val = float(rng.uniform(0.15, 0.55))
                energy = (state_val + 0.5) * 100.0
            elif arch == "novel_dynamics" and nov_sub == "mix" and t >= (10 if k_steps <= 20 else max(18, k_steps // 2)) and rng.random() < 0.45:
                state_val = float(rng.uniform(-0.60, -0.25)) if rng.random() < 0.5 else float(rng.uniform(0.15, 0.50))
                energy = (state_val + 0.5) * 100.0
            elif (
                arch == "novel_dynamics"
                and primary_sym is not None
                and touch_counts[primary_sym] > 0
                and (roles[primary_sym]["mode"] == "neutral" or (roles[primary_sym]["solid"] and roles[primary_sym]["mode"] == "det_poison"))
                and rng.random() < 0.35
            ):
                # Sweep starving/hungry/full after contacting solid/soft obstacles so E=0 routing stays rock-solid
                u_sw = rng.random()
                if u_sw < 0.55:
                    state_val = float(rng.uniform(-0.70, -0.35))
                elif u_sw < 0.80:
                    state_val = 0.0
                else:
                    state_val = float(rng.uniform(0.15, 0.50))
                energy = (state_val + 0.5) * 100.0

            fb = (float(fb_g), float(fb_p))
            prev_act = int(a_exec)
            curr_view = crop_ego_view(grid, ar, ac)

        ep_codes[t] = encode_transition(prev_view, prev_act, curr_view)
        ep_rphys[t] = fb
        ep_states[t, 0] = state_val
        ep_quiet[t] = 0 if is_event else 1

        cur_belief = get_causal_belief()
        sc_s, leg_s = score_view(curr_view, cur_belief, prev_act, state_val, solid_codes=known_solid)
        probs_s = teacher_action_probs(sc_s, leg_s, prev_act)
        p64 = probs_s.astype(np.float64)
        s64 = float(p64.sum())
        if s64 > 0.0:
            p64 = p64 / s64
        else:
            p64 = np.full(4, 0.25, dtype=np.float64)
            probs_s = p64.astype(np.float32)
        opt_s = probs_s > 0.0
        act_idx = int(rng.choice(4, p=p64))
        ep_acts[t] = act_idx
        ep_opts[t] = opt_s.astype(np.uint8)
        ep_act_probs[t] = probs_s

        is_flip = False
        if abs(state_val) > 1e-4:
            sc_0, leg_0 = score_view(curr_view, cur_belief, prev_act, 0.0, solid_codes=known_solid)
            opt_0 = optimal_action_mask(sc_0, leg_0)
            is_flip = not bool((opt_0 & opt_s).any())
        ep_flips[t] = 1 if is_flip else 0

    return ep_codes, ep_rphys, ep_states, ep_acts, ep_opts, ep_flips, pair_meta, ep_act_probs, ep_quiet


def _gen_worker(args):
    seed_base, count, k_steps = args
    rng = np.random.default_rng(seed_base)
    codes = np.empty((count, k_steps, SEQ_LEN), dtype=np.int16)
    rphys = np.empty((count, k_steps, 2), dtype=np.float32)
    states = np.empty((count, k_steps, 1), dtype=np.float32)
    acts = np.empty((count, k_steps), dtype=np.uint8)
    opts = np.empty((count, k_steps, 4), dtype=np.uint8)
    flips = np.empty((count, k_steps), dtype=np.uint8)
    pmeta = np.empty((count, 2), dtype=np.float32)
    act_probs = np.empty((count, k_steps, 4), dtype=np.float32)
    quiet = np.empty((count, k_steps), dtype=np.uint8)
    for i in range(count):
        c, rp, st, ac, op, fl, pm, ap, qm = sample_coherent_episode(rng, k_steps=k_steps)
        codes[i] = c
        rphys[i] = rp
        states[i] = st
        acts[i] = ac
        opts[i] = op
        flips[i] = fl
        pmeta[i] = pm
        act_probs[i] = ap
        quiet[i] = qm
    return codes, rphys, states, acts, opts, flips, pmeta, act_probs, quiet


def generate_dataset(total: int, seed_start: int, workers: int = 8, k_steps: int = 16):
    """Generate `total` coherent `k_steps` episodes in parallel."""
    if workers <= 1 or total < 64:
        return list(_gen_worker((seed_start, total, k_steps)))
    chunk = (total + workers - 1) // workers
    tasks, rem = [], total
    for wi in range(workers):
        n = min(chunk, rem)
        if n <= 0:
            break
        tasks.append((seed_start + wi * 100_000, n, k_steps))
        rem -= n
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        parts = list(ex.map(_gen_worker, tasks))
    return [np.concatenate([p[k] for p in parts], axis=0) for k in range(len(parts[0]))]

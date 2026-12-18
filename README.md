# dragonfly-llm

Clean-slate three-component foundation for single-frame reactive agents: **a Transformer base that stays frozen during life**, plus **two lightweight residual matrices** for within-life adaptation.

No event-history slots, no external search tree, no world model, no auxiliary valence head, and no multi-step reasoning scaffolding.

## Architecture

![dragonfly-llm three-component architecture](assets/architecture.svg)

Every step is a single forward pass on the current frame `x_0 ∈ R^(T × d)` (optional continuous immediate feedback projected into `x_0`) and the current continuous internal physiological state `s ∈ R^(m_s)` (kept **out** of the token sequence):

1. **Frozen-at-life Transformer Base** (`dragonfly/model.py`):
   Llama-style decoder (RMSNorm, RoPE, GQA, SwiGLU, bidirectional attention), default 4 layers (`d_model = 384`, ~6.5M params), split at `split_layer = 1`.
2. **Self-Writing Concept Matrix `W_fast ∈ R^(d × k)`** (`dragonfly/core.py`, `W_0 = 0`, `k = 4` or `8`):
   - **Read** (uniform across all tokens, zero whitelist):
     `x <- x + (u @ W_t) @ V_concept`
   - **Write** (at `split_layer`, strictly **before** `M_phys`, zero position index):
     - `v = v_raw / sqrt(1 + ||v_raw||^2)` (dimension-invariant spherical bound, `||v|| < 1`)
     - `g_raw = sigmoid(gate_proj(RMSNorm(h_split)))` (no dead zone)
     - `g = g_raw / max(1, sum_j g_raw)` (`sum_j g_j <= 1` contractive)
     - `W_{t+1} = W_t + sum_j g_j * u_j (v_j - u_j^T W_t)^T`
3. **Continuous-State Residual Matrix `M_phys`** (`dragonfly/core.py`, at `split_layer`, strictly **after** `WriteHead`):
   - `c(s) = phi(s - s_0) ∈ R^M` (exact identity `c(s_0) == 0.0` at neutral reference `s_0`)
   - `h <- h + sum_m c_m(s) * ((h @ R_m) @ L_m^T)` (unconstrained low-rank channels, default `r = 8`)

## Core Invariants

1. **Base frozen during life**: all lifetime adaptation lives strictly in `W_fast` and `M_phys`.
2. **Bounded, contractive writes**: `||v|| < 1` and `sum_j g_j <= 1` prevent long-horizon drift and blow-up.
3. **Fact before drive**: `WriteHead` runs strictly before `M_phys`, keeping factual concept writes invariant to internal physiological state.
4. **Single-frame, state-isolated**: zero history slots; internal state `s` enters only through `M_phys`.

## Development Recipe Notes

- **Single-stage joint BPTT** (`K = 12` steps): train Base + `V_concept` + `WriteHead` + `M_phys` end-to-end on downstream action loss only (zero middle-layer `aux_head`, zero synthetic teacher-forcing injection).
- **Metabolic write cost** (`metabolic_write_weight`, training only): add `0.01 * mean(sum_j g_raw_j)` ramped linearly after step 500 to silence background-token write leakage without introducing a zero-gradient gate floor.
- **Optimizers** (`agent.make_optimizers()`): `Muon` (`dragonfly/muon.py`) on 2-D Transformer block matrices, `AdamW` on embeddings, norms, and matrix/write heads.
- **`k = 4` vs `k = 8`**: both run on the same code (`DragonflyConfig(concept_dim=...)`); `k = 4` halves temporary memory state, while `k = 8` offers higher capacity headroom for multi-attribute environments.

## Layout

```text
dragonfly/
  __init__.py   # public exports
  model.py      # minimal Llama-style Transformer backbone
  muon.py       # Muon optimizer for 2-D block matrices
  core.py       # DragonflyConfig, ConceptWriteHead, StateMatrix, DragonflyAgent
  env.py        # 2-frame transition encoding (T=166), Option-B score_view, map utils
  data.py       # coherent K=16 same-map developmental trajectory generator
  train.py      # single-stage joint BPTT trainer (Muon + AdamW + metabolic write cost)
  eval.py       # OOD 6-benchmark suite (F1, T1, T2, T3, T_cap, T_social) + write probe
scripts/
  export_onnx.py         # ONNX life step + JS embedding table for web/
  check_web_parity.py    # recompute a JS tank rollout in PyTorch
web/                     # Cyber Tank browser game (see above)
tests/
  test_core.py      # invariant, gradient, optimizer, and checkpoint tests
  test_pipeline.py  # encoding, generator, trainer, and eval pipeline tests
```

## Cyber Tank (browser idle game)

`web/` is a pixel-art idle game driven by the starter-v1 model running in the browser
(onnxruntime-web, WebGPU with WASM fallback). Rules live once, in JavaScript (`web/engine/`):

- **Sensor layer**: the tank is a logic grid; creatures of any size occupy a footprint and every
  footprint cell shows the same key in the fish's 9x9 view. Decor is never sensed, rocks and
  the glass read as `#`, and nothing moves more than one cell per tick, so each 2-frame
  transition stays physically coherent.
- **Innate vs learned**: pellets `*`, urchins `^` and the shark `P` use the fixed vocabulary;
  every other species is a fixed random novel vector the fish learns about during its life
  through `W_fast`. Look-alike species use vectors with cosine 0.5 to their base.
- **Object-only memory**: tokens present in every frame (BOS, SEP, feedback slot, last action,
  water, wall, self) receive small write leaks that accumulate over hundreds of steps and act as
  a global bias; directed probes (`web/tools/hunger.mjs`) showed fish ignoring all food behind
  them by age ~150. The game clears those rows of `W` after every step
  (`Brain.forgetStructure`), which removes the blind spot and roughly doubles food intake.
- **Lifespan**: training used 16-step lives and degradation still appears past ~2000 steps of
  carried memory (clearing `W` restores it, so the tank itself does not drift). Each fish lives
  1500 ticks and its successor starts with `W = 0`.
- **Idle wandering**: in an empty view the model always keeps its heading (the teacher's tie
  breaker); there the fish takes a random open side turn with probability 0.1.

```bash
uv run --group export python scripts/export_onnx.py   # writes web/model/ and checks ORT vs PyTorch
cd web && npm install && npm run vendor
node tools/parity.mjs /tmp/parity.json && (cd .. && uv run python scripts/check_web_parity.py /tmp/parity.json)
node tools/scenarios.mjs                               # 1x1 vs 3x2 predator behaviour
node tools/soak.mjs --tanks 16 --steps 4000 --wander 0.1 --forget_structure   # long-life soak test
node tools/hunger.mjs --forget_structure               # front/rear pellet probes over a life
python3 -m http.server -d . 8000                       # then open http://localhost:8000/
```

The Pages workflow (`.github/workflows/pages.yml`) vendors onnxruntime-web, downloads the model
files pinned in `web/pages-model.json` from GitHub Releases, checks their SHA-256 and deploys.

## Quick Start

```bash
uv run pytest

# Train starter-v1 (k=8, 2-frame transition window, coherent K=16 rollouts)
uv run python -m dragonfly.train \
  --concept_dim 8 --k_steps 16 --n_episodes 60000 --steps 8000 \
  --batch_size 32 --grad_accum 2 \
  --write_cost 0.02 --write_cost_delay 800 --write_cost_ramp 600 \
  --workers 12 --seed 0 --save ckpt/starter-v6-k8-s0.pt

# Evaluate on unseen OOD tokens (seeds 101, 102, 103)
uv run python -m dragonfly.eval --ckpt ckpt/starter-v6-k8-s0.pt --seed 101 --lives 64
```

```python
import torch
from dragonfly import DragonflyAgent, DragonflyConfig, metabolic_write_weight

cfg = DragonflyConfig(concept_dim=8, state_dim=1, fb_dim=2, action_dim=4)
agent = DragonflyAgent(cfg)
opt_muon, opt_adam = agent.make_optimizers()

B, T = 4, 32
x0 = torch.randn(B, T, cfg.d_model) * 0.02
state = torch.zeros(B, cfg.state_dim)
W = agent.init_W(B, device=x0.device)

logits, W_next, diag = agent.forward_embeds(x0, state, W, write=True, return_diag=True)
loss = logits.pow(2).mean() + metabolic_write_weight(step=1000) * diag["g_raw_sum"]
```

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
  npc/          # village NPCs on a frozen pretrained LM (see below; modules listed in npc/__init__.py)
scripts/
  export_onnx.py         # ONNX life step + JS embedding table for web/
  check_web_parity.py    # recompute a JS tank rollout in PyTorch
  npc_train.sh, npc_accept.sh, npc_table.py   # train a village NPC, run its acceptance tests, compare models
web/                     # Cyber Tank browser game (see above)
tests/
  test_core.py      # invariant, gradient, optimizer, and checkpoint tests
  test_pipeline.py  # encoding, generator, trainer, and eval pipeline tests
  test_npc.py       # village NPCs;  test_npc_math.py: the exact statements of docs/math-model.md
docs/
  math-model.md         # the theory of the village NPCs (in Chinese)
  math-model-checks.md  # its evidence: simulations, tests on the real models, results
```

## Cyber Tank (browser idle game)

`web/` is a pixel-art idle game driven by the starter-v1 model (checkpoint `starter-v10b-k8-s0`) running in the browser
(onnxruntime-web, WebGPU with WASM fallback). Rules live once, in JavaScript (`web/engine/`):

- **Sensor layer**: the tank is a logic grid; creatures of any size occupy a footprint and every
  footprint cell shows the same key in the fish's 9x9 view. Decor is never sensed, rocks and
  the glass read as `#`, and nothing moves more than one cell per tick, so each 2-frame
  transition stays physically coherent.
- **Innate vs learned**: pellets `*`, urchins `^` and the shark `P` use the fixed vocabulary;
  every other species is a fixed random novel vector the fish learns about during its life
  through `W_fast`. Look-alike species use vectors with cosine 0.5 to their base.
- **No behaviour patches**: since checkpoint v7 (64-step TBPTT, quiet-step write penalty, calibrated
  open-water turning) the game samples the model's action distribution as is (temperature 1) and
  keeps `W` untouched. Soak tests (16 tanks, 6000 steps) stay healthy, and directed probes
  (`web/tools/hunger.mjs`) still find food anywhere in view, front or rear, at age 3000.
- **Lifespan**: each fish lives 6000 ticks, the tested range, and its successor starts with `W = 0`.
- **Neutral lantern fish are solid**: bumping one gives nothing and the fish cannot pass. Since
  checkpoint v10b the fish learns from one bump to route around it; with v7 bumps grew with age
  (0.5 to 270 per 1k steps over 6000 steps), so lanterns used to swim off when touched.

```bash
uv run --group export python scripts/export_onnx.py   # writes web/model/ and checks ORT vs PyTorch
cd web && npm install && npm run vendor
node tools/parity.mjs /tmp/parity.json && (cd .. && uv run python scripts/check_web_parity.py /tmp/parity.json)
node tools/scenarios.mjs                               # 1x1 vs 3x2 predator behaviour
node tools/soak.mjs --tanks 16 --steps 6000 --window 1000   # long-life soak test
node tools/hunger.mjs [--solid_lantern]                # front/rear pellet and lantern probes over a life
python3 -m http.server -d . 8000                       # then open http://localhost:8000/
```

The Pages workflow (`.github/workflows/pages.yml`) vendors onnxruntime-web, downloads the model
files pinned in `web/pages-model.json` from GitHub Releases, checks their SHA-256 and deploys.

## Village NPCs on a pretrained LM (milestone 1)

`dragonfly/npc` puts the same idea on a frozen pretrained model (LFM3-1.7B-Base): a village NPC that remembers what people did to it, or what it heard and saw of them, and has drives (hunger, fatigue, fear). The game asks it to pick from options the game supplies. All NPCs share one base; each is only 256 KB of memory and three numbers, and 64 of them decide at once in about 30 ms on a 16 GB desktop GPU.

The trained heads of one seed (1.8 MB) are in the release [npc-m1](../../releases/tag/npc-m1); the base model downloads itself from Hugging Face on first use. The heads are under the LFM Open License v1.0 like the base, not under this repository's licence.

```python
from dragonfly.npc.runtime import NPCPool

pool = NPCPool.load("ckpt/npc-m1.pt")
pool.know(["Sam", "Otto Baker"])                                     # everybody who can be remembered, more at any time
pool.add("mira")
pool.observe({"mira": "Sam stole your purse at the market."})        # one sentence, any number of NPCs at once
pool.set_drives("mira", hunger=0.8)
pool.choose({"mira": ("Sam walks up to you. You", [" greet", " avoid", " flee"])})   # -> probabilities
pool.save("village-state.pt")
```

**How it works.** A sentence is either lived through or decided on.

- *Lived through:* the base reads it, and trained heads name the person it is about, the source (done to the NPC, heard, seen) and the kind of deed (kind, cheating, violent, or nothing). The memory then changes by a **fixed formula**: six numbers per person, where a new deed halves the old ones and hearsay never fades a deed (`store.py`).
- *Decided on:* every name reads its numbers back into the base's input, and a second matrix adds the drives. How to act on an impression is trained; with an empty memory and drives at rest, the output is bit-identical to the plain LM.

So the model learned to read what happened and to act on what it holds against someone. It did **not** learn how to remember or forgive: that rule is given. Letting it learn how long to remember is the first step beyond that (`train.py --update table`: with labels from two other rules, three seeds each came to go by them); [docs/math-model.md](docs/math-model.md) has the theory, [docs/math-model-checks.md](docs/math-model-checks.md) what it was checked against and what went wrong when we tried (both in Chinese).

Experiments beyond the release, all in section 6 of the checks: a big chat model's answers as labels instead of a rule; a write that looks at what the NPC already thinks of that person, so that betrayal can count for more; four concepts nobody defined, learned together from answers alone (being in someone's debt, a skill they have, a secret they passed on, harm they did by accident: 0.86–0.93 on held-out topics after sixteen more deeds of that person, the other decisions within half a point of what they were); and lines of its own that show what it thinks of someone (the right attitude in about half of them, a base without memory 0.16).

| Test (held-out names, deeds and wordings) | Right, three seeds |
|---|---|
| One deed, one or three people | 0.96–1.00 |
| Who did it: long and full names, a shared first name, "he", "the baker" | 0.95–1.00 |
| A deed worded in ways the training never used | 0.93–0.95 |
| Hearsay about one or three people | 0.93 |
| A deed seen done to someone else, told at length, in either word order | 0.86–0.93 |
| The same in the plainest words ("You see Sam punch Mara.") | 0.90–0.92 |
| Hurt you, then helped you once: still avoided | 0.97–1.00 |
| Helped or hurt you, then a rumour says the opposite: unmoved | 0.95–0.96 |
| Small talk about a stranger leaves them a stranger | 0.95–0.96 |
| A village of 100 over 4,000 steps: people it knows | 0.95–0.98 |
| The same village: strangers | 0.98–1.00 |

The stance also carries over to options it never saw in training: asked to lend a horse, an NPC agrees with probability 0.87–0.93 for someone who helped it and 0.05–0.11 for someone who hurt it. For cheats it is weaker and differs from seed to seed (0.33–0.66).

**Limits.** Characters have to be listed by name (`know`); whoever is not on the list is not remembered. Without any list every word gets a random code, which blurs in big villages and takes two people with the same surname for one another. Only three kinds of deed are remembered. Options must be single tokens. Free speech (`say`) is experimental and untrained. The training sentences and most test sentences were written and labelled by one chat model, so both lean towards what that model finds clear.

**Train and test.** One run takes about 20 minutes and 6 GB of GPU memory; the training sentences are generated once by a local chat server (see the script).

```bash
uv sync --group llm
scripts/npc_train.sh 1            # -> ckpt/npc-m1-s1.pt
scripts/npc_accept.sh m1-s1       # every check above, about 7 minutes
python3 scripts/npc_table.py m1-s1
```

**The village.** Twelve villagers in the browser; the model runs behind the page and remembers and decides for them.

```bash
uv run --group llm python -m dragonfly.npc.serve --ckpt ckpt/npc-m1.pt        # then open http://localhost:8010/village/
node web/village/tools/soak.mjs --url http://localhost:8010/api --seeds 1     # 160 days without the page
node web/village/tools/record.mjs --url http://localhost:8010/api             # a recording the page plays without a model
```

Walking, the daily round, hunger and who feels like doing what are ordinary game rules. What somebody makes of what they lived through, heard or saw, whether they greet, avoid or run, buy or rent a bed is the model's; the page marks which is which. A table shows what everybody makes of everybody, and which sentences it came from. You can step in: help, cheat or hit someone, ask a favour, spread a rumour, wipe a memory or swap two people's. Without a backend the page plays the recording if there is one, and otherwise a stand-in that follows the rule.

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

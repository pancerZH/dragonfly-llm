#!/bin/bash
# npc_train.sh SEED [NAME]: the milestone 1 NPC model from scratch, in two stages. Writes ckpt/npc-NAME.pt.
#   1. a small cast, plainly told deeds: the write gate, the read and the drives find each other (~30 min);
#   2. everything the village has: long lives, people who change, many deeds in many wordings, hearsay, witnessed
#      deeds, and every way of naming who did it (~2.5 h). Started from scratch, stage 2 does not learn.
# Times are for one RTX card with 16 GB (it needs ~15 GB). The data comes from a local chat server, once:
#   python -m dragonfly.npc.bank --make data/npc/bank.json
#   python -m dragonfly.npc.paraphrase --bank data/npc/bank.json --split train --n 3500 --make data/npc/reworded-bank-train.json
set -e
SEED=$1; NAME=${2:-m1-s$1}
mkdir -p ckpt runs/npc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T="uv run --group llm python -m dragonfly.npc.train --model LiquidAI/LFM3-1.7B-Base --split_layer 10 --concept_dim 8
   --state_channels 4 --min_cast 1 --drive_dropout 0.2 --lm_kl 0.3 --lm_kl_ref memory --seed $SEED --label_rule 0.5,2,0.5
   --key_code --write_blind --gate_rank 64 --erase_gate 8 --value_pool --route 0.3"
$T --lr 1e-3 --steps 3000 --write_cost_delay 1500 --write_cost_ramp 300 --lm_kl_delay 1500 \
   --save ckpt/npc-$NAME-stage1.pt > runs/npc/$NAME-stage1.log 2>&1
python3 - runs/npc/$NAME-stage1.log <<'EOF'
import json, sys
ce = [json.loads(l)["ce"] for l in open(sys.argv[1], errors="ignore") if l.startswith('{"it"')][-10:]
if sum(ce) / len(ce) > 0.25:
    sys.exit(f"stage 1 did not learn: cross-entropy {sum(ce) / len(ce):.2f} over the last steps (expected under 0.1)")
EOF
$T --lr 7e-4 --steps 8000 --write_cost_delay 0 --write_cost_ramp 1 --init ckpt/npc-$NAME-stage1.pt \
   --batch_size 14 --long_rows 7 --turns 0.3 --ref_forms 0.3,0.3,0.15,0.15,0.15 \
   --bank data/npc/bank.json,0.25,0.2 --reworded data/npc/reworded-bank-train.json,0.5 \
   --save ckpt/npc-$NAME.pt > runs/npc/$NAME.log 2>&1

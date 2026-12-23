#!/bin/bash
# npc_update.sh NAME SEED RULE UPDATE...: npc_train.sh's recipe with other labels and another memory update (~16 min).
# RULE: train.py --label_rule. UPDATE: train.py's options for how memory changes, e.g.
#   npc_update.sh keep8-g-s1 1 0.8,2,0.5 --update table --copies 2 --concept_dim 14     (learned)
#   npc_update.sh keep8-f5-s1 1 0.8,2,0.5 --keep 0.5                                    (the formula)
set -e
NAME=$1; SEED=$2; RULE=$3; shift 3
mkdir -p ckpt runs/npc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run --group llm python -m dragonfly.npc.train --seed $SEED --bank data/npc/bank.json,0.25,0.2 \
   --reworded data/npc/reworded-bank-train.json,0.5 --label_rule $RULE "$@" \
   --save ckpt/npc-$NAME.pt > runs/npc/$NAME.log 2>&1

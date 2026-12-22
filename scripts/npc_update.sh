#!/bin/bash
# npc_update.sh NAME SEED RULE UPDATE [KEEP]: npc_train.sh's recipe with other labels and another memory update (~16 min).
# RULE: train.py --label_rule. UPDATE: "table" (learned, from KEEP 0.5) or "fixed" (the formula with KEEP).
#   npc_update.sh keep8-t-s1 1 0.8,2,0.5 table          npc_update.sh keep8-f5-s1 1 0.8,2,0.5 fixed 0.5
set -e
mkdir -p ckpt runs/npc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run --group llm python -m dragonfly.npc.train --seed $2 --bank data/npc/bank.json,0.25,0.2 \
   --reworded data/npc/reworded-bank-train.json,0.5 --label_rule $3 --update $4 --keep ${5:-0.5} \
   --save ckpt/npc-$1.pt > runs/npc/$1.log 2>&1

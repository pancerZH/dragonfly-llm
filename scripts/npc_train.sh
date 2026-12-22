#!/bin/bash
# npc_train.sh SEED [NAME]: the milestone 1 NPC model from scratch, about 20 minutes. Writes ckpt/npc-NAME.pt.
# What a sentence changes in memory is a fixed formula (dragonfly/npc/store.py). Trained are: reading a sentence (whose
# name, what source, what kind of deed), acting on an impression, and the drives. The recipe is train.py's defaults.
# Needs about 6 GB of GPU memory. The data comes from a local chat server, once:
#   python -m dragonfly.npc.bank --make data/npc/bank.json
#   python -m dragonfly.npc.paraphrase --bank data/npc/bank.json --split train --n 3500 --make data/npc/reworded-bank-train.json
set -e
SEED=$1; NAME=${2:-m1-s$1}
mkdir -p ckpt runs/npc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run --group llm python -m dragonfly.npc.train --seed $SEED --bank data/npc/bank.json,0.25,0.2 \
   --reworded data/npc/reworded-bank-train.json,0.5 --save ckpt/npc-$NAME.pt > runs/npc/$NAME.log 2>&1

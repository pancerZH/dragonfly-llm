#!/bin/bash
# npc_train.sh SEED [NAME]: the milestone 1 NPC model from scratch, about an hour. Writes ckpt/npc-NAME.pt.
# What a sentence changes in memory is a fixed formula (dragonfly/npc/store.py). Trained are: reading a sentence (whose
# name, what source, what kind of deed), acting on an impression, and the drives.
# Needs one card with 16 GB (it uses ~14 GB). The data comes from a local chat server, once:
#   python -m dragonfly.npc.bank --make data/npc/bank.json
#   python -m dragonfly.npc.paraphrase --bank data/npc/bank.json --split train --n 3500 --make data/npc/reworded-bank-train.json
set -e
SEED=$1; NAME=${2:-m1-s$1}
mkdir -p ckpt runs/npc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run --group llm python -m dragonfly.npc.train --model LiquidAI/LFM3-1.7B-Base --seed $SEED \
   --split_layer 10 --concept_dim 8 --state_channels 4 --bos --key_code --code_dim 8192 --write_blind --exact_store \
   --gate_rank 64 --read_hidden 64 \
   --lr 1e-3 --gate_lr_mult 0.3 --steps 4000 --batch_size 14 --route 1 --write_cost 0 --quiet_dw_cost 0 \
   --lm_kl 0.3 --lm_kl_ref memory --lm_kl_delay 800 --drive_dropout 0.2 \
   --min_cast 1 --long_rows 7 --turns 0.3 --label_rule 0.5,2,0.5 --ref_forms 0.3,0.3,0.15,0.15,0.15 \
   --bank data/npc/bank.json,0.25,0.2 --reworded data/npc/reworded-bank-train.json,0.5 \
   --save ckpt/npc-$NAME.pt > runs/npc/$NAME.log 2>&1

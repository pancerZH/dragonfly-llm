#!/bin/bash
# npc_stress.sh NAME [RULE] [OPTIONS]: the quick tests of the memory alone (stress.py, ~1 min); results in runs/npc/accept-NAME/.
set -e
NAME=$1; RULE=${2:-0.5,2,0.5}; shift $(($# < 2 ? $# : 2)); O=runs/npc/accept-$NAME; mkdir -p $O
uv run --group llm python -m dragonfly.npc.stress --ckpt ckpt/npc-$NAME.pt --bank data/npc/bank.json --label_rule $RULE \
   --out $O/stress.json "$@" 2>&1 | grep -v "Loading weights" | tee $O/stress.log

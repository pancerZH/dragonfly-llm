#!/bin/bash
# npc_accept.sh NAME [RULE]: every milestone 1 check for ckpt/npc-NAME.pt (~7 min); results in runs/npc/accept-NAME/.
# RULE: the --label_rule it was trained on, if not milestone 1's.
# The reworded test sentences come from the local chat server, once:
#   python -m dragonfly.npc.paraphrase --make runs/npc/paraphrase-events-clean.json --split test --n 600
#   python -m dragonfly.npc.paraphrase --make runs/npc/paraphrase-bank.json --split bank --bank data/npc/bank.json --n 900
set -e
RULE=${2:-0.5,2,0.5}; C=ckpt/npc-$1.pt; O=runs/npc/accept-$1; P="uv run --group llm python -m dragonfly.npc"; mkdir -p $O
run() { local out=$1; shift; "$@" --ckpt $C --out $O/$out.json > $O/$out.log 2>&1; }
run village   $P.eval_village --seed 102                                                  # one-shot memory, drives, identity
run people    $P.people --bank data/npc/bank.json --label_rule $RULE                  # who did it, hearsay, witnessed deeds
run kept      $P.kept --bank data/npc/bank.json --label_rule $RULE                    # how long it remembers, told from decisions
run stress    $P.stress --bank data/npc/bank.json --label_rule $RULE                  # small talk, and an old village
run reworded  $P.paraphrase --events runs/npc/paraphrase-events-clean.json                # hand-written deeds, reworded
run reworded2 $P.paraphrase --events runs/npc/paraphrase-bank.json                        # 597 unseen deeds, reworded
W="--memory_only --label_rule $RULE"
run crowd     $P.crowd $W                                                                 # 48 NPCs, 20 people each, 400 steps
for n in 20 50 100; do                                                                    # 4000 steps
  run long$n  $P.crowd $W --agents 8 --T 4000 --every 500 --k_known 8 --all_names --P $n
done
run drift     $P.trajectory

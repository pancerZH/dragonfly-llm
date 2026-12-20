"""Dragonfly lifetime matrices on a frozen pretrained causal LM (village-NPC experiment).

    model        NPCAgent: frozen base + W_fast memory (read at the input embeddings) + M_phys drives
    village      the v1 world (people, events, meetings, trades, drives); data is the v0 world and the name lists
    train        training (python -m dragonfly.npc.train --world village ...)
    eval_village pre-registered village suite V1-V9;  eval: the v0 suite
    static_key   what a memory keyed by the name's input embeddings misses (pronouns, full names, ...)
    crowd        many agents over a long life against ICL / summary baselines;  icl_prompt: the trained-prompt baseline
    base_check   wiring and cost checks for a new base;  base_probe: linear probe of person type by depth
    report       one summary per run from the result files in runs/npc
    demo         free-text continuation from a trained NPC
"""

"""Dragonfly lifetime matrices on a frozen pretrained causal LM (village-NPC experiment).

    model        NPCAgent: frozen base + W_fast memory (read at the input embeddings) + M_phys drives
    village      the world: names, events, meetings, trades, drives (held-out splits for every part)
    train        training (python -m dragonfly.npc.train --model ... --save ...)
    distill      open-text distillation from a summary-reading teacher (train --distill)
    eval_village pre-registered village suite V1-V9
    static_key   what a memory keyed by the name's input embeddings misses (pronouns, full names, ...)
    crowd        many agents over a long life against ICL / summary baselines;  icl_prompt: the trained-prompt baseline
    base_check   wiring and cost checks for a new base;  base_probe: linear probe of person type by depth
    open_gen     zero-shot open generation, judged against no-memory / in-context / summary baselines
    runtime      game-facing pool of NPCs (observe, choose, say);  stance: what an NPC makes of someone, from its memory
    village_check  step 0 of the village demo: people acting on each other, headless
    report       one summary per run from the result files in runs/npc
    demo         free-text continuation from a trained NPC
"""

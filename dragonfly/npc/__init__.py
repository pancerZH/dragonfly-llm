"""Village NPCs on a frozen pretrained causal LM: a memory of people and drives, read out in what the LM decides.

    runtime      NPCPool, the interface for a game: observe, set_drives, choose, save / restore; say (experimental)
    model        NPCAgent: the frozen base, the read of the memory W, the drives M_phys
    chat         decisions asked in the base's chat format, for the models that are (Qwen3.5-2B)
    store        what is kept about a person and the formula by which a sentence changes it
    train        training (scripts/npc_train.sh)

    village      the training world: names, deeds, hearsay, meetings, trades, drives, the stance rule
    bank         more deeds, hearsay, witnessed deeds and small talk, written and checked by a chat server
    paraphrase   deeds in other writers' words, for training and as a test

    Tests, all run by scripts/npc_accept.sh:
    eval_village one-shot memory, capacity, drives against memory, the untouched base
    people       who did what, reputations, people who turn
    crowd        many NPCs over long lives in big villages, against in-context baselines (crowd_llm: a big chat model)
    trajectory   how attitudes move, and drift when nothing happens

    base_check   wiring and cost of a new base;  base_probe: how well a base reads a deed, by layer
    The village demo (web/village): serve, the page's backend; stance, what an NPC makes of someone, from its memory;
    village_check, can the model carry a village whose people act on each other
    Speech (experimental): open_gen, judge_llm, teacher_llm, distill;  llm_api: the local chat server
"""

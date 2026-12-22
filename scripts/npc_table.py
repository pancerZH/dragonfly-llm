"""npc_table.py NAME...: the milestone 1 checks of npc_accept.sh side by side, one column per model."""
import json
import sys

names = sys.argv[1:]


def load(name, part):
    try:
        return json.load(open(f"runs/npc/accept-{name}/{part}.json"))
    except FileNotFoundError:
        return None


def row(label, values, goal=""):
    print(f"{label:34s}" + "".join(f"{v:>16s}" for v in values) + f"   {goal}")


def cell(name, part, get):
    d = load(name, part)
    try:
        return "-" if d is None else get(d)
    except (KeyError, TypeError):
        return "-"


if __name__ == "__main__":
    row("", names, "goal")
    people = next(d for d in (load(n, "people") for n in names) if d)
    for k in people:
        if not k.startswith("relation"):
            row(k, [cell(n, "people", lambda d: f"{d[k]['all']:.3f}") for n in names],
                "" if k.endswith(("(edge)", "(open)")) else ">= 0.85")
    rel = next(k for k in people if k.startswith("relation"))
    row("relative's deed: greet n", [cell(n, "people", lambda d: "/".join(f"{v['greet']:.2f}" for v in d[rel].values())) for n in names])
    for part, label in (("reworded", "hand-written deeds"), ("reworded2", "unseen deeds")):
        row(f"{label}, template/reworded", [cell(n, part, lambda d: f"{d['template']['all']:.3f}/{d['reworded']['all']:.3f}") for n in names],
            "gap <= 0.05")
    for part in ("crowd", "long20", "long50", "long100"):
        row(f"{part}, known/stranger", [cell(n, part, lambda d: f"{d['memory']['known']['acc']:.3f}/{d['memory']['stranger']['acc']:.3f}")
                                        for n in names], ">= 0.90")

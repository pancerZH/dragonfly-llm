"""One line per run from the result files it left in runs/npc: village eval (test / test2), static key, crowd.

    uv run python -m dragonfly.npc.report v1p-L10-lfm3-17b-s1 v1p-acc2-L12-g4e2b-s0
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def village(d):
    cheat = d["V6_trade_p_buy:cheat"]
    fear = d["V6_known_meet_by_fear"]
    return (f"V1 {d['V1_one_shot']['all']:.3f} V4 {d['V4_long200']['all']:.3f} "
            f"V9 {d['V9_name_read']['m=1']['name_only']:.3f} "
            f"hungry-cheat {cheat['H=+1']:.3f} (recognized {cheat['H=+1|recognized']:.3f}) "
            f"fear {abs(fear['A=-1'] - fear['A=+1']):.3f} "
            f"KL W {d['V8_lm_kl']['W_only']:.2f} drives<={max(v for k, v in d['V8_lm_kl'].items() if k != 'W_only'):.2f}")


def report(run, d="runs/npc"):
    print(f"== {run}")
    evals = sorted(glob.glob(f"{d}/{run}-eval1*[0-9].json"))
    for p in evals[-1:]:
        for suffix, label in (("", "test "), ("-test2", "test2")):
            e = load(p.replace(".json", f"{suffix}.json"))
            if e:
                print(f"  {label}  {village(e)}")
    sk = load(f"{d}/statickey-{run}.json")
    if sk:
        keys = ["control 3 names", "multi-token 3 names", "full name 1 person", "same first name, meet 1st", "pronoun 1 person"]
        print("  static " + "  ".join(f"{k.split(',')[0]} {sk[k]['all']:.2f}" for k in keys if k in sk))
    c = load(f"{d}/crowd-{run}.json")
    if c:
        m = c["memory"]
        print(f"  crowd  known {m['known']['acc']:.3f}  stranger {m['stranger']['acc']:.3f}  "
              f"changed {m['known_changed']['acc']:.3f}  age150+ {m['known_age[150,inf)']['acc']:.3f}  "
              f"by t {' '.join(f'{v:.2f}' for v in m['known_by_t'].values())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--dir", default="runs/npc")
    args = ap.parse_args()
    for r in args.runs:
        report(r, args.dir)


if __name__ == "__main__":
    main()

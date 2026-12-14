#!/usr/bin/env python3
"""Pivot item builder. Reuses the frozen ladder builders (ladder/build_ladder.py) with the NEW seeds from pivot_seeds.json.
Strata (single-step ladder prompts, identical in format to the ladder cells whose accuracy was measured):
  L3-full, L3-mid, L3-mini (CLAIM, real scorer), L1-full (gate), L2-full / L2-mid (causal/distractors; capped at 60 accepted)
plus FULL = the multi-turn full task (interp make_target(seed) + loop.run protocol).
SCHEDULE (period 40): item i of a pool gets SCHEDULE[i % 40]."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ST, "interp"), os.path.join(ST, "ladder")]
import build_ladder as bl

SCHEDULE = (["L3-full"] * 13 + ["L3-mid"] * 7 + ["L3-mini"] * 7 + ["L1-full"] * 9 + ["L2-full"] * 2 + ["L2-mid"] * 2)
assert len(SCHEDULE) == 40
# interleave deterministically so any prefix has a balanced mix
_order = sorted(range(40), key=lambda i: ((i * 7919) % 40, i))
SCHEDULE = [SCHEDULE[i] for i in _order]
STRATA = ["L3-full", "L3-mid", "L3-mini", "L1-full", "L2-full", "L2-mid"]
INFORMATIVE = ["L3-full", "L3-mid", "L3-mini", "L1-full"]
L2 = ["L2-full", "L2-mid"]


def seeds(pool):
    return json.load(open(os.path.join(HERE, "pivot_seeds.json")))["pools"][pool]


def build_item(seed, stratum):
    rung, tier = stratum.split("-")
    it = {"L1": lambda: bl.l1_item(seed), "L2": lambda: bl.l2_item(seed, tier), "L3": lambda: bl.l3_item(seed, tier)}[rung]()
    it["id"] = f"pv-{stratum}-{seed}"; it["stratum"] = stratum
    return it


def build_pool(pool, n=None, schedule=SCHEDULE):
    ss = seeds(pool); ss = ss if n is None else ss[:n]
    return [build_item(s, schedule[i % len(schedule)]) for i, s in enumerate(ss)]


def full_targets(pool, n=None):
    from toy import make_target
    ss = seeds(pool); ss = ss if n is None else ss[:n]
    return [make_target(s) for s in ss]   # (target, gt)


if __name__ == "__main__":
    from collections import Counter
    for pool, n in (("probe", None), ("main", 400)):
        its = build_pool(pool, n)
        print(pool, len(its), dict(Counter(i["stratum"] for i in its)))

#!/usr/bin/env python3
"""Arm C, Part 1: curriculum seeds and levels (CPU, numpy only). Prereg: PREREG_ARM_C_CURRICULUM_20261208T1715Z.md sections 1-2.

  levels   stage 1 = C1 {OR}, stage 2 = C2 {OR, AND}, stage 3 = C3 {AND, OR, AND_NOT}; gate = toy.GATES[seed % 3].
  pools    train 620000-620599, level-dev 630000-630299, each minus the targets colliding (interp_splits exact_h / struct_h) with
           build_sft_data's RESERVED ranges plus arm a/b's train seeds 600000-600242 and 610013-610072. The recomputed collision lists
           must equal the prereg's (asserted on first use).
  picks    stage_seeds(stage, used): the first 60 unused train seeds of the level; levdev_seeds(stage, used): the first 30 unused level-dev seeds.
  ledger   armc/out/seeds_used.json {"train": {stage: [...]}, "levdev": {stage: [...]}}; a stage's seeds are written once (re-recording the
           same list is a no-op, a different list raises), and no seed is used by two stages.
Usage: python round2/fullswing/armc/seeds.py --stage 1 [--record] [--ledger PATH]"""
from __future__ import annotations

import argparse
import json
import sys
from functools import cache, lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULLSWING = HERE.parent
REPO = FULLSWING.parents[1]
for _p in (str(REPO / "competition" / "interp_env"), str(FULLSWING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_sft_data as BSD  # noqa: E402
from interp_splits import exact_h, struct_h  # noqa: E402
from toy import GATES, make_target  # noqa: E402

LEVELS = {1: ("OR",), 2: ("OR", "AND"), 3: ("AND", "OR", "AND_NOT")}
TRAIN_POOL = (620000, 620600)                    # half-open [lo, hi)
LEVDEV_POOL = (630000, 630300)
EXTRA_FROZEN = ((600000, 600243), (610013, 610073))   # arm a SFT seeds, arm b DAgger seeds (half-open)
PREREG_TRAIN_COLLISIONS = (620067, 620132, 620236, 620286, 620435, 620582)
PREREG_LEVDEV_COLLISIONS = (630010, 630100, 630103, 630117, 630122, 630196, 630203, 630267)
N_TRAIN, N_LEVDEV = 60, 30
LEDGER = HERE / "out" / "seeds_used.json"
KINDS = ("train", "levdev")


def gate_of(seed):
    return GATES[int(seed) % 3]


@lru_cache(maxsize=1)
def frozen_hashes():
    ex, st = (set(x) for x in BSD.reserved_hashes())
    for lo, hi in EXTRA_FROZEN:
        for s in range(lo, hi):
            t, g = make_target(s)
            ex.add(exact_h(t)); st.add(struct_h(g))
    return frozenset(ex), frozenset(st)


def collides(seed):
    ex, st = frozen_hashes()
    t, g = make_target(seed)
    return exact_h(t) in ex or struct_h(g) in st


def in_frozen_range(seed):
    return BSD.in_reserved(seed) or any(lo <= seed < hi for lo, hi in EXTRA_FROZEN)


@cache
def collisions(pool):
    return tuple(s for s in range(*pool) if collides(s))


@lru_cache(maxsize=1)
def verified_pools():
    """-> {"train": [...], "levdev": [...]} clean seeds in order. Raises when a recomputed collision list differs from the prereg's."""
    got = {"train": collisions(TRAIN_POOL), "levdev": collisions(LEVDEV_POOL)}
    want = {"train": PREREG_TRAIN_COLLISIONS, "levdev": PREREG_LEVDEV_COLLISIONS}
    for k in KINDS:
        if got[k] != want[k]:
            raise AssertionError(f"{k} pool collisions {list(got[k])} differ from the prereg's {list(want[k])}: the frozen sets changed")
    out = {}
    for k, pool in (("train", TRAIN_POOL), ("levdev", LEVDEV_POOL)):
        bad = set(got[k])
        out[k] = tuple(s for s in range(*pool) if s not in bad)
        assert not any(in_frozen_range(s) for s in out[k]), f"{k} pool overlaps a frozen seed range"
    return out


def _level(stage):
    if stage not in LEVELS:
        raise ValueError(f"stage must be one of {sorted(LEVELS)}, got {stage!r}")
    return LEVELS[stage]


def _pick(kind, stage, used, n):
    gates, used = _level(stage), {int(s) for s in used}
    out = [s for s in verified_pools()[kind] if gate_of(s) in gates and s not in used][:n]
    if len(out) < n:
        raise ValueError(f"only {len(out)} unused {kind} seeds left for stage {stage} (need {n})")
    return out


def stage_seeds(stage, used=()):
    """The first 60 unused clean train-pool seeds whose gate is in the stage's level, in seed order."""
    return _pick("train", stage, used, N_TRAIN)


def levdev_seeds(stage, used=()):
    """The first 30 unused clean level-dev seeds whose gate is in the stage's level, in seed order."""
    return _pick("levdev", stage, used, N_LEVDEV)


def is_train_seed(stage, seed):
    """True iff `seed` is a clean train-pool seed of the stage's level (the leak check build_groups applies to every group)."""
    return int(seed) in verified_pools()["train"] and gate_of(seed) in _level(stage)


# ---------------------------------------------------------------- ledger
def load_ledger(path=LEDGER):
    p = Path(path)
    led = json.loads(p.read_text()) if p.is_file() else {}
    return {k: {str(s): [int(x) for x in v] for s, v in led.get(k, {}).items()} for k in KINDS}


def used_seeds(ledger):
    return {s for k in KINDS for v in ledger[k].values() for s in v}


def record(kind, stage, seeds, path=LEDGER):
    """Write `seeds` as the stage's `kind` seeds. Idempotent for the same list; raises on a different list or on a seed another stage used."""
    assert kind in KINDS, kind
    led = load_ledger(path); key = str(int(stage)); seeds = [int(s) for s in seeds]
    if key in led[kind]:
        if led[kind][key] != seeds:
            raise ValueError(f"stage {stage} {kind} seeds already recorded as a different list")
        return led
    clash = set(seeds) & used_seeds(led)
    if clash:
        raise ValueError(f"seeds already used by another stage: {sorted(clash)[:10]}")
    led[kind][key] = seeds
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(led, indent=1, sort_keys=True))
    return led


def require_recorded(kind, stage, path=LEDGER):
    """-> the stage's recorded `kind` seeds from the ledger; raises when `seeds.py --stage <stage> --record` has not run."""
    assert kind in KINDS, kind
    got = load_ledger(path)[kind].get(str(int(stage)))
    if not got:
        raise ValueError(f"no {kind} seeds recorded for stage {stage} in {path}: run seeds.py --stage {stage} --record and commit the ledger")
    return got


def stage_plan(stage, path=LEDGER, write=False):
    """-> {"train": [...], "levdev": [...]}: the stage's recorded seeds, else the next unused ones (recorded when write=True)."""
    led = load_ledger(path); key = str(int(stage))
    others = {s for k in KINDS for st, v in led[k].items() if st != key for s in v}
    plan = {"train": led["train"].get(key) or stage_seeds(stage, others), "levdev": led["levdev"].get(key) or levdev_seeds(stage, others)}
    if write:
        for k in KINDS:
            record(k, stage, plan[k], path)
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=sorted(LEVELS))
    ap.add_argument("--record", action="store_true", help="write the picks to the ledger")
    ap.add_argument("--ledger", default=str(LEDGER))
    a = ap.parse_args(argv)
    plan = stage_plan(a.stage, a.ledger, write=a.record)
    print(json.dumps({"stage": a.stage, "level": LEVELS[a.stage], **plan}))


if __name__ == "__main__":
    main()

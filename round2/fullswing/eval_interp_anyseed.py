#!/usr/bin/env python3
"""Seed-range launcher for the FULL screen (prereg Amendment 1) and the arm (b) DAgger sample (dagger prereg amendment 1): imports the
UNMODIFIED competition/interp_env/eval_interp.py, replaces only its held-out seed-range check so a target range inside 500000-510099 or
610013-610072 is accepted, and calls eval_interp.main(argv). Every other check of
normalise() runs unchanged (arms, adapter, repeats/n_targets/rounds/limit >= 1, --out outside the repo, SEED/REPEATS env), and so do the
protocol, the scorer and the outputs. Usage: same flags as eval_interp.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREEN_RANGE = (500000, 510100)          # half-open: seeds 500000..510099 (prereg: reserved FULL screen and spare)
DAGSAMPLE_RANGE = (610013, 610073)       # half-open: seeds 610013..610072 (dagger prereg amendment 1: first contiguous collision-free 60)
LIFTED_RANGES = (SCREEN_RANGE, DAGSAMPLE_RANGE)
STAND_IN_START = 20000                   # a start the stock check accepts; the real start is restored before anything else reads it


def find_eval_script():
    roots = [HERE] + list(HERE.parents[1:2])     # in the container HERE == /code has no parents[1]: never index it eagerly
    for p in (r / "competition" / "interp_env" / "eval_interp.py" for r in roots):
        if p.is_file():
            return p
    raise FileNotFoundError("competition/interp_env/eval_interp.py not found next to the launcher or in the repository checkout")


def in_screen_range(start, n):
    return any(n >= 1 and lo <= start and start + n <= hi for lo, hi in LIFTED_RANGES)


def load_eval_interp():
    spec = importlib.util.spec_from_file_location("eval_interp", find_eval_script())
    ev = importlib.util.module_from_spec(spec)
    sys.modules["eval_interp"] = ev
    spec.loader.exec_module(ev)
    stock = ev.normalise

    def normalise(a):
        start, n = a.target_seed_start, a.n_targets
        lifted = in_screen_range(start, n)
        if lifted:
            a.target_seed_start, a.n_targets = STAND_IN_START, 1
        try:
            return stock(a)
        finally:
            if lifted:
                a.target_seed_start, a.n_targets = start, n

    ev.normalise = normalise
    ev._stock_normalise = stock
    return ev


def parse(argv, ev=None):
    """The normalised namespace eval_interp.main would run with (no model, nothing written)."""
    ev = ev or load_eval_interp()
    return ev.normalise(ev.build_parser().parse_args(argv))


def main(argv=None):
    return load_eval_interp().main(argv)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Prints, for the three c40 presets, the argv, timeout, cap and the guard's verdict (balance read-only, open caps, floor check). Imports the launcher's own functions;
it never calls launch() and never submits anything.   launcher_dryrun.py CODE_SHA"""
import shlex, sys
from pathlib import Path

EFF = Path(__file__).resolve().parents[1] / "eff"; sys.path[:0] = [str(EFF), str(EFF.parent)]
import eff_launch as L, guard  # noqa: E402

st = L.load_state(); print(f"guard state: {len(guard.open_jobs(st))} open jobs, committed caps ${sum(j.get('cap_usd') or 0 for j in guard.open_jobs(st)):.4f}")
tot = 0.0
for p in ("c40-target", "c40-general-a", "c40-general-b"):
    tag, fl, to, argv = L.build_argv(p, sys.argv[1]); cap = guard.job_cap_usd(fl, to); tot += cap
    print(f"\n--- {p} ---\nargv: {shlex.join(argv)}\npreset {p}: tag {tag}, flavor {fl}, timeout {to}s, cap ${cap:.4f}")
    v = L.evaluate(tag, fl, to, st, guard.read_balance, None)
    for l in v.lines: print("  " + l)
    print("  verdict:", "PASS" if v.ok else "REFUSED", v.reasons)
print(f"\nsum of the three caps: ${tot:.4f}")

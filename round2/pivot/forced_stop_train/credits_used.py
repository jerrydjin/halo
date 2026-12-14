#!/usr/bin/env python3
"""Workspace-wide Modal credits used (Jerry 8 Dec 16:27 UK rule): |credits| of `modal billing summary` this month + last month.
Baseline 16:28 UK: $141.76 (= 32.75 Nov + 109.01 Dec). Prints the USD number; exits 2 if billing cannot be read."""
import json, subprocess, sys
M = "/workspace/modal-venv/bin/modal"
try:
    tot = sum(abs(float(json.loads(subprocess.check_output([M, "billing", "summary", "--for", f, "--json"], text=True, timeout=60))["adjustments"]["credits"]))
              for f in ("this month", "last month"))
except Exception as e:  # noqa: BLE001
    print(f"ERROR {e!r}"[:200], file=sys.stderr); sys.exit(2)
print(f"{tot:.2f}")

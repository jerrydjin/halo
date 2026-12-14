"""Validates the DAgger leak report that build_dagger_data.py writes (schema: n, seeds, ..., violations, pass)."""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED_KEYS = ("n", "pass", "violations")


def dagger_leak_report_ok(path):
    """Returns {ok, n, violations}; ok is True only for pass is True, violations == {} and n > 0. Never raises."""
    try:
        rep = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return {"ok": False, "error": repr(e)[:200]}
    if not isinstance(rep, dict):
        return {"ok": False, "error": f"leak report is a {type(rep).__name__}, not an object"}
    missing = [k for k in REQUIRED_KEYS if k not in rep]
    if missing:
        return {"ok": False, "error": f"leak report lacks keys {missing}", "n": rep.get("n"), "violations": rep.get("violations")}
    n, violations = rep["n"], rep["violations"]
    ok = rep["pass"] is True and violations == {} and isinstance(n, int) and not isinstance(n, bool) and n > 0
    return {"ok": ok, "n": n, "violations": violations}

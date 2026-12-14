#!/usr/bin/env python3
"""FULL dev60 verdict for arm C, curriculum GRPO from ckpt-50 (PREREG_ARM_C_CURRICULUM_20261208T1715Z.md section 4; CPU, $0).
The rule, baselines, loading and per-arm stats are summarize_dagger_dev60's, run with the trained arm named "curric" and read from the
cdev60 run (a seed without a record counts as a failure); this adds success by gate type (toy's planted gate). Writes
ARMC_DEV60_VERDICT.json and ARMC_DEV60_VERDICT.md. Usage: python3 round2/fullswing/armc/summarize_armc_dev60.py --cdev60 DIR [--out-dir DIR]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FSW = HERE.parent
REPO = FSW.parents[1]
for _p in (REPO / "competition" / "interp_env", REPO / "round2" / "fullcap", FSW):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import summarize_dagger_dev60 as DG   # noqa: E402
from toy import GATES, make_target    # noqa: E402

CURRIC_PROFILE = {"arm": "curric", "run_key": "cdev60", "title": "arm C curriculum GRPO from ckpt-50",
                  "stop": "STOP arm C: no L3 guard, no screen"}
ARMS = DG.arms_of(CURRIC_PROFILE)


def gate_of(seed):
    return make_target(seed)[1]["gate"]


def success_by_gate(facts):
    """-> {gate: {n, success, finish, comps_ok}} over one arm's dev60 facts, gates in toy.GATES order."""
    out = {g: {"n": 0, "success": 0, "finish": 0, "comps_ok": 0} for g in GATES}
    for f in facts:
        row = out[gate_of(f["seed"])]
        row["n"] += 1
        for k in ("success", "finish", "comps_ok"):
            row[k] += bool(f[k])
    return out


def summarize(e6371479, dev30new, cdev60):
    v, facts = DG.summarize_with_facts(e6371479, dev30new, cdev60, CURRIC_PROFILE)
    v["success_by_gate"] = {a: success_by_gate(facts[a]) for a in ARMS}
    return v


def markdown(v):
    L = [DG.markdown(v, CURRIC_PROFILE).rstrip("\n"), "", "Success by gate type (success / n; finish; comps_ok):", "",
         "| arm | " + " | ".join(GATES) + " |", "|---|" + "---|" * len(GATES)]
    for a in ARMS:
        L.append(f"| {a} | " + " | ".join(f"{r['success']}/{r['n']}; {r['finish']}; {r['comps_ok']}"
                                          for r in (v["success_by_gate"][a][g] for g in GATES)) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e6371479", default=str(DG.SD.E6371479)); ap.add_argument("--dev30new", default=str(DG.DEV30NEW))
    ap.add_argument("--cdev60", required=True); ap.add_argument("--out-dir", default=str(FSW))
    a = ap.parse_args(argv)
    v = summarize(Path(a.e6371479), Path(a.dev30new), Path(a.cdev60))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "ARMC_DEV60_VERDICT.json").write_text(json.dumps(v, indent=1))
    (out / "ARMC_DEV60_VERDICT.md").write_text(markdown(v))
    print(markdown(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

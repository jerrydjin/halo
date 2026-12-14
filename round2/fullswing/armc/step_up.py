#!/usr/bin/env python3
"""Arm C step-up rule (prereg section 3.5) on a stage's level-dev rollouts (CPU, no torch, no network).
  input   s<stage>/levdev/records.json of armc/rollout_stage.levdev_body = {"cur": [loop.run records of pi_s], "new": [... of pi_{s+1}]} and
          the stage's recorded level-dev seeds (seeds.py ledger). A seed with no record, or with a record rollout_stage did not mark complete
          (server error, deadline), counts as not success and not finished.
  facts   success = scorer bucket "success"; finish = bucket != "truncated" (summarize_dev60); CWF = success / finish (0 when nothing finished).
  rule    step up iff success(new) > success(cur) AND CWF(new) >= 0.5 x CWF(cur) AND finish(new) >= finish(cur) - 3 (exact fractions).
Usage: step_up.py --stage 1 [--root /mnt/halo/fullswing/armc] [--ledger armc/out/seeds_used.json]   exit 0 = step up, 3 = stop the curriculum."""
from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (str(REPO / "competition" / "interp_env"), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_metrics import score_records  # noqa: E402

from armc import seeds as SEEDS  # noqa: E402

LABELS = ("cur", "new")
FINISH_SLACK = 3
ROOT = Path("/mnt/halo/fullswing/armc")


def load_levdev(path):
    """rollout_stage's levdev records.json: {label: [loop.run records]} for labels cur (pi_s) and new (pi_{s+1})."""
    data = json.loads(Path(path).read_text())
    assert isinstance(data, dict) and sorted(data) == sorted(LABELS), f"{path}: levdev records must be {{label: records}} for {LABELS}"
    return {lab: list(data[lab]) for lab in LABELS}


def arm_counts(recs, seeds):
    """-> {n, success, finish, incomplete, missing, cwf} over `seeds`; a record outside `seeds` raises (leak guard)."""
    want = {int(s) for s in seeds}
    by_seed = {}
    for r in recs:
        s = int(r["seed"])
        assert s in want, f"LEAK GUARD: levdev record seed {s} is not a recorded level-dev seed"
        assert s not in by_seed, f"two levdev records for seed {s}"
        by_seed[s] = r
    done = [r for r in by_seed.values() if r["armc"].get("complete")]
    _, buckets = score_records(done) if done else ([], [])
    succ, fin = sum(b == "success" for b in buckets), sum(b != "truncated" for b in buckets)
    return {"n": len(want), "success": succ, "finish": fin, "incomplete": len(by_seed) - len(done), "missing": len(want - set(by_seed)),
            "cwf": Fraction(succ, fin) if fin else Fraction(0)}


def step_up_rule(cur, new):
    """cur / new: arm_counts. -> per-item verdicts and `step_up` (all hold)."""
    items = {"1_success_up": new["success"] > cur["success"], "2_cwf_floor": new["cwf"] >= cur["cwf"] / 2,
             "3_finish_guard": new["finish"] >= cur["finish"] - FINISH_SLACK}
    return {"items": items, "step_up": all(items.values()), "cwf_floor": float(cur["cwf"] / 2), "finish_floor": cur["finish"] - FINISH_SLACK}


def evaluate(levdev, seeds):
    arms = {lab: arm_counts(levdev[lab], seeds) for lab in LABELS}
    rule = step_up_rule(arms["cur"], arms["new"])
    return {"arms": {lab: dict(a, cwf=float(a["cwf"])) for lab, a in arms.items()}, **rule}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=sorted(SEEDS.LEVELS))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--ledger", default=str(SEEDS.LEDGER))
    a = ap.parse_args(argv)
    d = Path(a.root) / f"s{a.stage}" / "levdev"
    out = evaluate(load_levdev(d / "records.json"), SEEDS.require_recorded("levdev", a.stage, a.ledger))
    out["stage"] = a.stage
    (d / "step_up.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0 if out["step_up"] else 3


if __name__ == "__main__":
    sys.exit(main())

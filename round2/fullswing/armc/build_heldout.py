#!/usr/bin/env python3
"""Arm C amendment A1: the fixed held-out completion set for the log-prob instrumentation gate (CPU, $0).

Source: arm (b)'s dagsample records (runs/dagsample_1796747219, ckpt-50 sampled with the official 4-round/24-call protocol on seeds 610013-610072).
Seeds are outside arm C's train pool (620000-620599), level-dev pool (630000-630299), dev60 (20000-20099), screen (510000-510099) and the frozen
7700-7735. For the first 32 seeds (sorted) with >= 3 finished turns: the ckpt-50 turn at state r = 0 and r = 2 -> 64 rows {prompt, completion} rendered
with the same chat template and reasoning_effort as the training rows (build_groups.render_row). Deterministic; rerun reproduces the sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_groups as BG  # noqa: E402

RECORDS = HERE.parent / "runs" / "dagsample_1796747219" / "block0_610013" / "trained" / "repeat0" / "records.json"
OUT = HERE / "data" / "heldout_gate.jsonl"
N_SEEDS, TURNS = 32, (0, 2)
FORBIDDEN = [(620000, 620599), (630000, 630299), (20000, 20099), (510000, 510099), (7700, 7735)]


def clean(seed):
    return not any(lo <= seed <= hi for lo, hi in FORBIDDEN)


def build(records, tokdir=BG.DEFAULT_TOKDIR):
    tpl = BG.load_template(tokdir)
    rows = []
    recs = sorted((r for r in records if len(r["turns"]) >= 3 and all(t["finished"] for t in r["turns"][:3])), key=lambda r: r["seed"])[:N_SEEDS]
    assert len(recs) == N_SEEDS, f"only {len(recs)} usable seeds"
    for rec in recs:
        assert clean(int(rec["seed"])), f"seed {rec['seed']} is not held out"
        for r in TURNS:
            prefix = rec["msgs"][:2 * r + 1]
            assert prefix[-1]["role"] == "user" and len(prefix) == 2 * r + 1
            row = BG.render_row(tpl, {"prompt": [dict(m) for m in prefix], "completions": [[BG.completion_message(rec["turns"][r]["text"])]],
                                      "reasoning_effort": BG.REASONING_EFFORT})
            rows.append({"seed": int(rec["seed"]), "turn": r, "prompt": row["prompt"], "completion": row["completions"][0]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(RECORDS)); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    rows = build(json.loads(Path(a.records).read_text()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r) + "\n" for r in rows)
    Path(a.out).write_text(data)
    print(json.dumps({"rows": len(rows), "seeds": len({r["seed"] for r in rows}), "sha256": hashlib.sha256(data.encode()).hexdigest()}))


if __name__ == "__main__":
    main()

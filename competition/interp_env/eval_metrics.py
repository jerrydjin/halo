"""Scoring and aggregation for the interp eval (pure Python; no torch). Bucket rules and Wilson/Newcombe maths are those of
scripts/r1_score.py (halo-staging), lifted into functions so the eval harness and the unit tests share them.
Buckets: success | wrong_circuit | distractor | truncated (never left thinking, or no CLAIM block, incl. deadline-skipped) |
malformed (a CLAIM block was written but does not parse) | other (circuit right, effect number not reproduced)."""
from __future__ import annotations
import math, re
from collections import Counter

from scorer import score
from toy import make_target


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def bucket(row, rec):
    b = row["bucket"]
    if b == "truncated":
        ans = ((rec.get("final") or {}).get("answer") or "")
        if re.search(r"(?m)^\s*#*\s*\**CLAIM", ans):
            return "malformed"
        return "truncated"
    return {"not_reproduced": "other"}.get(b, b)


def score_records(recs):
    """recs: loop.run() records (or r1 records.json). -> (scored rows, per-record bucket list). Targets are rebuilt from the seed."""
    rows = [score(*make_target(r["seed"]), r) for r in recs]
    return rows, [bucket(s, r) for s, r in zip(rows, recs)]


def repeat_summary(recs):
    """One pass over the targets -> metrics dict (what `per_repeat` entries in metrics.json hold)."""
    rows, buckets = score_records(recs)
    n = len(rows); B = Counter(buckets); k = B.get("success", 0); lo, hi = wilson(k, n)
    claims = [s for s in rows if "claim" in s]; led = [e for r in recs for e in r.get("ledger", [])]
    return {"n": n, "solved": k, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)],
            "buckets": dict(B),
            "claims": len(claims), "claims_components_right": sum(s["comps_ok"] for s in claims),
            "claims_gate_right": sum(s["fn_ok"] for s in claims),
            "calls_mean": round(sum(r.get("calls_used", 0) for r in recs) / n, 2) if n else None,
            "rejected_calls": sum(1 for e in led if e.get("ok") is False),
            "turn_tokens_mean": round(sum(t["n_tokens"] for r in recs for t in r["turns"]) / max(1, sum(len(r["turns"]) for r in recs)), 1),
            "unfinished_turns": sum(1 for r in recs for t in r["turns"] if not t["finished"]),
            "by_gate": {g: [sum(1 for s in rows if s["gt"]["gate"] == g and s["bucket"] == "success"),
                            sum(1 for s in rows if s["gt"]["gate"] == g)] for g in ("AND", "OR", "AND_NOT")}}


def arm_summary(per_repeat):
    """Several passes -> the arm's headline. score = mean solve rate over repeats (fraction of targets solved)."""
    rates = [r["rate"] for r in per_repeat]; K = sum(r["solved"] for r in per_repeat); N = sum(r["n"] for r in per_repeat)
    lo, hi = wilson(K, N); m = sum(rates) / len(rates)
    sd = math.sqrt(sum((x - m) ** 2 for x in rates) / (len(rates) - 1)) if len(rates) > 1 else None
    B = Counter()
    for r in per_repeat:
        B.update(r["buckets"])
    return {"score": round(m, 4), "unit": "fraction of targets solved", "repeats": len(per_repeat), "n_targets_per_repeat": per_repeat[0]["n"],
            "solved_total": K, "n_total": N, "rate_sd_across_repeats": None if sd is None else round(sd, 4),
            "wilson95_pooled": [round(lo, 4), round(hi, 4)], "buckets_total": dict(B), "per_repeat": per_repeat}


def newcombe_diff(k1, n1, k2, n2):
    """trained (k2/n2) minus base (k1/n1), 95% Newcombe interval, in fractions. Pooled over repeats (repeats are not independent
    draws of targets, so read the interval as indicative only)."""
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); d = p2 - p1
    return {"trained_minus_base": round(d, 4),
            "newcombe95": [round(d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), 4), round(d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2), 4)]}

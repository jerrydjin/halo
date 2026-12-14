#!/usr/bin/env python3
"""Statistics of the ckpt-40 target job (round2/hf_jobs/ckpt3040/PREREG.md section 3), pure functions on per-item rows
[{"id", "ok", "n_tokens", ...}] as written by eff_tokens_job.arm_metrics (same item order in every arm).
  per arm   solved/n with a Wilson 95% CI; tokens per solved task = total generated tokens / solved, with a 95% bootstrap CI (items resampled)
  per pair  success difference (cand - ref) in pp with the paired Newcombe 95% CI (eff_common.paired_newcombe), exact two-sided McNemar p from the
            discordant counts, tokens-per-solved ratio cand/ref and mean-tokens ratio with paired bootstrap 95% CIs
  rule      target_ok = the candidate's success is not significantly worse than the reference's: (diff > 0) or (McNemar p >= 0.05)"""
from __future__ import annotations
import math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import eff_common as E  # noqa: E402

Z95 = 1.959964
N_BOOT = 4000


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p from the discordant counts b (cand only) and c (ref only)."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _ci(v):
    s = sorted(v)
    return [round(s[int(0.025 * len(s))], 4), round(s[int(0.975 * len(s)) - 1], 4)] if s else None


def arm_summary(rows, n_boot=N_BOOT, seed=1):
    n = len(rows); solved = sum(bool(r["ok"]) for r in rows); tot = sum(int(r["n_tokens"]) for r in rows)
    lo, hi = E.wilson(solved, n, Z95)
    rng = random.Random(seed); tps = []
    ok = [bool(r["ok"]) for r in rows]; tk = [int(r["n_tokens"]) for r in rows]
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        s = sum(ok[i] for i in idx)
        if s: tps.append(sum(tk[i] for i in idx) / s)
    return {"n": n, "solved": solved, "success": round(solved / n, 4) if n else None, "success_wilson95": [round(lo, 4), round(hi, 4)],
            "total_tokens": tot, "mean_tokens": round(tot / n, 2) if n else None,
            "tokens_per_solved": round(tot / solved, 2) if solved else None, "tokens_per_solved_ci95": _ci(tps)}


def paired(rows_c, rows_r, n_boot=N_BOOT, seed=2):
    """cand (c) versus reference (r), items paired by position."""
    a = [bool(x["ok"]) for x in rows_c]; b = [bool(x["ok"]) for x in rows_r]; n = len(a)
    both = sum(x and y for x, y in zip(a, b)); c_only = sum(x and not y for x, y in zip(a, b)); r_only = sum(y and not x for x, y in zip(a, b))
    neither = n - both - c_only - r_only
    d, lo, hi = E.paired_newcombe(both, c_only, r_only, neither)
    p = mcnemar_exact(c_only, r_only)
    tc = [int(x["n_tokens"]) for x in rows_c]; tr = [int(x["n_tokens"]) for x in rows_r]
    rng = random.Random(seed); tps, mt = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sc, sr = sum(a[i] for i in idx), sum(b[i] for i in idx)
        tcs, trs = sum(tc[i] for i in idx), sum(tr[i] for i in idx)
        if sc and sr: tps.append((tcs / sc) / (trs / sr))
        if trs: mt.append(tcs / trs)
    kc, kr = sum(a), sum(b)
    ratio = ((sum(tc) / kc) / (sum(tr) / kr)) if kc and kr else None
    return {"n": n, "success_diff_pp": round(100 * d, 2), "newcombe95_pp": [round(100 * lo, 2), round(100 * hi, 2)], "mcnemar_exact_p": round(p, 6),
            "table": {"both": both, "cand_only": c_only, "ref_only": r_only, "neither": neither},
            "tokens_per_solved_ratio": round(ratio, 4) if ratio else None, "tokens_per_solved_ratio_ci95": _ci(tps),
            "mean_tokens_ratio": round(sum(tc) / sum(tr), 4) if sum(tr) else None, "mean_tokens_ratio_ci95": _ci(mt), "n_boot": n_boot,
            "not_significantly_worse": bool(d > 0 or p >= 0.05)}


def analyze(arm_rows, cand="ckpt40", ref="ckpt50", n_boot=N_BOOT):
    """arm_rows: {arm name: rows}. The ship-rule pair is cand vs ref; base pairs are added when a base arm ran."""
    out = {"arms": {k: arm_summary(v, n_boot) for k, v in arm_rows.items()}, "pairs": {}}
    pairs = [(cand, ref)] + ([(ref, "base"), (cand, "base")] if "base" in arm_rows else [])
    for c, r in pairs:
        if c in arm_rows and r in arm_rows: out["pairs"][f"{c}_vs_{r}"] = paired(arm_rows[c], arm_rows[r], n_boot)
    key = f"{cand}_vs_{ref}"
    out["target_rule"] = ({"pair": key, "diff_pp": out["pairs"][key]["success_diff_pp"], "mcnemar_exact_p": out["pairs"][key]["mcnemar_exact_p"],
                           "target_ok": out["pairs"][key]["not_significantly_worse"]} if key in out["pairs"] else None)
    return out

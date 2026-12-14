"""Efficiency shot (round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md): reward, group selection, step sizing, guards and the win-rule statistics.
Pure python (math only); imported by the builder, the evaluator, the launcher, the dry run and the tests."""
from __future__ import annotations

import math

PREREG = "round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md"
K = 4
SAMPLE_MAX_TOKENS = 4096
LEN_COEF = 0.5                      # r = c * (1 - LEN_COEF * L / SAMPLE_MAX_TOKENS)
TIE_EPS = 1e-9
ALLCORRECT_PER_MIXED = 2            # all_correct groups kept <= 2 x mixed groups (mixed >= 1/3 of rows)
ROWS_PER_STEP = 32                  # gradient_accumulation_steps 32 x per_device_batch 1
STEPS = 280
MIN_STEPS = 200                     # fewer usable rows than 32 x 200 -> STOP before training
LR = 5e-5
CONFIRM_SEEDS = tuple(range(420000, 420300))
DEV_SEEDS = tuple(range(20000, 20060))
RETRY_DEV_SEEDS = tuple(range(430000, 430030))   # retry: 30 FRESH dev seeds (round2/hf_jobs/eff/out/eff_retry_dev_seed_check.json)
NI_MARGIN_PP = -2.0
NI_ALPHA_ONE_SIDED = 0.05
TOKEN_REDUCTION_MIN = 0.15
CAP_USD, BASELINE_USD = 110.0, 156.6657
FLOOR_USD = 46.67
H200_USD_PER_S = 5.0 / 3600

# measured inputs (prereg section 4)
S_PER_STEP_8 = 10.84                # A2, 8 groups, completion <= 4096, H200
S_PER_SEED_SAMPLE = (1224.0 - 143.0) / 600    # A2 sample 1: 600 seeds x 4 @4096
MIXED_PER_SEED = 249 / 1200         # A2 samples 1+2


def reward(ok, finished, n_tokens, cap=SAMPLE_MAX_TOKENS, coef=LEN_COEF):
    """None = masked (not finished by EOS within the cap); else c * (1 - coef * L / cap)."""
    if not finished:
        return None
    c = 1.0 if ok else 0.0
    return c * (1.0 - coef * min(int(n_tokens), cap) / cap)


def categorize(rewards, oks):
    """rewards/oks of the NON-masked members -> skipped_lt2 | all_wrong | tied | mixed | all_correct."""
    if len(rewards) < 2:
        return "skipped_lt2"
    if not any(oks):
        return "all_wrong"
    if max(rewards) - min(rewards) <= TIE_EPS:
        return "tied"
    return "all_correct" if all(oks) else "mixed"


def select(groups, rows_per_step=ROWS_PER_STEP, steps=STEPS, per_mixed=ALLCORRECT_PER_MIXED, min_steps=MIN_STEPS):
    """groups: dicts with 'seed' and 'category' in {mixed, all_correct}. Every mixed group, plus all_correct groups in ascending seed order up to
    per_mixed x n_mixed; rows ordered by seed; the first rows_per_step x steps. -> (rows, plan)."""
    mixed = sorted((g for g in groups if g["category"] == "mixed"), key=lambda g: g["seed"])
    allc = sorted((g for g in groups if g["category"] == "all_correct"), key=lambda g: g["seed"])
    allc = allc[:per_mixed * len(mixed)]
    rows = sorted(mixed + allc, key=lambda g: g["seed"])
    want = rows_per_step * steps
    use_steps = steps if len(rows) >= want else len(rows) // rows_per_step
    rows = rows[:rows_per_step * use_steps]
    plan = {"n_mixed_available": len(mixed), "n_all_correct_kept_cap": len(allc), "rows_available": len(mixed) + len(allc),
            "steps": use_steps, "rows_used": len(rows), "n_mixed_used": sum(g["category"] == "mixed" for g in rows),
            "n_all_correct_used": sum(g["category"] == "all_correct" for g in rows), "stop": use_steps < min_steps}
    plan["mixed_fraction_used"] = round(plan["n_mixed_used"] / len(rows), 4) if rows else None
    return rows, plan


def step_cost_table(steps=STEPS, rows_per_step=ROWS_PER_STEP, s_per_step_8=S_PER_STEP_8, s_per_seed=S_PER_SEED_SAMPLE,
                    mixed_per_seed=MIXED_PER_SEED, per_mixed=ALLCORRECT_PER_MIXED, fixed_s=4 * 600 + 300, rate=H200_USD_PER_S):
    rows_per_seed = (1 + per_mixed) * mixed_per_seed
    s_step = s_per_step_8 * rows_per_step / 8
    seeds_per_step = rows_per_step / rows_per_seed
    per_step = s_step * rate + seeds_per_step * s_per_seed * rate
    seeds = steps * seeds_per_step
    return {"s_per_step": round(s_step, 2), "train_usd_per_step": round(s_step * rate, 4), "rows_per_seed": round(rows_per_seed, 4),
            "seeds_per_step": round(seeds_per_step, 2), "sample_usd_per_step": round(seeds_per_step * s_per_seed * rate, 4),
            "usd_per_step": round(per_step, 4), "fixed_usd": round(fixed_s * rate, 2), "steps": steps, "seeds_needed": math.ceil(seeds),
            "sample_usd": round(seeds * s_per_seed * rate, 2), "train_usd": round(steps * s_step * rate, 2),
            "total_usd": round(steps * per_step + fixed_s * rate, 2), "steps_for_60": int((60 - fixed_s * rate) / per_step)}


# ---------------------------------------------------------------- statistics (win rule)
def _z(alpha_one_sided):
    # inverse normal CDF by bisection (no scipy needed)
    lo, hi = 0.0, 10.0
    p = 1 - alpha_one_sided
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wilson(k, n, z):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def paired_newcombe(both, a_only, b_only, neither, alpha_two_sided=0.05):
    """Newcombe (1998) method 10 for the paired difference p_a - p_b, exactly as the vendored analyze_screen.paired_newcombe (phi clipped at 0,
    clipped Wilson limits) but with z taken from alpha. -> (diff, lo, hi) as proportions."""
    a, b, c, d = both, a_only, b_only, neither
    n = a + b + c + d
    z = _z(alpha_two_sided / 2)
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if den == 0 else (a * d - b * c) / math.sqrt(den)
    phi = max(phi, 0.0)
    dlt = p1 - p2
    lo = dlt - math.sqrt(max((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2), 0.0))
    hi = dlt + math.sqrt(max((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2), 0.0))
    return dlt, lo, hi


def noninferiority(paired, margin_pp=NI_MARGIN_PP, alpha_one_sided=NI_ALPHA_ONE_SIDED):
    """paired = analyze_screen's paired_success block (adapter = pick, base = ckpt-50)."""
    d, lo, hi = paired_newcombe(paired["both"], paired["adapter_only_c"], paired["base_only_b"], paired["neither"], 2 * alpha_one_sided)
    return {"test": "Newcombe (1998) method 10 paired hybrid score, one-sided lower bound", "alpha_one_sided": alpha_one_sided,
            "diff_pp": round(100 * d, 2), "lower_pp": round(100 * lo, 2), "upper_90_pp": round(100 * hi, 2), "margin_pp": margin_pp,
            "pass": 100 * lo > margin_pp}


def token_reduction(mean_ref, mean_pick, min_frac=TOKEN_REDUCTION_MIN):
    red = (mean_ref - mean_pick) / mean_ref if mean_ref else 0.0
    return {"mean_ckpt50": mean_ref, "mean_pick": mean_pick, "reduction": round(red, 4), "min": min_frac, "pass": red >= min_frac}


def paired_bootstrap_ci(xs, ys, n_boot=4000, seed=0):
    import random
    rng = random.Random(seed)
    n = len(xs)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        mx = sum(xs[i] for i in idx) / n
        my = sum(ys[i] for i in idx) / n
        vals.append((mx - my) / mx if mx else 0.0)
    vals.sort()
    return [round(vals[int(0.025 * n_boot)], 4), round(vals[int(0.975 * n_boot) - 1], 4)]


def win_verdict(scored):
    """scored = analyze_screen.analyze(items, {"adapter": pick, "base": ckpt50}) with rows kept."""
    ni = noninferiority(scored["paired_success"])
    tr = token_reduction(scored["arms"]["base"]["mean_tokens_all"], scored["arms"]["adapter"]["mean_tokens_all"])
    if scored.get("rows"):
        tr["bootstrap95_reduction"] = paired_bootstrap_ci([x["n_tokens"] for x in scored["rows"]["base"]],
                                                          [x["n_tokens"] for x in scored["rows"]["adapter"]])
    return {"noninferiority": ni, "tokens": tr, "WIN": bool(ni["pass"] and tr["pass"])}


# ---------------------------------------------------------------- collapse guards (A2's amended guard)
def collapse_guard(arm, ref, n, floor_frac=0.2):
    """arm/ref = analyze_screen arm blocks (candidate / ckpt-50 in the same load). CWF and the success floor are the STOP guards."""
    cwf, rcwf = arm.get("cwf_rate") or 0.0, ref.get("cwf_rate") or 0.0
    empty = arm.get("buckets", {}).get("unparsed", 0) + arm.get("buckets", {}).get("empty", 0)
    checks = {"cwf": cwf >= 0.5 * rcwf, "success_floor": arm["success"] >= math.ceil(floor_frac * n),
              "empty_le_10pct": empty <= 0.10 * n, "median_finished_len_ge_300": (arm.get("median_finished_len") or 0) >= 300}
    return {"checks": checks, "trip_stop": not (checks["cwf"] and checks["success_floor"]), "pass": all(checks.values()),
            "cwf": cwf, "ref_cwf": rcwf, "success": arm["success"], "n": n}


def dev_pick(arms, ref_name="ckpt50", n=60, slack=3):
    """arms: {name: analyze arm block} incl. ref. -> {'stop': bool, 'pick': name|None, 'guards': {...}}."""
    ref = arms[ref_name]
    guards = {k: collapse_guard(v, ref, n) for k, v in arms.items() if k != ref_name}
    if any(g["trip_stop"] for g in guards.values()):
        return {"stop": True, "reason": "a checkpoint tripped the CWF or success-floor guard", "pick": None, "guards": guards}
    ok = [k for k, g in guards.items() if g["pass"] and arms[k]["success"] >= ref["success"] - slack]
    if not ok:
        return {"stop": True, "reason": f"no checkpoint passes the guards with success >= ckpt-50 - {slack}", "pick": None, "guards": guards}
    pick = min(ok, key=lambda k: (arms[k]["mean_tokens_all"], k))
    return {"stop": False, "pick": pick, "guards": guards}

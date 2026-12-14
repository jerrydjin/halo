#!/usr/bin/env python3
"""Price the forced-stop training arms, the 100-fresh-seed paired screen and follow-up forced-stop sampling. Pure python, no network, $0.
Inputs: forced_stop/out/{DESIGN_NUMBERS.json, SCREEN_SIZES.json}, grpo/run/{result.json, grpo_metrics.json}, the screen seeds file (--seeds), the fs configs,
optionally the pilot's result.json (--pilot-result; fields sampling_wall_s, samples_written, boot_s_since_launch, server_ready_since_launch, final_metrics)
and its samples.jsonl (--pilot-samples, for the request prompt tokens). Writes out/PRICE_TABLE.json and prints a markdown table.
H200 = $0.001414/s, +100 s overhead per launch (the existing price tables). Per-run limit $10, cumulative $50."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
FS_OUT = PIVOT / "forced_stop" / "out"
RATE, OVH = 0.001414, 100.0
PER_RUN_LIMIT, CUM_LIMIT = 10.0, 50.0
TIMEOUT_FACTOR_TRAIN, TIMEOUT_FACTOR_SCREEN = 1.3, 1.15
SENSITIVITY_S_PER_STEP = 16.0
GRPO_S_PER_STEP_MEASURED, GRPO_ROW_TOKENS_MEAN, FS_ROW_TOKENS_MEAN = 9.6, 2800.0, 3650.0
# forced-stop rows carry a ~3.3k-token prompt (mean 3,288 + <= 64) against the stand-alone GRPO row's ~2.8k (951 prompt + 1,837 completion): scale the measured 9.6 s/step by the token ratio
EXPECTED_S_PER_STEP_FS = round(GRPO_S_PER_STEP_MEASURED * FS_ROW_TOKENS_MEAN / GRPO_ROW_TOKENS_MEAN, 1)   # 12.5
# pilot cost model (FORCED_STOP_PILOT_REPORT.md section 4): computed prefill tokens = sum over requests of (prompt + cut + 5) x 0.88, rate 17.8k tok/s, fixed 141 s/launch
PILOT_RATE, PILOT_COMPUTED_RATIO, PILOT_FIXED_S = 17800.0, 0.88, 141.0
ASSUMED_PREFILL = 15000.0
SAMPLES_PER_REQUEST, DECODE_TOKENS_PER_SAMPLE = 4, 40
# screen timing fit (forced_stop/design_numbers.py, screen_sizes.py): sec/step = A + B*(n/30)*(L+G); adapter pass x1.063; 2,048 steps per chunk
FIT_A, FIT_B, FIT_G, ADAPTER_X, SCREEN_STEPS, MAX_BATCH = 0.175137, 1.903e-05, 1024.0, 1.063, 2048, 34
LOAD_EXPECTED, LOAD_CAP = 60.0, 76.0


def usd(seconds):
    return round((seconds + OVH) * RATE, 4)


def ceil10(x):
    return int(math.ceil(x / 10.0) * 10)


# ---------------------------------------------------------------- training
def grpo_measured(result, metrics):
    """Measured stand-alone GRPO run: s/step (health mean, first step excluded), first step, fixed seconds = wall since launch - train_runtime."""
    st = metrics.get("step_times") or []
    s_step = result["health"]["mean_s_per_step"]
    first = st[0] if st else s_step
    train_rt = float(result["metrics_summary"]["train_wall_s"])
    fixed = float(result["since_launch_s"]) - train_rt
    return {"s_per_step": s_step, "first_step_s": round(first, 2), "train_runtime_s": train_rt, "wall_since_launch_s": result["since_launch_s"],
            "fixed_s(load+tokenize+save, = wall - train_runtime)": round(fixed, 1), "steps": len(metrics.get("logs", []))}


def train_price(steps, m, s_step=None):  # s_step default = EXPECTED_S_PER_STEP_FS (see above) unless m is asked for the measured GRPO value
    """expected = fixed + first step + (steps-1) x s/step; timeout = ceil10(expected x 1.3); cap = (timeout + 100 s) x rate."""
    s = EXPECTED_S_PER_STEP_FS if s_step is None else s_step
    exp = m["fixed_s(load+tokenize+save, = wall - train_runtime)"] + max(m["first_step_s"], s) + (steps - 1) * s
    to = ceil10(exp * TIMEOUT_FACTOR_TRAIN)
    return {"steps": steps, "rows": steps * 8, "s_per_step": s, "expected_s": round(exp, 1), "expected_usd": usd(exp), "timeout_s": to, "cap_usd": usd(to)}


# ---------------------------------------------------------------- screen
def screen_chunk_s(n, max_len):
    return SCREEN_STEPS * (FIT_A + FIT_B * (n / 30.0) * (max_len + FIT_G))


def chunk_sizes(n, maxb=MAX_BATCH):
    k = math.ceil(n / maxb); base, extra = divmod(n, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def chunk_plan(seeds_doc):
    """[(n, max_len)] for the new seeds under the screen stage's chunking (MAX_BATCH=34 under the n*L^2 <= 140e6 rule, as the running screen:
    modal/pivot_stage_screen.py): chunk sizes via chunk_sizes(n) with the seeds file's max prompt length; with no file, the designed 34/33/33 at L=1,794.
    (The seeds file's own 'chunk_plan_harness_as_is' is the unmodified MAX_BATCH=30 plan, 30/30/30/10, which would cost more: SCREEN_SIZES.json.)"""
    if seeds_doc:
        n = len(seeds_doc.get("seeds", [])) or 100; L = int((seeds_doc.get("prompt_len_tokens") or {}).get("max", 1794))
        assert chunk_sizes(n)[0] * L * L <= 140e6, "n*L^2 memory rule violated for the 34-chunk plan"
        return [(c, L) for c in chunk_sizes(n)], f"{n} seeds in chunks <= {MAX_BATCH} (n*L^2 <= 140e6 holds) at the file's max prompt length {L}"
    return [(c, 1794) for c in chunk_sizes(100)], "ASSUMED (seeds file missing): 100 seeds, chunks 34/33/33, L=1,794"


def screen_price(plan):
    base = sum(screen_chunk_s(n, L) for n, L in plan); ad = base * ADAPTER_X
    def p(seconds_exp, seconds_cap_body):
        to = round(seconds_cap_body * TIMEOUT_FACTOR_SCREEN)
        return {"expected_s": round(seconds_exp), "expected_usd": usd(seconds_exp), "timeout_s(1.15x)": to, "cap_usd": usd(to)}
    return {"chunks": [n for n, _ in plan], "base_pass_s": round(base), "adapter_pass_s": round(ad),
            "base_plus_adapter": p(LOAD_EXPECTED + base + ad, LOAD_CAP + base + ad),
            "adapter_only(base results on the SAME seeds exist)": p(LOAD_EXPECTED + ad, LOAD_CAP + ad),
            "note_iii": ("the running 400000-400099 screen's base arm cannot be reused for seeds 400120+: a paired McNemar test needs base and adapter on the "
                         "same items, so a new seed set needs its own base pass (option i)")}


# ---------------------------------------------------------------- sampling
def sampling_expected(s, prefill_rate=ASSUMED_PREFILL):
    """DESIGN_NUMBERS model: overhead + computed prefill / rate + decode tokens / decode rate."""
    e = s["expected"]; dec = s["requests(n=4)"] * SAMPLES_PER_REQUEST * DECODE_TOKENS_PER_SAMPLE / e["decode_tok_s(S1 actual)"]
    sec = e["overhead_s(S1 actual 188)"] + e["prefill_tokens_computed"] / prefill_rate + dec
    return {"seconds": round(sec, 1), "usd": usd(sec), "prefill_rate_tok_s": prefill_rate}


def pilot_measured(pilot, design, samples=None):
    """Measured rate = total request prompt tokens / sampling_wall_s. Request prompt tokens come from the pilot samples (sum of req_prompt_len over distinct
    requests) when given, else from DESIGN_NUMBERS' pilot sum scaled to the requests actually written (samples_written / 4)."""
    dp = design["pricing_sampling"]["pilot_(all L3-full P2-true cuts + 300 random other L3-full cuts)"]
    if samples:
        req = {}
        for s in samples:
            req[(s["tid"], s["nominal"])] = s.get("req_prompt_len") or s.get("prompt_tokens")
        tokens, n_req, basis = sum(req.values()), len(req), "pilot samples.jsonl: sum of req_prompt_len over distinct (tid, nominal) requests"
        dec_tokens = sum(int(s.get("n_tokens", 0)) for s in samples)
    else:
        n_req = int(pilot.get("samples_written", dp["samples"])) / SAMPLES_PER_REQUEST
        tokens = dp["prompt_tokens_sum_per_request"] * n_req / dp["requests(n=4)"]; basis = "DESIGN_NUMBERS pilot prompt-token sum scaled by samples_written/4"
        dec_tokens = None
    wall = float(pilot["sampling_wall_s"])
    return {"requests": n_req, "request_prompt_tokens": round(tokens), "sampling_wall_s": wall, "measured_rate_tok_s": round(tokens / wall, 1),
            "decode_tokens": dec_tokens, "basis": basis, "overhead_s": float(pilot.get("server_ready_since_launch") or 188.0),
            "derivation": "measured_rate = total request prompt tokens / sampling_wall_s (all wall time charged to prefill, prefix-cache hits included)",
            "caveat": ("demand-limited: the pilot set is small (481 requests) and its wall includes decode and queueing, so this is a LOWER bound on prefill "
                       "capacity; it is still the right rate to scale the same workload shape (same n=4, ~40 decode tokens, same cut ordering)")}


def reprice_sampling(design, meas):
    """Re-price a follow-up set at the pilot's measured rate: overhead + set request prompt tokens / measured rate (same derivation as the rate)."""
    out = {}
    for name, key in (("all_L3_tiers_3826_cuts", "full_all_tiers_snapped"), ("L3_full_only_1765_cuts", "L3_full_only_snapped")):
        s = design["pricing_sampling"][key]
        sec = meas["overhead_s"] + s["prompt_tokens_sum_per_request"] / meas["measured_rate_tok_s"]
        to = ceil10(sec * 1.3)
        out[name] = {"requests": s["requests(n=4)"], "prompt_tokens": s["prompt_tokens_sum_per_request"], "expected_s": round(sec, 1), "expected_usd": usd(sec),
                     "timeout_s(1.3x)": to, "cap_usd": usd(to), "assumed_rate_model(15k tok/s)": sampling_expected(s),
                     "fits_10_per_run": usd(to) <= PER_RUN_LIMIT}
    return out


def pilot_prefill_model(pilot=None, samples=None):
    """Computed-prefill rate and computed/unique ratio. Defaults = FORCED_STOP_PILOT_REPORT.md section 4 (17.8k tok/s, 0.88, fixed 141 s). With the pilot's result.json
    (final_metrics) the rate is recomputed as (prompt_tokens_total - prefix_cache_hits_total) / sampling_wall_s; with samples.jsonl too the ratio is computed / sum of
    the distinct requests' prompt lengths. This is the one-command re-price hook (reprice.sh)."""
    rate, ratio, fixed, basis = PILOT_RATE, PILOT_COMPUTED_RATIO, PILOT_FIXED_S, "defaults from FORCED_STOP_PILOT_REPORT.md section 4"
    if pilot:
        fm = pilot.get("final_metrics")
        if isinstance(fm, str):
            import ast
            try: fm = ast.literal_eval(fm)
            except Exception: fm = None
        if isinstance(fm, dict):
            pt = sum(v for k, v in fm.items() if k.startswith("vllm:prompt_tokens_total")); hit = sum(v for k, v in fm.items() if k.startswith("vllm:prefix_cache_hits_total"))
            if pt and pilot.get("sampling_wall_s"):
                computed = pt - hit; rate = computed / float(pilot["sampling_wall_s"]); basis = f"pilot final_metrics: computed prefill {computed/1e6:.2f}M tokens / sampling_wall_s {pilot['sampling_wall_s']}"
                if samples:
                    req = {}
                    for x in samples: req[(x["tid"], x["nominal"])] = x.get("req_prompt_len") or x.get("prompt_tokens")
                    ratio = computed / sum(req.values()); basis += f"; computed / unique request tokens = {ratio:.3f} over {len(req)} requests"
        since = pilot.get("since_launch_s")
        if since and pilot.get("sampling_wall_s"):
            fixed = float(since) - float(pilot["sampling_wall_s"]) + 0.0   # billed wall (boot + server + teardown) minus the sampling window
            basis += f"; fixed overhead {fixed:.0f} s = since_launch_s - sampling_wall_s"
    return {"rate_tok_s": round(rate, 1), "computed_over_unique": round(ratio, 3), "fixed_s": round(fixed, 1), "basis": basis}


def followup_sampling(model, pop_path, data_path):
    """Price follow-up sampling programs (n=4, ~40 decode tokens) at the measured model: seconds = fixed + 0.88 x sum(prompt + cut + 5) / rate."""
    pop = json.load(open(pop_path)); D = json.load(open(data_path))["traces"]
    plen = {}
    for t in D: plen.setdefault(t["stratum"], []).append(len(t["prompt_ids"]))
    plen = {k: sum(v) / len(v) for k, v in plen.items()}
    def prog(tiers, cuts):
        toks, n = 0.0, 0
        for t in pop:
            if t["stratum"] not in tiers: continue
            for c in cuts:
                v = t["cuts"].get(str(c))
                if v: toks += plen[t["stratum"]] + v["cut"] + 5; n += 1
        sec = model["fixed_s"] + model["computed_over_unique"] * toks / model["rate_tok_s"]; to = ceil10(sec * 1.3)
        return {"requests": n, "unique_request_tokens": round(toks), "expected_s": round(sec), "expected_usd": usd(sec), "timeout_s(1.3x)": to, "cap_usd": usd(to), "fits_10_per_run": usd(to) <= PER_RUN_LIMIT}
    return {"L3-full cuts 1600+1800": prog({"L3-full"}, (1600, 1800)), "L3-full all 5 cuts": prog({"L3-full"}, (1800, 1600, 1400, 1200, 1000)),
            "all L3 tiers cuts 1600+1800": prog({"L3-full", "L3-mid", "L3-mini"}, (1600, 1800)), "all L3 tiers all 5 cuts": prog({"L3-full", "L3-mid", "L3-mini"}, (1800, 1600, 1400, 1200, 1000)),
            "mean_prompt_tokens_by_tier": {k: round(v) for k, v in plen.items()}}


# ---------------------------------------------------------------- main
# ---------------------------------------------------------------- next screen (champion = GRPO checkpoint-50) and S1 regeneration from checkpoint-50
def screen_arms_price(n, n_base, n_adapter, L=1798):
    """One launch, n fresh seeds, n_base base passes (0/1) + n_adapter adapter passes (ckpt-50, new adapters ...), chunks <= 34 (n*L^2 <= 140e6).
    Per-pass model = the screen fit; the running 100-seed screen took 2,800 s vs the model's 3,036 s (base+adapter), i.e. the model is ~8% conservative."""
    plan = [(c, L) for c in chunk_sizes(n)]
    assert plan[0][0] * L * L <= 140e6, "n*L^2 memory rule violated"
    base = sum(screen_chunk_s(c, l) for c, l in plan); ad = base * ADAPTER_X
    body = n_base * base + n_adapter * ad; exp = LOAD_EXPECTED + body; to = round((LOAD_CAP + body) * TIMEOUT_FACTOR_SCREEN)
    return {"n": n, "chunks": [c for c, _ in plan], "passes": {"base": n_base, "adapter": n_adapter}, "expected_s": round(exp), "expected_usd": usd(exp),
            "timeout_s(1.15x)": to, "cap_usd": usd(to), "fits_under_10": usd(to) <= PER_RUN_LIMIT}


def next_screen_options(L=1798):
    """champion-relative screens. 2-way = ckpt-50 + new adapter (primary comparison); 3-way = + base. Also two new adapters vs ckpt-50, and the 200-seed split into 2 launches of 100."""
    out = []
    for n in (100, 150, 200):
        for label, nb, na in (("2-way: ckpt-50 + new adapter", 0, 2), ("3-way: base + ckpt-50 + new adapter", 1, 2), ("3-way: ckpt-50 + 2 new adapters (no base)", 0, 3),
                              ("4-way: base + ckpt-50 + 2 new adapters", 1, 3)):
            r = screen_arms_price(n, nb, na, L); r["option"] = f"{label}, n={n}"; out.append(r)
    for label, nb, na in (("2-way: ckpt-50 + new adapter", 0, 2), ("3-way: base + ckpt-50 + new adapter", 1, 2)):
        a = screen_arms_price(100, nb, na, L)
        out.append({"option": f"{label}, n=200 as TWO launches of 100 seeds (analysis only after both)", "expected_usd": round(2 * a["expected_usd"], 4), "cap_usd": round(2 * a["cap_usd"], 4),
                    "fits_under_10": a["cap_usd"] <= PER_RUN_LIMIT, "per_launch": a, "note": "each launch must fit $10; the pooled test is pre-registered, no interim decision"})
    return out


S1_STEADY_TOK_S, S1_LOAD_S = 4487.0, 135.0          # S1_REPORT.md: '2800 requests, 696 items, 1091 s, 4487 tok/s' (base model, vLLM, T=0.7); server ready 135 s
CKPT50_TRUNC_RATE_L3FULL = 0.54                      # SCREEN100_REPORT.md: ckpt-50 finish 46/100 at 2,048 tokens (base 29/100)


def regen_from_ckpt50(n_truncated=447, mean_decode_tokens=1700.0, mean_prompt_tokens=1790.0):
    """Price of REGENERATING truncated L3 traces from checkpoint-50 (S1 sampling with the adapter) + the forced-answer follow-up at the measured pilot model.
    samples needed = n_truncated / 0.54 (L3-full rate; mid/mini unknown). vLLM serving of the LoRA adapter on Mini is UNVERIFIED (S1 and the pilot ran the base model):
    a LoRA penalty factor on the 4,487 tok/s steady rate is assumed (1.0 optimistic / 0.7 expected / 0.5 pessimistic). Fallback = the screen's HF generate with PEFT."""
    n_samp = math.ceil(n_truncated / CKPT50_TRUNC_RATE_L3FULL); dec = n_samp * mean_decode_tokens; pre = n_samp * mean_prompt_tokens
    out = {"samples_needed": n_samp, "decode_tokens": round(dec), "prefill_tokens": round(pre), "basis": "447 = the pilot's truncated-trace count; 0.54 = ckpt-50 truncation rate on L3-full", "vllm_lora": {}}
    for name, f in (("optimistic_1.0", 1.0), ("expected_0.7", 0.7), ("pessimistic_0.5", 0.5)):
        sec = S1_LOAD_S + dec / (S1_STEADY_TOK_S * f) + pre / 17487.0; to = ceil10(sec * TIMEOUT_FACTOR_TRAIN)
        out["vllm_lora"][name] = {"expected_s": round(sec), "expected_usd": usd(sec), "timeout_s": to, "cap_usd": usd(to)}
    per100 = 1393.0   # measured screen: 100 samples, 1 adapter pass
    sec = LOAD_EXPECTED + n_samp / 100.0 * per100
    out["hf_generate_fallback"] = {"expected_s": round(sec), "expected_usd": usd(sec), "launches_needed_for_10usd_cap": math.ceil(usd(sec * 1.15) / PER_RUN_LIMIT),
                                   "note": "HF generate is ~10x slower than vLLM: split over launches, or do not use"}
    return out


def build(design, screen_sizes, result, metrics, seeds_doc, cfgs, pilot=None, pilot_samples=None):
    m = grpo_measured(result, metrics)
    arms = {}
    for name, cfg in cfgs.items():
        steps = int(cfg.get("max_steps", 50))
        s_arm = EXPECTED_S_PER_STEP_FS if not name.startswith("combined") else round(GRPO_S_PER_STEP_MEASURED * (GRPO_ROW_TOKENS_MEAN + FS_ROW_TOKENS_MEAN) / 2 / GRPO_ROW_TOKENS_MEAN, 1)
        arms[name] = {"expected": train_price(steps, m, s_arm), f"sensitivity_{SENSITIVITY_S_PER_STEP:g}_s_per_step": train_price(steps, m, SENSITIVITY_S_PER_STEP),
                      "basis": f"{EXPECTED_S_PER_STEP_FS} s/step = the measured 9.6 s/step on GRPO rows (~2.8k tokens) scaled by row tokens (forced-stop rows ~3.65k: prompt mean 3,288 and max 3,594 + <= 64 completion); the cap uses a 1.3x timeout; the sensitivity line is 16 s/step"}
    plan, plan_basis = chunk_plan(seeds_doc)
    scr = screen_price(plan); scr["chunk_plan_basis"] = plan_basis; scr["chunk_plan"] = plan
    ref = screen_sizes["n=100"]["memory_rule_chunks(n*L^2<=140e6 -> max 43)"]
    scr["reference_SCREEN_SIZES_n100_34_33_33"] = ref
    lines = []
    for name, a in arms.items():
        lines.append({"launch": f"train {name}", "expected_usd": a["expected"]["expected_usd"], "cap_usd": a["expected"]["cap_usd"]})
    lines.append({"launch": "screen (i) base + adapter, new seeds", "expected_usd": scr["base_plus_adapter"]["expected_usd"], "cap_usd": scr["base_plus_adapter"]["cap_usd"]})
    lines.append({"launch": "screen (ii) adapter only (base on same seeds exists)", "expected_usd": scr["adapter_only(base results on the SAME seeds exist)"]["expected_usd"],
                  "cap_usd": scr["adapter_only(base results on the SAME seeds exist)"]["cap_usd"]})
    for name, a in arms.items():
        lines.append({"launch": f"PLAN {name} + screen (i)", "expected_usd": round(a["expected"]["expected_usd"] + scr["base_plus_adapter"]["expected_usd"], 4),
                      "cap_usd": round(a["expected"]["cap_usd"] + scr["base_plus_adapter"]["cap_usd"], 4), "plan": True})
    for ln in lines:
        ln["fits_under_10_per_run"] = (ln["cap_usd"] <= PER_RUN_LIMIT) if not ln.get("plan") else "n/a (2 launches; each must fit)"
    out = {"rate_usd_per_s": RATE, "overhead_s_per_launch": OVH, "per_run_limit_usd": PER_RUN_LIMIT, "cumulative_limit_usd": CUM_LIMIT,
           "grpo_measured": m, "training_arms": arms, "screen_100_fresh_seeds": scr, "lines": lines,
           "sampling_assumed": {k: sampling_expected(design["pricing_sampling"][v]) for k, v in (("all_L3_tiers_3826_cuts", "full_all_tiers_snapped"),
                                                                                                   ("L3_full_only_1765_cuts", "L3_full_only_snapped"))}}
    if pilot is not None:
        meas = pilot_measured(pilot, design, pilot_samples); out["pilot_measured"] = meas; out["sampling_repriced"] = reprice_sampling(design, meas)
        out["pilot_final_metrics"] = pilot.get("final_metrics")
    # ---- measured pilot model (rate 17.8k tok/s, computed/unique 0.88, fixed 141 s) for follow-up sampling, and next-round options under $10 per run
    pm = pilot_prefill_model(pilot, pilot_samples); out["pilot_prefill_model"] = pm
    pp, pd = PIVOT / "forced_stop/pilot/data/population_flags.json", PIVOT / "forced_stop/pilot/data/pilot_data.json"
    if pp.is_file() and pd.is_file(): out["followup_sampling_measured_model"] = followup_sampling(pm, pp, pd)
    scr_i = scr["base_plus_adapter"]; scr_ii = scr["adapter_only(base results on the SAME seeds exist)"]
    ad_extra = {"expected_usd": round(usd(scr["adapter_pass_s"]) - OVH * RATE, 4), "cap_usd": round(usd(scr["adapter_pass_s"] * TIMEOUT_FACTOR_SCREEN) - OVH * RATE, 4)}
    two = {"expected_usd": round(scr_i["expected_usd"] + ad_extra["expected_usd"], 4), "cap_usd": round(scr_i["cap_usd"] + ad_extra["cap_usd"], 4)}
    tp = arms["P-from-base"]["expected"]; tc = arms["combined"]["expected"]
    tg = arms["P-from-grpo50"]["expected"]; tc50 = arms["combined50"]["expected"]
    opts = [("A. train P-from-ckpt50 = forced-stop only, continues GRPO checkpoint-50 (DEFAULT, 1 launch)", tg), ("B. train combined-from-ckpt50 = GRPO rows + forced rows, continues ckpt-50 (DEFAULT combined, 1 launch)", tc50),
            ("C. train P-from-base (ablation, 1 launch)", tp), ("D. train combined-from-base (ablation, 1 launch)", tc),
            ("S2. screen 2-way ckpt-50 + new adapter, 100 NEW seeds 400120+ (primary comparison, 1 launch)", None), ("S3. screen 3-way base + ckpt-50 + new, 100 seeds (1 launch)", None)]
    ns = next_screen_options()
    byname = {o["option"]: o for o in ns}
    s2, s3 = byname["2-way: ckpt-50 + new adapter, n=100"], byname["3-way: base + ckpt-50 + new adapter, n=100"]
    opts[-2] = (opts[-2][0], s2); opts[-1] = (opts[-1][0], s3)
    out["next_round_options"] = [{"option": n, "expected_usd": o["expected_usd"], "cap_usd": o["cap_usd"], "fits_under_10_per_run": o["cap_usd"] <= PER_RUN_LIMIT} for n, o in opts]
    e = lambda o: o["expected_usd"]; c = lambda o: o["cap_usd"]
    s2n = byname["2-way: ckpt-50 + new adapter, n=100"]; s3two = byname["3-way: ckpt-50 + 2 new adapters (no base), n=100"]; s4 = byname["4-way: base + ckpt-50 + 2 new adapters, n=100"]
    rg = regen_from_ckpt50(); rg_e = rg["vllm_lora"]["expected_0.7"]; fu = out.get("followup_sampling_measured_model", {}).get("all L3 tiers cuts 1600+1800", {"expected_usd": 0.96, "cap_usd": 1.22})
    sm = lambda *xs: round(sum(xs), 2)
    out["next_round_paths_total(each launch must fit $10)"] = {
        "PATH 1: A (P-from-ckpt50) then S2 (2-way ckpt-50 vs new, n=100)": {"expected_usd": sm(e(tg), e(s2n)), "cap_usd": sm(c(tg), c(s2n))},
        "PATH 1b: A then S3 (3-way with base, n=100)": {"expected_usd": sm(e(tg), e(s3)), "cap_usd": sm(c(tg), c(s3))},
        "PATH 2: A and B (both ckpt-50 continuations), then ONE 3-way screen ckpt-50 + 2 new (no base), n=100": {"expected_usd": sm(e(tg), e(tc50), e(s3two)), "cap_usd": sm(c(tg), c(tc50), c(s3two))},
        "PATH 2b: A and B, then 4-way base + ckpt-50 + 2 new, n=100": {"expected_usd": sm(e(tg), e(tc50), e(s4)), "cap_usd": sm(c(tg), c(tc50), c(s4))},
        "PATH 3 (regenerate from ckpt-50 first): regen S1 (vLLM+LoRA, expected 0.7 factor) + follow-up forced sampling + A + S2": {
            "expected_usd": sm(rg_e["expected_usd"], e(fu), e(tg), e(s2n)), "cap_usd": sm(rg_e["cap_usd"], c(fu), c(tg), c(s2n))}}
    out["next_screen_options"] = ns; out["regen_from_ckpt50"] = rg
    out["each_extra_adapter_in_screen"] = ad_extra
    return out


def markdown(p):
    L = ["| launch | expected $ | cap $ | fits $10/run |", "|---|---|---|---|"]
    for ln in p["lines"]:
        L.append(f"| {ln['launch']} | {ln['expected_usd']:.2f} | {ln['cap_usd']:.2f} | {ln['fits_under_10_per_run']} |")
    for name, a in p["training_arms"].items():
        s = a[f"sensitivity_{SENSITIVITY_S_PER_STEP:g}_s_per_step"]
        L.append(f"| sensitivity {name} at {SENSITIVITY_S_PER_STEP:g} s/step | {s['expected_usd']:.2f} | {s['cap_usd']:.2f} | {s['cap_usd'] <= PER_RUN_LIMIT} |")
    for k, v in p["sampling_assumed"].items():
        L.append(f"| sampling {k} at ASSUMED 15k tok/s (expected only) | {v['usd']:.2f} | - | - |")
    L += ["", "| next-round option | expected $ | cap $ | fits $10/run |", "|---|---|---|---|"]
    for o in p["next_round_options"]: L.append(f"| {o['option']} | {o['expected_usd']:.2f} | {o['cap_usd']:.2f} | {o['fits_under_10_per_run']} |")
    for k, v in p["next_round_paths_total(each launch must fit $10)"].items(): L.append(f"| {k} | {v['expected_usd']:.2f} | {v['cap_usd']:.2f} | each launch fits |")
    for k, v in (p.get("followup_sampling_measured_model") or {}).items():
        if isinstance(v, dict) and "expected_usd" in v: L.append(f"| follow-up sampling {k} ({v['requests']} requests) at the measured pilot model | {v['expected_usd']:.2f} | {v['cap_usd']:.2f} | {v['fits_10_per_run']} |")
    L += ["", "| next screen (champion-relative), seeds 400120+ | expected $ | cap $ | fits $10/run |", "|---|---|---|---|"]
    for o in p["next_screen_options"]: L.append(f"| {o['option']} | {o['expected_usd']:.2f} | {o['cap_usd']:.2f} | {o['fits_under_10']} |")
    rg = p["regen_from_ckpt50"]
    L += ["", f"Regenerate truncated traces from ckpt-50: {rg['samples_needed']} L3 samples, {rg['decode_tokens']:,} decode tokens.", "| regen S1 (vLLM + LoRA) | expected $ | cap $ |", "|---|---|---|"]
    for k, v in rg["vllm_lora"].items(): L.append(f"| {k} | {v['expected_usd']:.2f} | {v['cap_usd']:.2f} |")
    L.append(f"| HF-generate fallback (screen speed) | {rg['hf_generate_fallback']['expected_usd']:.2f} | needs {rg['hf_generate_fallback']['launches_needed_for_10usd_cap']} launches |")
    L.append(f"\nPilot prefill model: {p['pilot_prefill_model']}")
    L.append(f"\nScreen chunk plan: {p['screen_100_fresh_seeds']['chunk_plan_basis']}. {p['screen_100_fresh_seeds']['note_iii']}.")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default=str(HERE / "out" / "fresh_screen_seeds_400120.json"))
    ap.add_argument("--pilot-result", default=None); ap.add_argument("--pilot-samples", default=None)
    ap.add_argument("--out", default=str(HERE / "out" / "PRICE_TABLE.json"))
    a = ap.parse_args(argv)
    import yaml
    design = json.load(open(FS_OUT / "DESIGN_NUMBERS.json")); screen_sizes = json.load(open(FS_OUT / "SCREEN_SIZES.json"))
    result = json.load(open(PIVOT / "grpo/run/result.json")); metrics = json.load(open(PIVOT / "grpo/run/grpo_metrics.json"))
    sp = Path(a.seeds)
    if not sp.is_absolute() and not sp.is_file():
        sp = HERE / "out" / sp.name
    seeds_doc = json.load(open(sp)) if sp.is_file() else None
    if seeds_doc is None:
        print(f"WARN seeds file {a.seeds} not found: screen priced on the designed 34/33/33 chunks", file=sys.stderr)
    cfgs = {n: yaml.safe_load(open(HERE / "configs" / f)) for n, f in (("P-from-base", "fs-reinforce-from-base.yaml"), ("P-from-grpo50", "fs-reinforce-from-grpo50.yaml"),
                                                                      ("combined", "fs-combined-grpo-plus-forced.yaml"), ("combined50", "fs-combined-from-grpo50.yaml"))}
    pilot = json.load(open(a.pilot_result)) if a.pilot_result else None
    psamples = [json.loads(l) for l in open(a.pilot_samples) if l.strip()] if a.pilot_samples else None
    p = build(design, screen_sizes, result, metrics, seeds_doc, cfgs, pilot, psamples)
    p["inputs"] = {"seeds": str(sp) if seeds_doc else f"MISSING {a.seeds}", "pilot_result": a.pilot_result, "pilot_samples": a.pilot_samples}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(p, indent=1))
    print(markdown(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

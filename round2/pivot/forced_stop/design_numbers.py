#!/usr/bin/env python3
"""Yield scenarios, McNemar power, and pricing for the forced-stop design and the 100-seed screen. CPU only; reads out/PREFLIGHT.json, out/cuts_manifest.json,
out/fresh_screen_seeds.json and the S1 pool. Writes out/DESIGN_NUMBERS.json.  Run: venv312/bin/python forced_stop/design_numbers.py"""
import collections, json, math, os, random, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"; REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo"))
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
import numpy as np
from scipy.stats import binom
from scipy.special import expit, logit
import pivot_items as PI, pivot_filter as PF
from transformers import AutoTokenizer
RATE, OVH = 0.001414, 100.0
P = json.load(open(OUT / "PREFLIGHT.json")); CUTS = json.load(open(OUT / "cuts_manifest.json"))["cuts"]; FS = json.load(open(OUT / "fresh_screen_seeds.json"))
N = {}

# ===== 1. when does the answer form in truncated traces? (ceiling for the forced-stop yield) =====
tok = AutoTokenizer.from_pretrained(str(PIV / "tok")); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
from scorer import compile_fn, truth_table
from ladder_score import gold_text
import re
recs = [json.loads(l) for l in open(STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")]; l3 = [r for r in recs if r["stratum"].startswith("L3")]
items = {}
for r in l3:
    if r["id"] not in items: items[r["id"]] = PI.build_item(r["seed"], r["stratum"])
FN = re.compile(r"\bf[0-7]\s+(?:AND NOT|AND|OR)\s+f[0-7]\b")
def p2(it, th):
    gt = it["gt"]
    if not all(re.search(re.escape(c) + r"(?!\d)", th) for c in gt["components"]): return False
    gtt = truth_table(compile_fn(gt["function"]))
    for m in FN.finditer(th):
        try:
            if truth_table(compile_fn(m.group(0))) == gtt: return True
        except Exception: pass
    return False
GRID = [400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2046]
trunc = [r for r in l3 if not r["finished"] and r.get("finish_reason") != "error"]
grid_hits = {g: collections.Counter() for g in GRID}; first_hit = collections.defaultdict(list)
for r in trunc:
    ids = enc(r["text"])[2:]; it = items[r["id"]]
    for g in GRID:
        hit = p2(it, tok.decode(ids[:g])); grid_hits[g][r["stratum"]] += hit; grid_hits[g]["all"] += hit
tot = collections.Counter(r["stratum"] for r in trunc); tot["all"] = len(trunc)
N["answer_formation_in_truncated_traces_P2"] = {str(g): {k: f"{grid_hits[g][k]}/{tot[k]} ({grid_hits[g][k] / tot[k]:.1%})" for k in ("all", "L3-full", "L3-mid", "L3-mini")} for g in GRID}

# ===== 2. yield scenarios =====
SCEN = {"low": (0.5, 0.01), "mid": (0.9, 0.05), "high": (0.99, 0.15)}
def yield_for(cuts, name):
    out = {}
    byitem = collections.defaultdict(list)
    for x in cuts: byitem[x["id"]].append(x)
    for s, (pp, pn) in SCEN.items():
        ps = [pp if x["proxy"][1] else pn for x in cuts]; sp = [x["prefix_second_pass"] for x in cuts]
        corr = sum(4 * p for p in ps); g1 = sum(1 - (1 - p) ** 4 for p in ps); gA = sum(1 - (1 - p) ** 4 - p ** 4 for p in ps)
        sft_strict = sum(1 - (1 - p) ** 4 for p, z in zip(ps, sp) if not z); items_cov = 0.0; capped = 0.0
        for iid, xs in byitem.items():
            pn_all = 1.0; e_rows = 0.0
            for x in xs:
                p = pp if x["proxy"][1] else pn; pn_all *= (1 - p) ** 4
                if not x["prefix_second_pass"]: e_rows += 1 - (1 - p) ** 4
            items_cov += 1 - pn_all; capped += min(2.0, e_rows)
        out[s] = {"p_correct_forced_sample(P2-true, P2-false)": [pp, pn], "expected_correct_samples": round(corr), "cuts_with_>=1_correct_(B groups non-degenerate)": round(g1), "A_groups_non_degenerate": round(gA),
                  "SFT_rows_relaxed(1 per cut)": round(g1), "SFT_rows_strict(prefix has no second pass)": round(sft_strict), "SFT_rows_strict_capped_2_per_item_(approx)": round(capped), "items_with_>=1_correct_cut": round(items_cov)}
    return {"cuts": len(cuts), "traces": len({(x["id"], x["j"]) for x in cuts}), "items": len(byitem), "P2_true_cuts": sum(x["proxy"][1] for x in cuts), "scenarios": out}
snap = [x for x in CUTS if x["sentence_snapped"]]; full = [x for x in snap if x["stratum"] == "L3-full"]
N["yield"] = {"all_L3_tiers_sentence_snapped": yield_for(snap, "snap"), "L3_full_only_sentence_snapped": yield_for(full, "full"),
              "P2_true_cuts_by_nominal_all_kept": {str(c): sum(1 for x in CUTS if x["nominal"] == c and x["proxy"][1]) for c in (1000, 1200, 1400)},
              "P2_true_traces_(any cut)": len({(x["id"], x["j"]) for x in CUTS if x["proxy"][1]}),
              "L3_full_P2_true_cuts_by_nominal": {str(c): sum(1 for x in CUTS if x["nominal"] == c and x["stratum"] == "L3-full" and x["proxy"][1]) for c in (1000, 1200, 1400)}}

# ===== 3. S1 L3-full per-item finish/success -> heterogeneity for power =====
cls = {}; per = collections.defaultdict(lambda: [0, 0, 0])
for r in l3:
    if r["stratum"] != "L3-full": continue
    c = PF.classify(items[r["id"]], r); per[r["id"]][0] += 1; per[r["id"]][1] += int(c["finished"]); per[r["id"]][2] += int(c["finished"] and c["ok"])
ni = [v for v in per.values() if v[0] == 4]
def beta_fit(counts, n=4):
    ph = np.array(counts) / n; m = ph.mean(); v = ph.var(ddof=1); noise = m * (1 - m) / n * (1)    # E[phat var] = var(p) + E[p(1-p)]/n
    vp = max(1e-4, v - noise * (1 - 1 / n) * 0 - (m * (1 - m) - 0) / n + 0)  # var(p)= var(phat) - E[p(1-p)]/n ; E[p(1-p)] = m(1-m) - var(p)  -> solve
    # exact: var(phat)=var(p)(1-1/n) + m(1-m)/n  => var(p) = (var(phat) - m(1-m)/n)/(1-1/n)
    vp = max(1e-4, (v - m * (1 - m) / n) / (1 - 1 / n)); k = m * (1 - m) / vp - 1
    return m, vp, max(0.2, k) * m, max(0.2, k) * (1 - m)
fin_m, fin_v, fa, fb = beta_fit([v[1] for v in ni]); suc_m, suc_v, sa, sb = beta_fit([v[2] for v in ni])
N["S1_L3_full_item_stats"] = {"items_with_4_samples": len(ni), "finish_mean": round(fin_m, 4), "success_mean": round(suc_m, 4), "finish_item_sd(true, de-noised)": round(math.sqrt(fin_v), 3), "success_item_sd(true)": round(math.sqrt(suc_v), 3),
                              "beta_finish": [round(fa, 3), round(fb, 3)], "beta_success": [round(sa, 3), round(sb, 3)], "temperature": 0.7, "note": "S1 was T=0.7; the screen is T=1.0 so base rates will differ; see sensitivity"}
rng = np.random.default_rng(12345)
def shift_for(a, b, target, sims=200000):
    p = rng.beta(a, b, sims); lo, hi = -6.0, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if expit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + mid).mean() < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def power(n, a, b, delta, sims=6000, one_sided=True, alpha=0.05):
    m = a / (a + b); d = shift_for(a, b, min(0.99, m + delta)); p = rng.beta(a, b, (sims, n)); q = expit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + d)
    x0 = rng.random((sims, n)) < p; x1 = rng.random((sims, n)) < q; bb = ((~x0) & x1).sum(1); cc = (x0 & (~x1)).sum(1); nd = bb + cc
    pv = np.where(nd > 0, binom.sf(bb - 1, nd, 0.5) if one_sided else np.minimum(1.0, 2 * binom.cdf(np.minimum(bb, cc), nd, 0.5)), 1.0)
    return float((pv < alpha).mean()), float(bb.mean()), float(cc.mean())
tabs = {}
for label, (a, b) in (("finish_rate(base~%.2f)" % fin_m, (fa, fb)), ("success_rate(base~%.2f)" % suc_m, (sa, sb))):
    tabs[label] = {}
    for n in (30, 50, 100, 150, 200):
        tabs[label][f"n={n}"] = {f"+{int(d * 100)}pp": {"one_sided": round(power(n, a, b, d)[0], 3), "two_sided": round(power(n, a, b, d, one_sided=False)[0], 3)} for d in (0.05, 0.10, 0.15, 0.20)}
# type-I error check and discordants at n=100
a0, b0 = fa, fb
tabs["type_I_error_n=100_finish_(delta=0)"] = {"one_sided": round(power(100, a0, b0, 0.0)[0], 3), "two_sided": round(power(100, a0, b0, 0.0, one_sided=False)[0], 3)}
pw, bm, cm = power(100, a0, b0, 0.15); tabs["n=100_finish_+15pp_mean_discordants(b: adapter-only wins, c: base-only wins)"] = [round(bm, 1), round(cm, 1)]
# minimum detectable effect (80% power, one-sided) per n
mde = {}
for label, (a, b) in (("finish", (fa, fb)), ("success", (sa, sb))):
    mde[label] = {}
    for n in (30, 50, 100, 150, 200):
        for d in np.arange(0.03, 0.40, 0.01):
            if power(n, a, b, float(d), sims=3000)[0] >= 0.8: mde[label][f"n={n}"] = f"+{int(round(d * 100))}pp"; break
        else: mde[label][f"n={n}"] = ">+39pp"
# sensitivity: base finish 0.20 / 0.45 (T=1.0 may differ)
sens = {}
for m_ in (0.20, 0.45):
    k = fa + fb; a_, b_ = m_ * k, (1 - m_) * k; sens[f"base_finish={m_}"] = {f"n={n}": {f"+{int(d * 100)}pp": round(power(n, a_, b_, d)[0], 3) for d in (0.10, 0.15)} for n in (30, 100, 150)}
N["power_mcnemar"] = {"model": "item latent p_i ~ Beta (method-of-moments from S1 L3-full per-item rates); adapter = logit-shift so the mean rises by delta; one independent sample per item per arm; exact McNemar (binomial on discordants), alpha 0.05",
                      "tables": tabs, "mde_80pct_one_sided": mde, "sensitivity_to_base_rate": sens}

# ===== 4. pricing =====
def tok_groups(cuts):
    per_trace = collections.defaultdict(list)
    for x in cuts: per_trace[(x["id"], x["j"])].append(x)
    uniq = 0; seen = set()
    for (iid, j), xs in per_trace.items():
        if iid not in seen: seen.add(iid); uniq += xs[0]["prompt_len"]
        uniq += 2 + max(x["cut"] for x in xs) + 3 * len(xs)
    return uniq, sum(x["request_prompt_len"] for x in cuts)
DEC_TOK = 40.0         # answer tokens + stop (finished L3 answers: 36 tokens)
sampling = {}
rngp = random.Random(7)
p2_full = [x for x in full if x["proxy"][1]]; other_full = [x for x in full if not x["proxy"][1]]
pilot = p2_full + rngp.sample(other_full, min(300, len(other_full)))
for name, cuts in (("full_all_tiers_snapped", snap), ("L3_full_only_snapped", full), ("pilot_(all L3-full P2-true cuts + 300 random other L3-full cuts)", pilot)):
    uniq, tot_req = tok_groups(cuts); samples = 4 * len(cuts); dec = samples * DEC_TOK
    def t(prefill_tokens, pr, dr, ovh): return ovh + prefill_tokens / pr + dec / dr
    exp_pf = 1.75 * uniq; cap_pf = 1.75 * tot_req            # sibling hit 75% (S1 measured) on top of cross-cut sharing (expected) / without cross-cut sharing (pessimistic)
    te = t(exp_pf, 15000.0, 4487.0, 188.0); tp = t(cap_pf, 4359.0, 3693.0, 325.0)
    cost = lambda s: round((s + OVH) * RATE, 3)
    sampling[name] = {"requests(n=4)": len(cuts), "samples": samples, "traces": len({(x['id'], x['j']) for x in cuts}), "prompt_tokens_sum_per_request": tot_req, "unique_prefill_tokens_best_case(full prefix sharing)": uniq,
                      "expected": {"prefill_tokens_computed": round(exp_pf), "prefill_rate_tok_s(ASSUMED; roofline for ~2B active params gives 30-40k)": 15000, "decode_tok_s(S1 actual)": 4487, "overhead_s(S1 actual 188)": 188, "seconds": round(te), "usd": cost(te)},
                      "pessimistic_completion": {"prefill_tokens_computed": round(cap_pf), "prefill_rate_tok_s(S1 observed max, demand-limited)": 4359, "decode_tok_s(S0)": 3693, "overhead_s": 325, "seconds": round(tp), "usd": cost(tp)}}
# recommended caps (timeouts): full 3000 s, pilot 600 s
sampling["recommended_timeout_cap"] = {"full": {"timeout_s": 3000, "usd": round((3000 + OVH) * RATE, 2)}, "pilot": {"timeout_s": 600, "usd": round((600 + OVH) * RATE, 2)}}
N["pricing_sampling"] = sampling
# training
train = {}
grpo_exp = 50 * 9.6 + 210; train["GRPO_arm"] = {"steps": 50, "s_per_step(actual, other worker's run: 9.6 s, 60.15 GiB)": 9.6, "fixed_s(load+tokenize+save, ASSUMED 210)": 210, "expected_s": round(grpo_exp), "expected_usd": round((grpo_exp + OVH) * RATE, 3),
                                              "timeout_cap_s": 1040, "cap_usd": round((1040 + OVH) * RATE, 3), "note": "cap = the same 1,040 s timeout the existing GRPO launch uses; forced rows are ~3.05k tokens vs ~3.7k so 9.6 s/step is conservative"}
sft = {}
for R_ in (150, 300, 600):
    for ep in (2,):
        tokens = R_ * 3050 * ep; steps = math.ceil(tokens / 65536); s_ = steps * 24.6 + 60
        sft[f"{R_}_rows_{ep}_epochs"] = {"tokens": tokens, "steps(8x8192 packs)": steps, "expected_s": round(s_), "expected_usd": round((s_ + OVH) * RATE, 3), "cap_s(timeout=1.3x)": round(s_ * 1.3), "cap_usd": round((s_ * 1.3 + OVH) * RATE, 3)}
train["SFT_arm"] = {"basis": "S2 actual 24.6 s/step on 8 x 8,192-token packs (65.5k tokens/step, 2.66k tok/s), ~60 s fixed; forced row = ~1.8k prompt + ~1.25k completion = ~3.05k tokens", "by_rows": sft}
N["pricing_training"] = train
# screen: HF generate harness
def sstep(n, L, g=1024.0): return 0.175137 + 1.903e-05 * (n / 30.0) * (L + g)
def arm_secs(plan, adapter): return sum(2048 * sstep(c["n"], c["max_len"]) for c in plan) * (1.063 if adapter else 1.0)
as_is = FS["chunk_plan_harness_as_is(MAX_BATCH=30)"]; opt = [{"n": 34, "max_len": 1794}, {"n": 33, "max_len": 1794}, {"n": 33, "max_len": 1794}]
LOAD = 60.0; scr = {"fit": "sec/step = 0.175137 + 1.903e-05*(n/30)*(L+generated); adapter pass x1.063 (E0 actual chunk 497.7 s vs fit 468.3 s); every chunk runs the full 2,048 steps (65% of T=1.0 samples truncate)", "plans": {}}
for pname, plan in (("harness_as_is_chunks_30_30_30_10", as_is), ("max_batch_34_chunks_34_33_33(n*L^2<=140e6 holds: 34*1794^2=109M)", opt)):
    d = {}
    for narm in (1, 2, 3):
        s_ = LOAD + arm_secs(plan, False) + narm * arm_secs(plan, True); tmo = s_ * 1.15
        d[f"base+{narm}_adapter(s)"] = {"expected_s": round(s_), "expected_usd": round((s_ + OVH) * RATE, 2), "timeout_s(1.15x, sized for full 2,048-token passes)": round(tmo), "cap_usd": round((tmo + OVH) * RATE, 2)}
    d["chunk_seconds_base(per chunk)"] = [round(2048 * sstep(c["n"], c["max_len"])) for c in plan]; scr["plans"][pname] = d
scr["E0_dev_set_n30_greedy_per_adapter"] = {"actual_usd": 0.776, "actual_s": 544, "cap_usd(prior worst)": 1.035, "note": "adapter only; the base row (11/30) already exists"}
scr["vLLM_alternative(UNVERIFIED)"] = {"idea": "run base and adapter through vLLM (as S1 did) instead of HF generate: 200 samples x ~1.7k tokens = 0.34M tokens, about 2-3 min at the S1 rate of ~4.5k tok/s plus ~190 s startup",
                                      "expected_usd": round((190 + 150 + OVH) * RATE, 2), "caveats": "needs vLLM LoRA support for the inkling2_loop_text attention '.linear' targets (never tested), and differs from the preregistered HF/PEFT path used for E0/E1/E2"}
N["pricing_screen"] = scr
json.dump(N, open(OUT / "DESIGN_NUMBERS.json", "w"), indent=1, default=str)
print(json.dumps(N, indent=1, default=str))

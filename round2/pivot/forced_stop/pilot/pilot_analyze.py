#!/usr/bin/env python3
"""CPU: score the forced-answer samples with the FROZEN scorer (pivot_filter.classify) and build the pilot report numbers -> out/pilot_results.json (+ out/scored_samples.jsonl).
Request text reconstruction: '<|message_model|><|content_thinking|>' + decode(thinking prefix) + '<|end_message|><|message_model|><|content_text|>' + forced answer."""
import collections, json, math, os, re, sys, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(HERE)]
import pivot_items as PI
from pivot_filter import classify
from ladder_score import wilson
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(PIV / "tok"))
OUT = HERE / "out"; D = json.load(open(HERE / "data/pilot_data.json")); MAN = {t["tid"]: t for t in json.load(open(HERE / "data/pilot_manifest.json"))["traces"]}
POP = json.load(open(HERE / "data/population_flags.json")); by = {t["tid"]: t for t in D["traces"]}
recs = [json.loads(l) for l in open(OUT / "samples.jsonl")]
def W(k, n): lo, hi = wilson(k, n) if n else (None, None); return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)] if n else None}
items = {}; pre_txt = {}
def item(r): return items.setdefault(r["id"], PI.build_item(r["seed"], r["stratum"]))
scored = []
for r in recs:
    key = (r["tid"], r["nominal"])
    if key not in pre_txt: c = next(x for x in by[r["tid"]]["cuts"] if x["nominal"] == r["nominal"]); pre_txt[key] = tok.decode(by[r["tid"]]["body_ids"][:c["cut"]])
    full = "<|message_model|><|content_thinking|>" + pre_txt[key] + "<|end_message|><|message_model|><|content_text|>" + r["text"]
    c = classify(item(r), {"text": full, "finished": r["finished"], "finish_reason": r["finish_reason"]})
    fl = next(x for x in MAN[r["tid"]]["cuts"] if x["nominal"] == r["nominal"])["flags_P1_P2_P3"]
    scored.append({"tid": r["tid"], "id": r["id"], "stratum": r["stratum"], "group": r["group"], "nominal": r["nominal"], "k": r["k"], "n_tokens": r["n_tokens"], "finish_reason": r["finish_reason"], "ok": c["ok"], "candidate": c["candidate"], "reason": c["reason"], "bucket": c.get("bucket"), "second_pass": c["second_pass"], "P": fl, "text": r["text"]})
with open(OUT / "scored_samples.jsonl", "w") as f:
    for s in scored: f.write(json.dumps({k: v for k, v in s.items()}) + "\n")
def pflag(P): return {"P1": bool(P[0]), "P2": bool(P[1]), "P3": bool(P[2])} if isinstance(P, (list, tuple)) else {"P1": bool(P.get("P1")), "P2": bool(P.get("P2")), "P3": bool(P.get("P3"))}
for s in scored: s["Pf"] = pflag(s["P"])
# group by (trace, cut)
tc = collections.defaultdict(list)
for s in scored: tc[(s["tid"], s["nominal"])].append(s)
def rate_block(keys, field="ok"):
    n_tr = len(keys); anyk = sum(1 for k in keys if any(x[field] for x in tc[k])); smp = [x[field] for k in keys for x in tc[k]]
    pt = [sum(x[field] for x in tc[k]) / len(tc[k]) for k in keys]
    return {"traces": n_tr, "any_of_4": W(anyk, n_tr), "per_sample": W(sum(smp), len(smp)), "mean_per_trace_p": round(statistics.mean(pt), 4) if pt else None, "all_4": W(sum(1 for k in keys if all(x[field] for x in tc[k])), n_tr)}
CUTS = [1800, 1600, 1400, 1200, 1000]; TIERS = ["L3-full", "L3-mid", "L3-mini"]
res = {"n_samples": len(scored), "n_trace_cuts": len(tc), "n_traces": len({k[0] for k in tc}), "finish_reasons": collections.Counter(s["finish_reason"] for s in scored)}
def sel(tier=None, cut=None, group=None, p2=None):
    out = []
    for k, xs in tc.items():
        x = xs[0]
        if tier and x["stratum"] != tier: continue
        if cut and k[1] != cut: continue
        if group and x["group"] != group: continue
        if p2 is not None and x["Pf"]["P2"] != p2: continue
        out.append(k)
    return out
res["rescue_by_tier_cut"] = {f"{t}|{c}": rate_block(sel(t, c)) for t in TIERS for c in CUTS if sel(t, c)}
res["rescue_by_tier_cut_design_only"] = {f"{t}|{c}": rate_block(sel(t, c, "design")) for t in TIERS for c in CUTS if sel(t, c, "design")}
res["rescue_by_tier_cut_P2status"] = {f"{t}|{c}|P2={p}": rate_block(sel(t, c, None, p)) for t in TIERS for c in CUTS for p in (False, True) if sel(t, c, None, p)}
res["rescue_all_tiers_by_cut_P2status"] = {f"{c}|P2={p}": rate_block(sel(None, c, None, p)) for c in CUTS for p in (False, True)}
res["rescue_all_tiers_by_cut"] = {str(c): rate_block(sel(None, c)) for c in CUTS}
res["strict_candidate_by_cut_P2status"] = {f"{c}|P2={p}": rate_block(sel(None, c, None, p), "candidate") for c in CUTS for p in (False, True)}
res["strict_candidate_by_tier_cut"] = {f"{t}|{c}": rate_block(sel(t, c), "candidate") for t in TIERS for c in CUTS if sel(t, c)}
# reasons among not-ok samples (what do P2-false forced answers look like)
rs = collections.defaultdict(collections.Counter)
for s in scored: rs[f"P2={s['Pf']['P2']}"][s["reason"]] += 1
res["reasons_by_P2"] = {k: dict(v) for k, v in rs.items()}
bk = collections.defaultdict(collections.Counter)
for s in scored: bk[f"P2={s['Pf']['P2']}"][str(s["bucket"])] += 1
res["scorer_bucket_by_P2"] = {k: dict(v) for k, v in bk.items()}
res["n_tokens_forced_answer"] = {"median": statistics.median(s["n_tokens"] for s in scored), "max": max(s["n_tokens"] for s in scored), "hit_64_cap": sum(1 for s in scored if s["finish_reason"] == "length")}
# P-flags: fraction of traces whose prefix already contained the answer: sampled traces and the full 1,504-trace population
res["prefix_has_answer_sampled"] = {f"{t}|{c}": {p: W(sum(1 for k in sel(t, c) if tc[k][0]["Pf"][p]), len(sel(t, c))) for p in ("P1", "P2", "P3")} for t in TIERS for c in CUTS if sel(t, c)}
res["prefix_has_answer_sampled_design_L3full"] = {str(c): {p: W(sum(1 for k in sel("L3-full", c, "design") if tc[k][0]["Pf"][p]), len(sel("L3-full", c, "design"))) for p in ("P1", "P2", "P3")} for c in CUTS}
pop = collections.defaultdict(lambda: collections.Counter())
for t in POP:
    for c, v in t["cuts"].items():
        P = pflag(v["P"]); pop[(t["stratum"], int(c))]["n"] += 1
        for p in ("P1", "P2", "P3"): pop[(t["stratum"], int(c))][p] += P[p]
        pop[("ALL", int(c))]["n"] += 1
        for p in ("P1", "P2", "P3"): pop[("ALL", int(c))][p] += P[p]
res["prefix_has_answer_population_truncated_L3"] = {f"{t}|{c}": {p: W(v[p], v["n"]) for p in ("P1", "P2", "P3")} for (t, c), v in sorted(pop.items()) if c in CUTS}
# population-weighted rescue (post-stratified on P2 using the population P2 share per tier/cut; approximate, assumes same rescue rate within a P2 stratum for pilot and population)
pw = {}
for t in TIERS:
    for c in CUTS:
        n = pop[(t, c)]["n"]
        if not n: continue
        sh = pop[(t, c)]["P2"] / n; r_t = rate_block(sel(t, c, None, True)); r_f = rate_block(sel(t, c, None, False))
        if r_t["traces"] == 0 or r_f["traces"] == 0: continue
        for m in ("any_of_4", "per_sample"):
            pw.setdefault(f"{t}|{c}", {})[m] = round(sh * r_t[m]["rate"] + (1 - sh) * r_f[m]["rate"], 4)
        pw[f"{t}|{c}"]["pop_P2_share"] = round(sh, 4)
res["population_weighted_rescue"] = pw
# strata sizes + per-trace mean over cuts for design L3-full (P2-flipping: does the prefix at 1,600 rescue at 1,800?)
json.dump(res, open(OUT / "pilot_results.json", "w"), indent=1, default=lambda o: dict(o))
def line(k, b): return f"{k:28s} traces {b['traces']:4d}  any4 {b['any_of_4']['rate']:.3f} {b['any_of_4']['wilson95']}  per-sample {b['per_sample']['rate']:.3f} {b['per_sample']['wilson95']}"
for k, b in res["rescue_by_tier_cut"].items(): print(line(k, b))
print(); [print(line(k, b)) for k, b in res["rescue_all_tiers_by_cut_P2status"].items()]
print(); [print(line(k, b)) for k, b in res["strict_candidate_by_cut_P2status"].items()]
print(res["reasons_by_P2"], res["scorer_bucket_by_P2"], res["n_tokens_forced_answer"], res["finish_reasons"])
# ---- extra: stratify by P1 (both gold components named in prefix) ----
def sel1(cut, p1):
    return [k for k, xs in tc.items() if k[1] == cut and xs[0]["Pf"]["P1"] == p1 and not xs[0]["Pf"]["P2"]]
res["rescue_P2false_by_P1"] = {f"{c}|P1={p}": rate_block(sel1(c, p)) for c in CUTS for p in (False, True) if sel1(c, p)}
res["rescue_P2false_by_P1_strict"] = {f"{c}|P1={p}": rate_block(sel1(c, p), "candidate") for c in CUTS for p in (False, True) if sel1(c, p)}
json.dump(res, open(OUT / "pilot_results.json", "w"), indent=1, default=lambda o: dict(o))
print(); [print(line(k, b)) for k, b in res["rescue_P2false_by_P1"].items()]
print(json.dumps(res["population_weighted_rescue"], indent=0)[:1800])
print({k: v for k, v in res["prefix_has_answer_population_truncated_L3"].items() if k.startswith("ALL")})
print({k: {p: v[p]["rate"] for p in v} for k, v in res["prefix_has_answer_sampled_design_L3full"].items()})

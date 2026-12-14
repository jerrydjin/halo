#!/usr/bin/env python3
"""FULL dev60 verdict for arm (a) (prereg section 4, items 1-3; CPU, $0). dev60 = 20000-20029 + 20060-20089, one sample per seed.
  base, ckpt-50 on 20000-20029: the e6371479 records (round2/fullcap/cap2048_20261208, arms base / trained)
  base, ckpt-50 on 20060-20089: the dev30new run (arms base / trained)
  SFT on all 60:               the sftdev60 run (arm trained, two blocks)
Every record is re-scored with eval_metrics.score_records. Dev winner iff ALL of
  1 strict beat  success(SFT) > success(base) and > success(ckpt-50);  2 minimum  success(SFT) >= 8/60;
  3 collapse guard  finish(SFT) >= finish(base) - 6  and  malformed(SFT) <= max(malformed(base), malformed(ckpt-50)).
finish = bucket != truncated (round2/fullcap/summarize_fullcap.py). Reported, not gating: per-block numbers, buckets, paired exact McNemar
(two-sided), probing rate (>= 1 per-input read_activations call; any per-input call), fn_ok given comps_ok, evidence-determined rate
(round2/fullswing/evidence_check.py). Writes DEV60_VERDICT.json and DEV60_VERDICT.md to --out-dir.
Usage: python3 round2/fullswing/summarize_dev60.py --dev30new DIR --sftdev60 DIR [--e6371479 DIR] [--out-dir DIR]"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO / "competition" / "interp_env", REPO / "round2" / "fullcap", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from eval_metrics import score_records, wilson   # noqa: E402
from summarize_fullcap import mcnemar             # noqa: E402
from toy import make_target                       # noqa: E402
import evidence_check as EC                       # noqa: E402
from build_sft_data import per_input_reads, per_input_calls   # noqa: E402

DEV_BLOCKS = {"20000-20029": range(20000, 20030), "20060-20089": range(20060, 20090)}
DEV60 = sorted(s for r in DEV_BLOCKS.values() for s in r)
ARMS = ("base", "ckpt50", "sft")
MIN_SUCCESS = 8
FINISH_SLACK = 6
E6371479 = REPO / "round2" / "fullcap" / "cap2048_20261208"


# ---------------------------------------------------------------- the rule (pure)
def pick_rule(success, finish, malformed, n=60):
    """success / finish / malformed: {arm: count on dev60} for arms base, ckpt50, sft. -> per-item verdicts and `dev_winner`."""
    s, f, m = success, finish, malformed
    items = {
        "1_strict_beat": s["sft"] > s["base"] and s["sft"] > s["ckpt50"],
        "2_minimum": s["sft"] >= MIN_SUCCESS,
        "3a_finish_guard": f["sft"] >= f["base"] - FINISH_SLACK,
        "3b_malformed_guard": m["sft"] <= max(m["base"], m["ckpt50"]),
    }
    return {"n": n, "items": items, "dev_winner": all(items.values()),
            "thresholds": {"min_success": MIN_SUCCESS, "finish_floor": f["base"] - FINISH_SLACK, "malformed_ceiling": max(m["base"], m["ckpt50"])}}


# ---------------------------------------------------------------- loading
def load_arm(run_dir, arm_dir):
    """Every records.json under run_dir whose path holds the directory `arm_dir` (eval_interp writes <out>/<arm>/repeat0/records.json;
    the e6371479 copy has <run>/<arm>/records.json). -> {seed: record}; a seed seen twice raises."""
    out = {}
    for p in sorted(Path(run_dir).rglob("records.json")):
        if arm_dir not in p.relative_to(run_dir).parts[:-1]:
            continue
        for r in json.loads(p.read_text()):
            if r["seed"] in out:
                raise ValueError(f"seed {r['seed']} appears twice under {run_dir} ({arm_dir})")
            out[r["seed"]] = r
    return out


def assemble(e6371479, dev30new, sftdev60):
    old_b, old_c = load_arm(e6371479, "base"), load_arm(e6371479, "trained")
    new_b, new_c = load_arm(dev30new, "base"), load_arm(dev30new, "trained")
    sft = load_arm(sftdev60, "trained")
    pick = lambda d, seeds: {s: d[s] for s in seeds if s in d}   # noqa: E731
    arms = {"base": {**pick(old_b, DEV_BLOCKS["20000-20029"]), **pick(new_b, DEV_BLOCKS["20060-20089"])},
            "ckpt50": {**pick(old_c, DEV_BLOCKS["20000-20029"]), **pick(new_c, DEV_BLOCKS["20060-20089"])},
            "sft": pick(sft, DEV60)}
    for a, d in arms.items():
        miss = [s for s in DEV60 if s not in d]
        if miss:
            raise ValueError(f"arm {a}: {len(miss)} dev60 seeds missing, e.g. {miss[:5]}")
    return arms


# ---------------------------------------------------------------- per-episode facts
def episode_facts(rec):
    rows, bks = score_records([rec])
    row, bucket = rows[0], bks[0]
    target, gt = make_target(rec["seed"])
    on, sep, l1, l2 = EC.gold_onoff(target, gt)
    obs = sorted(EC.observed(rec["msgs"], l1, l2, sep))
    cons = [tt for tt in EC.FB.GATE_TTS if all(tt[i] == bool(on[i]) for i in obs)]
    return {"seed": rec["seed"], "bucket": bucket, "success": bucket == "success", "finish": bucket != "truncated", "malformed": bucket == "malformed",
            "comps_ok": bool(row.get("comps_ok")), "fn_ok": bool(row.get("fn_ok")), "probe_read": bool(per_input_reads(rec)),
            "probe_any": bool(per_input_calls(rec)), "evidence_determined": len(cons) == 1}


def arm_stats(facts):
    n = len(facts); k = lambda key: sum(x[key] for x in facts)   # noqa: E731
    co = [x for x in facts if x["comps_ok"]]
    s = k("success")
    return {"n": n, "success": s, "success_wilson95": [round(v, 4) for v in wilson(s, n)], "finish": k("finish"), "malformed": k("malformed"),
            "buckets": dict(sorted(Counter(x["bucket"] for x in facts).items())), "probing_read_activations": k("probe_read"),
            "probing_any_per_input": k("probe_any"), "comps_ok": len(co), "fn_ok_given_comps_ok": sum(x["fn_ok"] for x in co),
            "evidence_determined": k("evidence_determined")}


def paired(fa, fb, key):
    b = sum(1 for x, y in zip(fa, fb) if x[key] and not y[key]); c = sum(1 for x, y in zip(fa, fb) if y[key] and not x[key])
    return {"first_only": b, "second_only": c, "p_exact_two_sided": round(mcnemar(b, c), 6)}


def summarize(e6371479, dev30new, sftdev60):
    arms = assemble(e6371479, dev30new, sftdev60)
    facts = {a: [episode_facts(arms[a][s]) for s in DEV60] for a in ARMS}
    out = {"dev60_seeds": [DEV60[0], DEV60[29], DEV60[30], DEV60[-1]], "sources": {"e6371479": str(e6371479), "dev30new": str(dev30new),
           "sftdev60": str(sftdev60)}, "dev60": {a: arm_stats(facts[a]) for a in ARMS}, "per_block": {}}
    for name, rng in DEV_BLOCKS.items():
        out["per_block"][name] = {a: arm_stats([f for f in facts[a] if f["seed"] in rng]) for a in ARMS}
    out["mcnemar_report_only"] = {f"sft_vs_{o}": {k: paired(facts["sft"], facts[o], k) for k in ("success", "finish")} for o in ("base", "ckpt50")}
    d = out["dev60"]
    out["rule"] = pick_rule({a: d[a]["success"] for a in ARMS}, {a: d[a]["finish"] for a in ARMS}, {a: d[a]["malformed"] for a in ARMS})
    out["verdict"] = "DEV WINNER: run the L3 dev60 guard (item 4), then the screen" if out["rule"]["dev_winner"] else "STOP arm (a): no screen"
    return out


def markdown(v):
    L = ["# FULL dev60 verdict, arm (a) scripted-expert SFT from ckpt-50", "",
         f"Rule (prereg section 4, items 1-3): **{v['verdict']}**", "",
         "| item | holds |", "|---|---|"] + [f"| {k} | {'yes' if ok else 'no'} |" for k, ok in v["rule"]["items"].items()] + [
        "", f"Thresholds: {json.dumps(v['rule']['thresholds'])}", "",
        "| arm | block | success | finish | malformed | probing (read / any per-input) | fn_ok given comps_ok | evidence-determined | buckets |",
        "|---|---|---|---|---|---|---|---|---|"]
    rows = [("dev60", v["dev60"])] + list(v["per_block"].items())
    for a in ARMS:
        for name, st in rows:
            x = st[a]
            L.append(f"| {a} | {name} | {x['success']}/{x['n']} | {x['finish']}/{x['n']} | {x['malformed']} | {x['probing_read_activations']} / "
                     f"{x['probing_any_per_input']} | {x['fn_ok_given_comps_ok']}/{x['comps_ok']} | {x['evidence_determined']} | {json.dumps(x['buckets'])} |")
    L += ["", "Paired exact McNemar, two-sided (report only):", ""]
    for k, d in v["mcnemar_report_only"].items():
        L.append(f"- {k}: " + "; ".join(f"{m} sft-only {r['first_only']} / other-only {r['second_only']}, p = {r['p_exact_two_sided']}" for m, r in d.items()))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e6371479", default=str(E6371479)); ap.add_argument("--dev30new", required=True); ap.add_argument("--sftdev60", required=True)
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    v = summarize(Path(a.e6371479), Path(a.dev30new), Path(a.sftdev60))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "DEV60_VERDICT.json").write_text(json.dumps(v, indent=1)); (out / "DEV60_VERDICT.md").write_text(markdown(v))
    print(markdown(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

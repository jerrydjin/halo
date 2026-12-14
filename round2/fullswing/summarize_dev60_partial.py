#!/usr/bin/env python3
"""Partial dev60 verdict (CPU, $0): the sftdev60 launch ap-JI6TkHLMMpc9ZowF9RpB9K finished block 20000-20029 only and was stopped by hand
before block 20060-20089 (it could not finish before its guard trip: block0 took 1,931 s of the 3,147 s budget). Applies the preregistered
rule to the best case for SFT on the missing half. Same per-episode facts as summarize_dev60.py (re-scored with eval_metrics)."""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_dev60 as S

def main():
    run = HERE / "runs" / "sftdev60_1796736246"
    seeds = list(S.DEV_BLOCKS["20000-20029"])
    arms = {"base": S.load_arm(S.E6371479, "base"), "ckpt50": S.load_arm(S.E6371479, "trained"), "sft": S.load_arm(run, "trained")}
    out = {}
    for a, d in arms.items():
        F = [S.episode_facts(d[s]) for s in seeds]
        co = [x for x in F if x["comps_ok"]]
        out[a] = {"n": len(F), "success": sum(x["success"] for x in F), "finish": sum(x["finish"] for x in F),
                  "malformed": sum(x["malformed"] for x in F), "comps_ok": len(co), "fn_ok_given_comps_ok": sum(x["fn_ok"] for x in co),
                  "probe_read": sum(x["probe_read"] for x in F), "probe_any": sum(x["probe_any"] for x in F),
                  "evidence_determined": sum(x["evidence_determined"] for x in F), "buckets": dict(Counter(x["bucket"] for x in F))}
    # dev30new (20060-20089) base 3/30, ckpt-50 2/30 (ap-CAAeyapSabniSdssEk3Jmj); SFT best case on that half = 30/30
    s_base, s_c50 = out["base"]["success"] + 3, out["ckpt50"]["success"] + 2
    best = out["sft"]["success"] + 30
    out["rule"] = {"base_dev60": s_base, "ckpt50_dev60": s_c50, "sft_block0": out["sft"]["success"],
                   "sft_needs_on_20060_20089": max(S.MIN_SUCCESS, max(s_base, s_c50) + 1) - out["sft"]["success"],
                   "sft_best_case_dev60": best, "mathematically_possible": best > max(s_base, s_c50) and best >= S.MIN_SUCCESS}
    print(json.dumps(out, indent=1))
    (HERE / "DEV60_PARTIAL.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()

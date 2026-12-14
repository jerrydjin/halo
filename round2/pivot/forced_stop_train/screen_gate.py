#!/usr/bin/env python3
"""Preregistered gate scorer for the forced-stop round (PREREG_FORCED_STOP_ROUND.md). CPU, $0, no network.
Reuses the frozen screen scorer (screen100/analyze_screen.py -> pivot_stage_eval.score_pass, the ladder scorer) so finish / success / correct-when-finished (cwf = success / finish)
are computed exactly as in SCREEN100_REPORT.md, then applies the prereg decision rule:
  PRIMARY  = success(new) > success(ckpt-50) by one-sided exact McNemar at alpha/m (m = number of new adapters screened)   AND   cwf(new) = success/finish >= 0.76 (point estimate; Wilson CI printed)
  SECONDARY (reported, never gating) = finish new vs ckpt-50; success and finish of ckpt-50 and of new vs base (only if a base arm was run on the same seeds); cwf of every arm.
records: JSON {arm_name: {item_id: {"text","n_tokens","finished"}}}; several --records files (the two 100-seed launches) are merged per arm and must cover disjoint ids.
Usage: screen_gate.py --seeds SEEDS.json [--launch-key launches] --records r1.json [r2.json] --new NAME [--new NAME2] --champion ckpt50 [--base base] [--m 1] [--alpha 0.05] [--out gate.json]
       screen_gate.py --selftest      (re-scores the finished 400000-400099 screen: reproduces 46/35 vs 29/24, McNemar p 0.0023 / 0.0433, cwf 35/46)"""
import argparse, importlib.util, json, math, sys
from math import comb
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIV = HERE.parent
CWF_THRESHOLD = 0.76


def load_analyze():
    spec = importlib.util.spec_from_file_location("analyze_screen", PIV / "screen100" / "analyze_screen.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def one_sided_exact(b_champion_only, c_new_only):
    """H1: new better. P(X >= c | n = b + c, p = .5)."""
    n = b_champion_only + c_new_only
    return 1.0 if n == 0 else sum(comb(n, i) for i in range(c_new_only, n + 1)) / 2 ** n


def items_from_seeds(path, launch_key=None):
    sys.path[:0] = [str(PIV / "modal"), "/workspace/halo-staging/ladder", "/workspace/halo-staging/interp", "/workspace/halo-staging/eval", "/workspace/halo-staging/round2",
                    "/workspace/halo-staging/round2/pivot", "/workspace/halo-staging/round2/pivot/modal", "/workspace/halo-staging/scripts"]
    import build_ladder as bl
    d = json.load(open(path)); seeds = d["seeds"]
    its = []
    for s in seeds:
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


def pair(A, items, rec, new, ref):
    o = A.analyze(items, {"adapter": rec[new], "base": rec[ref]}); o.pop("rows", None)
    sc, fi = o["paired_success"], o["paired_finish"]
    return {"new": new, "ref": ref, "arms": {new: o["arms"]["adapter"], ref: o["arms"]["base"]},
            "success": {**sc, "one_sided_exact_p_new_better": round(one_sided_exact(sc["base_only_b"], sc["adapter_only_c"]), 6)},
            "finish": {**fi, "one_sided_exact_p_new_better": round(one_sided_exact(fi["base_only_b"], fi["adapter_only_c"]), 6)}}


def gate(items, rec, new_arms, champion, base=None, m=1, alpha=0.05):
    A = load_analyze(); a_adj = alpha / m; res = {"n": len(items), "alpha_one_sided": alpha, "m_new_adapters": m, "alpha_adjusted": a_adj, "cwf_threshold": CWF_THRESHOLD, "arms": {}, "gates": {}}
    for new in new_arms:
        pc = pair(A, items, rec, new, champion); cw = pc["arms"][new]["cwf_rate"]
        ok_p = pc["success"]["one_sided_exact_p_new_better"] <= a_adj and pc["success"]["adapter_only_c"] > pc["success"]["base_only_b"]
        ok_c = cw is not None and pc["arms"][new]["correct_when_finished"][0] >= math.ceil(CWF_THRESHOLD * pc["arms"][new]["correct_when_finished"][1] - 1e-12)
        g = {"vs_champion": pc, "primary_success_test_pass": ok_p, "cwf": cw, "cwf_counts": pc["arms"][new]["correct_when_finished"], "cwf_wilson95": pc["arms"][new]["cwf_wilson95"],
             "cwf_gate_pass": ok_c, "PRIMARY_GATE_PASS": bool(ok_p and ok_c), "champion_cwf": pc["arms"][champion]["cwf_rate"]}
        if base:
            g["vs_base"] = pair(A, items, rec, new, base)
        res["gates"][new] = g
    if base:
        res["champion_vs_base"] = pair(A, items, rec, champion, base)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--seeds"); ap.add_argument("--records", nargs="+")
    ap.add_argument("--new", action="append"); ap.add_argument("--champion", default="ckpt50"); ap.add_argument("--base"); ap.add_argument("--m", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--out"); a = ap.parse_args(argv)
    if a.selftest:
        rec = json.load(open(PIV / "screen100/out/records.json")); rec = {"new": rec["adapter"], "champion_stand_in": rec["base"]}   # ckpt-50 as 'new', base as the reference
        items = items_from_seeds(PIV / "screen100/screen_seeds.json")
        r = gate(items, rec, ["new"], "champion_stand_in", m=1)
        g = r["gates"]["new"]; sc = g["vs_champion"]["success"]; fi = g["vs_champion"]["finish"]
        assert (sc["adapter_only_c"], sc["base_only_b"]) == (18, 7) and (fi["adapter_only_c"], fi["base_only_b"]) == (23, 6), (sc, fi)
        assert abs(sc["mcnemar_exact_p_two_sided"] - 0.0433) < 1e-3 and abs(fi["mcnemar_exact_p_two_sided"] - 0.0023) < 1e-3
        assert g["cwf_counts"] == [35, 46] and abs(sc["one_sided_exact_p_new_better"] - sc["mcnemar_exact_p_two_sided"] / 2) < 1e-4
        print(json.dumps({"selftest": "OK", "cwf": g["cwf"], "cwf_counts": g["cwf_counts"], "cwf_wilson95": g["cwf_wilson95"], "success_one_sided_p": sc["one_sided_exact_p_new_better"],
                          "success_two_sided_p": sc["mcnemar_exact_p_two_sided"], "finish_two_sided_p": fi["mcnemar_exact_p_two_sided"], "primary_gate_if_this_were_the_new_arm": g["PRIMARY_GATE_PASS"]}, indent=1))
        return 0
    assert a.seeds and a.records and a.new, "need --seeds, --records, --new"
    merged = {}
    for p in a.records:
        for arm, d in json.load(open(p)).items():
            assert not (set(merged.get(arm, {})) & set(d)), f"records overlap for arm {arm}"; merged.setdefault(arm, {}).update(d)
    items = items_from_seeds(a.seeds)
    for arm in a.new + [a.champion] + ([a.base] if a.base else []):
        assert set(merged[arm]) >= {i["id"] for i in items}, f"arm {arm} missing items: {len(set(i['id'] for i in items) - set(merged[arm]))}"
    r = gate(items, merged, a.new, a.champion, a.base, a.m or len(a.new), a.alpha)
    if a.out: Path(a.out).write_text(json.dumps(r, indent=1))
    for new, g in r["gates"].items():
        sc = g["vs_champion"]["success"]
        print(f"{new}: success {g['vs_champion']['arms'][new]['success']}/{r['n']} vs {a.champion} {g['vs_champion']['arms'][a.champion]['success']}/{r['n']}  one-sided p={sc['one_sided_exact_p_new_better']} (alpha {r['alpha_adjusted']}) -> {g['primary_success_test_pass']}; "
              f"cwf {g['cwf_counts'][0]}/{g['cwf_counts'][1]}={g['cwf']} (>= {CWF_THRESHOLD}) -> {g['cwf_gate_pass']};  PRIMARY GATE {'PASS' if g['PRIMARY_GATE_PASS'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

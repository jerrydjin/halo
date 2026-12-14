#!/usr/bin/env python3
"""FULL dev60 verdict for arm (b), DAgger-1 from ckpt-50 (PREREG_FULLSWING_DAGGER_20261208T1430Z.md section 4; CPU, $0).
dev60 = 20000-20029 + 20060-20089. base / ckpt-50 come from the committed records (round2/fullcap/cap2048_20261208 for 20000-20029,
round2/fullswing/runs/dev30new_1796732469 for 20060-20089); arm "dagger" from the dagdev60 run. Every record is re-scored with eval_metrics
(per-episode facts of summarize_dev60). A dagger seed without a record counts as not success, not finished, comps wrong. Writes
DAGGER_DEV60_VERDICT.json and DAGGER_DEV60_VERDICT.md. Usage: python3 round2/fullswing/summarize_dagger_dev60.py --dagdev60 DIR [--out-dir DIR]"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import summarize_dev60 as SD   # noqa: E402

DEV_BLOCKS, DEV60 = SD.DEV_BLOCKS, SD.DEV60
DEV30NEW = HERE / "runs" / "dev30new_1796732469"
ARMS = ("base", "ckpt50", "dagger")
# What differs between arms judged by this rule: the trained arm's name, the run it is read from, and the report's wording.
DAGGER_PROFILE = {"arm": "dagger", "run_key": "dagdev60", "title": "arm (b) DAgger-1 from ckpt-50", "stop": "STOP arm (b): no L3 guard, no screen"}
# Prereg section 4 table (re-scored with eval_metrics); the summarizer refuses baselines that do not reproduce it.
PREREG_BASELINES = {
    "base": {"success": 4, "finish": 54, "malformed": 0, "comps_ok": 31, "fn_ok_given_comps_ok": 4,
             "probing_read_activations": 14, "probing_any_per_input": 19},
    "ckpt50": {"success": 3, "finish": 56, "malformed": 1, "comps_ok": 31, "fn_ok_given_comps_ok": 3,
               "probing_read_activations": 15, "probing_any_per_input": 19},
}
MIN_SUCCESS = 8
FINISH_FLOOR = 48        # base 54 - 6
MALFORMED_CEILING = 1    # max(base 0, ckpt-50 1)
COMPS_FLOOR = 25         # 31 - 6
MISSING_BUCKET = "missing"
# Prereg amendment 2: 3d floor = 0.5 x CWF(ckpt-50 dev60) = 0.5 x 3/56; 3e floor = ckpt-50 dev60 success.
CWF_FLOOR_PREREG = 0.026786


# ---------------------------------------------------------------- the rule (pure)
def cwf(success, finish):
    """Completion-while-finished = success / finished; None when nothing finished."""
    return success / finish if finish else None


def cwf_floor(ckpt50_success, ckpt50_finish):
    """Amendment 2 item 3d floor, 0.5 x CWF(ckpt-50); raises when ckpt-50 finished nothing."""
    if not ckpt50_finish:
        raise ValueError("ckpt-50 finished 0 dev60 episodes: CWF floor undefined")
    return 0.5 * ckpt50_success / ckpt50_finish


def verify_cwf_floor(floor):
    """Raise when the data-derived 3d floor differs from the prereg amendment 2 literal (6 decimals)."""
    if not math.isclose(floor, CWF_FLOOR_PREREG, rel_tol=0, abs_tol=5e-7):
        raise ValueError(f"CWF floor from baselines is {floor:.6f}, prereg amendment 2 says {CWF_FLOOR_PREREG}")


def pick_rule(dagger, base_success=PREREG_BASELINES["base"]["success"], ckpt50_success=PREREG_BASELINES["ckpt50"]["success"],
              ckpt50_finish=PREREG_BASELINES["ckpt50"]["finish"]):
    """dagger: dev60 counts {success, finish, malformed, comps_ok}. -> per-item verdicts and `dev_winner` (all items hold).
    Item 3d compares exact fractions (success / finish >= ckpt50_success / (2 ckpt50_finish)) so the edge is not a float artefact."""
    floor = cwf_floor(ckpt50_success, ckpt50_finish)
    items = {
        "1_strict_beat": dagger["success"] > base_success and dagger["success"] > ckpt50_success,
        "2_minimum": dagger["success"] >= MIN_SUCCESS,
        "3a_finish_guard": dagger["finish"] >= FINISH_FLOOR,
        "3b_malformed_guard": dagger["malformed"] <= MALFORMED_CEILING,
        "3c_components_guard": dagger["comps_ok"] >= COMPS_FLOOR,
        "3d_cwf_floor": dagger["finish"] > 0 and 2 * ckpt50_finish * dagger["success"] >= ckpt50_success * dagger["finish"],
        "3e_success_floor": dagger["success"] >= ckpt50_success,
    }
    return {"n": len(DEV60), "items": items, "dev_winner": all(items.values()),
            "thresholds": {"beat_base": base_success, "beat_ckpt50": ckpt50_success, "min_success": MIN_SUCCESS,
                           "finish_floor": FINISH_FLOOR, "malformed_ceiling": MALFORMED_CEILING, "comps_floor": COMPS_FLOOR,
                           "cwf_floor": round(floor, 6), "success_floor": ckpt50_success}}


# ---------------------------------------------------------------- loading
def missing_facts(seed):
    return {"seed": seed, "bucket": MISSING_BUCKET, "success": False, "finish": False, "malformed": False, "comps_ok": False,
            "fn_ok": False, "probe_read": False, "probe_any": False, "evidence_determined": False, "calls_used": None}


def facts_of(rec):
    return {**SD.episode_facts(rec), "calls_used": rec["calls_used"]}


def assemble(e6371479, dev30new, dagdev60, arm="dagger", run_key="dagdev60"):
    """-> {arm: [facts per dev60 seed]}. Baselines must cover dev60 (raise); missing seeds of the trained arm get missing_facts."""
    old_b, old_c = SD.load_arm(e6371479, "base"), SD.load_arm(e6371479, "trained")
    new_b, new_c = SD.load_arm(dev30new, "base"), SD.load_arm(dev30new, "trained")
    blk0, blk1 = DEV_BLOCKS["20000-20029"], DEV_BLOCKS["20060-20089"]
    base = {**{s: old_b[s] for s in blk0 if s in old_b}, **{s: new_b[s] for s in blk1 if s in new_b}}
    ckpt = {**{s: old_c[s] for s in blk0 if s in old_c}, **{s: new_c[s] for s in blk1 if s in new_c}}
    for a, d in (("base", base), ("ckpt50", ckpt)):
        miss = [s for s in DEV60 if s not in d]
        if miss:
            raise ValueError(f"baseline {a}: {len(miss)} dev60 seeds missing, e.g. {miss[:5]}")
    if not Path(dagdev60).is_dir():
        raise FileNotFoundError(f"--{run_key} {dagdev60} is not a directory")
    dag = SD.load_arm(dagdev60, "trained")
    return {"base": [facts_of(base[s]) for s in DEV60], "ckpt50": [facts_of(ckpt[s]) for s in DEV60],
            arm: [facts_of(dag[s]) if s in dag else missing_facts(s) for s in DEV60]}


# ---------------------------------------------------------------- stats
def arm_stats(facts):
    st = SD.arm_stats(facts)
    calls = sorted(x["calls_used"] for x in facts if x["calls_used"] is not None)
    st["cwf"] = cwf(st["success"], st["finish"])
    st["missing"] = sum(x["bucket"] == MISSING_BUCKET for x in facts)
    st["calls_used_median"] = statistics.median(calls) if calls else None
    st["calls_used_dist"] = {str(k): v for k, v in sorted(Counter(calls).items())}
    return st


def verify_baselines(dev60):
    """Raise when the re-scored baselines differ from the prereg section 4 table."""
    for arm, want in PREREG_BASELINES.items():
        got = {k: dev60[arm][k] for k in want}
        if got != want:
            raise ValueError(f"baseline {arm} re-scores to {got}, prereg table says {want}")


def arms_of(profile):
    return ("base", "ckpt50", profile["arm"])


def summarize_with_facts(e6371479, dev30new, dagdev60, profile=DAGGER_PROFILE):
    """-> (verdict, {arm: [facts per dev60 seed]})."""
    arm, arms = profile["arm"], arms_of(profile)
    facts = assemble(e6371479, dev30new, dagdev60, arm, profile["run_key"])
    out = {"dev60_seeds": [DEV60[0], DEV60[29], DEV60[30], DEV60[-1]],
           "sources": {"e6371479": str(e6371479), "dev30new": str(dev30new), profile["run_key"]: str(dagdev60)},
           "dev60": {a: arm_stats(facts[a]) for a in arms}, "per_block": {}}
    verify_baselines(out["dev60"])
    for name, rng in DEV_BLOCKS.items():
        out["per_block"][name] = {a: arm_stats([f for f in facts[a] if f["seed"] in rng]) for a in arms}
    out["mcnemar_report_only"] = {f"{arm}_vs_{o}": {k: SD.paired(facts[arm], facts[o], k) for k in ("success", "finish", "comps_ok")}
                                  for o in ("base", "ckpt50")}
    ck = out["dev60"]["ckpt50"]
    verify_cwf_floor(cwf_floor(ck["success"], ck["finish"]))
    out["rule"] = pick_rule(out["dev60"][arm], out["dev60"]["base"]["success"], ck["success"], ck["finish"])
    out["verdict"] = ("DEV WINNER: stop and report; L3@2048 guard and fresh-seed screen only after budget is confirmed"
                      if out["rule"]["dev_winner"] else profile["stop"])
    return out, facts


def summarize(e6371479, dev30new, dagdev60, profile=DAGGER_PROFILE):
    return summarize_with_facts(e6371479, dev30new, dagdev60, profile)[0]


def _fmt_cwf(c):
    return "undefined" if c is None else f"{c:.6f}"


def markdown(v, profile=DAGGER_PROFILE):
    arm, arms = profile["arm"], arms_of(profile)
    L = [f"# FULL dev60 verdict, {profile['title']}", "",
         f"Rule (prereg section 4, items 1-3 + amendment 2 items 3d-3e): **{v['verdict']}**", "",
         "| item | holds |", "|---|---|"] + [f"| {k} | {'yes' if ok else 'no'} |" for k, ok in v["rule"]["items"].items()] + [
        "", f"Thresholds: {json.dumps(v['rule']['thresholds'])}", "",
        "| arm | block | success | finish | CWF (success / finish) | malformed | comps_ok | fn_ok given comps_ok | probing (read / any per-input) | calls median | "
        "missing | buckets |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("dev60", v["dev60"])] + list(v["per_block"].items())
    for a in arms:
        for name, st in rows:
            x = st[a]
            L.append(f"| {a} | {name} | {x['success']}/{x['n']} | {x['finish']}/{x['n']} | {_fmt_cwf(x['cwf'])} | {x['malformed']} | {x['comps_ok']} | "
                     f"{x['fn_ok_given_comps_ok']}/{x['comps_ok']} | {x['probing_read_activations']} / {x['probing_any_per_input']} | "
                     f"{x['calls_used_median']} | {x['missing']} | {json.dumps(x['buckets'])} |")
    L += ["", "Calls used, dev60 distribution: " + "; ".join(f"{a} {json.dumps(v['dev60'][a]['calls_used_dist'])}" for a in arms),
          "", "Paired exact McNemar, two-sided (report only):", ""]
    for k, d in v["mcnemar_report_only"].items():
        L.append(f"- {k}: " + "; ".join(f"{m} {arm}-only {r['first_only']} / other-only {r['second_only']}, p = {r['p_exact_two_sided']}"
                                        for m, r in d.items()))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e6371479", default=str(SD.E6371479)); ap.add_argument("--dev30new", default=str(DEV30NEW))
    ap.add_argument("--dagdev60", required=True); ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    v = summarize(Path(a.e6371479), Path(a.dev30new), Path(a.dagdev60))
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "DAGGER_DEV60_VERDICT.json").write_text(json.dumps(v, indent=1))
    (out / "DAGGER_DEV60_VERDICT.md").write_text(markdown(v))
    print(markdown(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

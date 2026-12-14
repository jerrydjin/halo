#!/usr/bin/env python3
"""Arm A2 dev pick: grpo_a2/PREREG_GRPO_A2.md section 5, committed before any A2 result. Usage like dev_pick_r3.py:
    dev_pick_a2.py RECORDS.json RESULT.json [--out out/DEV_PICK_a2.json]      (the dev60a2 load: arms ckpt50, a2_s20, a2_s40; items L3-full 20000-20059)
A candidate PASSES iff (1) success > ckpt50's success in the same load; (2) CWF >= ckpt50's CWF; (3) CWF >= 0.5 x ckpt50's CWF, success >= 12/60,
empty/no-answer <= 10% (dev_pick_fix.no_answer) and median finished length >= 300. CWF = success / finished, compared as exact fractions.
Both pass -> higher success, then higher CWF, then a2_s20. One passes -> it. None -> STOP. A pick is a dev result only: it is CONFIRMED only by
the preregistered fresh-seed screen (section 5), which this script does not run. Scoring: the frozen scorer via screen_gate.gate."""
import json, statistics, sys
from fractions import Fraction
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_gate as SG  # noqa: E402
from dev_pick_fix import no_answer  # noqa: E402

RULE = "grpo_a2/PREREG_GRPO_A2.md section 5"; RULE_COMMIT = "182f898c"   # the prereg commit; modal_fs_eval.read_pick refuses a pick file without it
CHAMP = "ckpt50"; CANDIDATES = ("a2_s20", "a2_s40")   # tuple order is the last tie-break
SUCCESS_FLOOR, MAX_NOANS_FRAC, MIN_MEDIAN_FIN, COLLAPSE_CWF_FRAC = 12, Fraction(1, 10), 300, Fraction(1, 2)
DEV_SEEDS = range(20000, 20060)


def dev_items():
    sys.path[:0] = [str(HERE.parent / "modal")] + [f"/workspace/halo-staging/{d}" for d in ("ladder", "interp", "eval", "round2", "hcr", "scripts")]
    import build_ladder as bl
    items = []
    for s in DEV_SEEDS:
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; items.append(it)
    return items


def cwf(t):
    return Fraction(t["success"], t["finished"]) if t["finished"] else None


def arm_table(rec, ids, stats):
    """One arm's row from screen_gate's per-arm stats plus the no-answer count and the median finished length."""
    fin = [rec[i]["n_tokens"] for i in ids if rec[i]["finished"]]
    return {"n": stats["n"], "finished": stats["finished"], "success": stats["success"], "cwf": stats["cwf_rate"],
            "median_finished_len": statistics.median(fin) if fin else None, "p90_finished_len": stats.get("p90_finished_len"),
            "mean_tokens": stats.get("mean_tokens_all"), "empty_or_no_answer": sum(no_answer(rec[i]) for i in ids)}


def checks(t, c):
    """Per-condition booleans of candidate row t against the same-load ckpt50 row c."""
    ct, cc = cwf(t), cwf(c)
    return {"1_strict_success_beat": t["success"] > c["success"],
            "2_cwf_ge_ckpt50": ct is not None and cc is not None and ct >= cc,
            "3a_cwf_ge_half_ckpt50": ct is not None and cc is not None and ct >= COLLAPSE_CWF_FRAC * cc,
            "3b_success_ge_12": t["success"] >= SUCCESS_FLOOR,
            "3c_no_answer_le_10pct": t["empty_or_no_answer"] <= MAX_NOANS_FRAC * t["n"],
            "3d_median_finished_ge_300": t["median_finished_len"] is not None and t["median_finished_len"] >= MIN_MEDIAN_FIN}


def decide(table):
    """table: {ckpt50: row, a2_s20: row, a2_s40: row} -> {checks, pass, passed, pick, verdict}."""
    ch = {a: checks(table[a], table[CHAMP]) for a in CANDIDATES}
    passed = [a for a in CANDIDATES if all(ch[a].values())]
    order = sorted(passed, key=lambda a: (-table[a]["success"], -cwf(table[a]), CANDIDATES.index(a)))
    pick = order[0] if order else None
    return {"checks": ch, "pass": {a: all(ch[a].values()) for a in CANDIDATES}, "passed": passed, "pick": pick,
            "tie_break": "success, then CWF, then a2_s20" if len(passed) == 2 else None, "verdict": "PICK" if pick else "STOP"}


def main(argv, items=None, gate=None):
    """`items` and `gate` default to the 60 dev items and screen_gate.gate (the frozen scorer); tests inject both."""
    rec = json.load(open(argv[0])); res = json.load(open(argv[1]))
    out = argv[argv.index("--out") + 1] if "--out" in argv else str(HERE / "out" / "DEV_PICK_a2.json")
    items = items if items is not None else dev_items(); ids = {i["id"] for i in items}
    names = [a[0] for a in res["arms"]]
    assert names == [CHAMP, *CANDIDATES], f"dev60a2 result arms {names} != {[CHAMP, *CANDIDATES]}"
    assert all(set(rec[a]) >= ids for a in names), "records incomplete"
    g = (gate or SG.gate)(items, rec, list(CANDIDATES), CHAMP, m=1)
    stats = {a: g["gates"][a]["vs_champion"]["arms"][a] for a in CANDIDATES} | {CHAMP: g["gates"][CANDIDATES[0]]["vs_champion"]["arms"][CHAMP]}
    table = {a: arm_table(rec[a], ids, stats[a]) for a in names}
    d = decide(table); ad = dict((a[0], a[1]) for a in res["arms"])
    doc = {"rule": RULE, "rule_commit": RULE_COMMIT, "table": table, "cwf_exact": {a: str(cwf(t)) if cwf(t) is not None else None for a, t in table.items()}, **d,
           "adapter_dir": ad[d["pick"]] if d["pick"] else None,
           "paired_vs_ckpt50": {a: {k: g["gates"][a]["vs_champion"][k] for k in ("success", "finish")} for a in CANDIDATES},
           "status": "DEV_RESULT_ONLY: confirmation needs the preregistered fresh-seed screen (400120-400319 block, first 100)" if d["pick"] else None}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("table", "pass", "pick", "verdict")}, indent=1)); print(json.dumps(d["checks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

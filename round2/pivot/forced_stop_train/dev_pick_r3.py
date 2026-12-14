#!/usr/bin/env python3
"""Round-3 dev pick (rule committed in 49cc6354, FORCED_STOP_ROUND_LOG.md section 9, before any A/B result).
Usage: dev_pick_r3.py RECORDS.json RESULT.json [--out out/DEV_PICK_r3.json]. Items L3-full 20000-20059; arms = every non-ckpt50 arm in RESULT.json.
PASS iff success > ckpt50 (same load), CWF >= ckpt50's CWF (same load), empty/no-answer <= 10%, median finished length >= 300."""
import json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_gate as SG
from dev_pick_fix import no_answer
RULE_COMMIT = "49cc6354"; CHAMP = "ckpt50"


def main(argv):
    rec = json.load(open(argv[0])); res = json.load(open(argv[1])); out = argv[argv.index("--out") + 1] if "--out" in argv else str(HERE / "out" / "DEV_PICK_r3.json")
    sys.path[:0] = [str(HERE.parent / "modal")] + [f"/workspace/halo-staging/{d}" for d in ("ladder", "interp", "eval", "round2", "hcr", "scripts")]
    import build_ladder as bl
    items = []
    for s in range(20000, 20060):
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; items.append(it)
    ids = {i["id"] for i in items}; arms = [a[0] for a in res["arms"] if a[0] != CHAMP]
    assert all(set(rec[a]) >= ids for a in [CHAMP] + arms), "records incomplete"
    g = SG.gate(items, rec, arms, CHAMP, m=1)
    table = {}
    for a in [CHAMP] + arms:
        s = g["gates"][arms[0] if a == CHAMP else a]["vs_champion"]["arms"][a]
        fin = [rec[a][i]["n_tokens"] for i in ids if rec[a][i]["finished"]]
        table[a] = {"n": s["n"], "finished": s["finished"], "success": s["success"], "cwf": s["cwf_rate"], "mean_tokens": s["mean_tokens_all"],
                    "median_finished_len": statistics.median(fin) if fin else None, "p90_finished_len": s["p90_finished_len"], "empty_or_no_answer": sum(no_answer(rec[a][i]) for i in ids)}
    c = table[CHAMP]; verdicts = {}
    for a in arms:
        t = table[a]
        ch = {"strict_beat": t["success"] > c["success"], "cwf_ge_ckpt50": t["cwf"] is not None and c["cwf"] is not None and t["cwf"] >= c["cwf"],
              "no_answer_le_10pct": t["empty_or_no_answer"] <= 0.10 * t["n"], "median_finished_ge_300": t["median_finished_len"] is not None and t["median_finished_len"] >= 300}
        verdicts[a] = {"checks": ch, "pass": all(ch.values()), "paired_vs_ckpt50": {k: g["gates"][a]["vs_champion"][k] for k in ("success", "finish")}}
    passed = [a for a in arms if verdicts[a]["pass"]]
    ad = {a[0]: a[1] for a in res["arms"]}
    doc = {"rule_commit": RULE_COMMIT, "table": table, "verdicts": verdicts, "passed": passed, "m": len(passed),
           "screen_arms": [[a, ad[a]] for a in passed], "verdict": "SCREEN" if passed else "STOP"}
    Path(out).write_text(json.dumps(doc, indent=1)); print(json.dumps({k: doc[k] for k in ("table", "passed", "m", "verdict")}, indent=1))
    print(json.dumps({a: v["checks"] for a, v in verdicts.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

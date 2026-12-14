#!/usr/bin/env python3
"""Apply the dev pick rule committed in FORCED_STOP_ROUND_LOG.md section 0 (commit 1d57a9d6, before any dev result) to the dev records.
Usage: dev_pick.py DEV_RECORDS.json DEV_RESULT.json [--out out/DEV_PICK.json]. Scores with the frozen scorer via screen_gate (finish / success / cwf)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_gate as SG
RULE_COMMIT = "1d57a9d6"; CWF_FLOOR = 0.66; NEW = ["grpo50", "combined50"]; CHAMP = "ckpt50"


def main(argv):
    recp, resp = argv[0], argv[1]; out = argv[argv.index("--out") + 1] if "--out" in argv else str(HERE / "out" / "DEV_PICK.json")
    rec = json.load(open(recp)); res = json.load(open(resp))
    sys.path[:0] = [str(HERE.parent / "modal"), "/workspace/halo-staging/ladder", "/workspace/halo-staging/interp", "/workspace/halo-staging/eval", "/workspace/halo-staging/round2",
                    "/workspace/halo-staging/hcr", "/workspace/halo-staging/scripts"]
    import pivot_stage_eval as E
    items = E.l3_items()
    assert all(set(rec[a]) >= {i["id"] for i in items} for a in [CHAMP] + NEW), "dev records incomplete"
    g = SG.gate(items, rec, NEW, CHAMP, m=1)
    arms = {CHAMP: g["gates"][NEW[0]]["vs_champion"]["arms"][CHAMP]}
    for n in NEW: arms[n] = g["gates"][n]["vs_champion"]["arms"][n]
    table = {n: {"finished": a["finished"], "success": a["success"], "cwf": a["cwf_rate"], "cwf_counts": a["correct_when_finished"], "mean_tokens": a["mean_tokens_all"],
                 "median_finished_len": a["median_finished_len"], "p90_finished_len": a["p90_finished_len"], "n": a["n"]} for n, a in arms.items()}
    elig = [n for n in NEW if table[n]["success"] > table[CHAMP]["success"] and table[n]["cwf"] is not None and table[n]["cwf"] >= CWF_FLOOR]
    order = sorted(elig, key=lambda n: (-table[n]["success"], -(table[n]["cwf"] or 0), table[n]["mean_tokens"], NEW.index(n)))
    ad_dirs = {a[0]: a[1] for a in res["arms"]}
    pick = order[0] if order else None
    doc = {"rule_commit": RULE_COMMIT, "rule": "eligible: dev success > ckpt50 dev success AND cwf >= 0.66; pick max success, then cwf, then fewer mean tokens, then grpo50",
           "table": table, "eligible": elig, "pick": pick, "adapter_dir": ad_dirs.get(pick) if pick else None, "verdict": "SCREEN" if pick else "STOP_NO_ELIGIBLE_ARM",
           "paired_vs_ckpt50": {n: {k: g["gates"][n]["vs_champion"][k] for k in ("success", "finish")} for n in NEW}}
    Path(out).write_text(json.dumps(doc, indent=1)); print(json.dumps({k: doc[k] for k in ("table", "eligible", "pick", "adapter_dir", "verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

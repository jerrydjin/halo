#!/usr/bin/env python3
"""fix50 dev pick, rule committed in 2a7c336b (FORCED_STOP_ROUND_LOG.md section 5) before the arm existed.
Usage: dev_pick_fix.py RECORDS.json RESULT.json [--out out/DEV_PICK_fix50.json]. Items: L3-full 20000-20059; scorer via screen_gate (frozen)."""
import json, re, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_gate as SG
RULE_COMMIT = "2a7c336b"; CWF_FLOOR = 0.60; MAX_NOANS_FRAC = 0.10; MIN_MEDIAN_FIN = 300; NEW, CHAMP = "fix50", "ckpt50"
SPECIAL = re.compile(r"<\|[a-z_]+\|>")


def no_answer(r):
    t = r["text"]; visible = SPECIAL.sub("", t).strip()
    if len(visible) < 20: return True
    if not r["finished"]: return False
    ans = t.rsplit("<|content_text|>", 1)[1] if "<|content_text|>" in t else ""
    return "CLAIM" not in ans


def main(argv):
    rec = json.load(open(argv[0])); res = json.load(open(argv[1])); out = argv[argv.index("--out") + 1] if "--out" in argv else str(HERE / "out" / "DEV_PICK_fix50.json")
    sys.path[:0] = [str(HERE.parent / "modal")] + [f"/workspace/halo-staging/{d}" for d in ("ladder", "interp", "eval", "round2", "hcr", "scripts")]
    import build_ladder as bl
    items = []
    for s in range(20000, 20060):
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; items.append(it)
    ids = {i["id"] for i in items}
    assert all(set(rec[a]) >= ids for a in (CHAMP, NEW)), "dev60 records incomplete"
    g = SG.gate(items, rec, [NEW], CHAMP, m=1); vc = g["gates"][NEW]["vs_champion"]
    table = {}
    for a in (CHAMP, NEW):
        s = vc["arms"][a]; na = sum(no_answer(rec[a][i]) for i in ids)
        fin = [rec[a][i]["n_tokens"] for i in ids if rec[a][i]["finished"]]
        table[a] = {"n": s["n"], "finished": s["finished"], "success": s["success"], "cwf": s["cwf_rate"], "mean_tokens": s["mean_tokens_all"],
                    "median_finished_len": statistics.median(fin) if fin else None, "p90_finished_len": s["p90_finished_len"], "empty_or_no_answer": na}
    t, c = table[NEW], table[CHAMP]
    checks = {"strict_beat": t["success"] > c["success"], "cwf_ge_0.60": t["cwf"] is not None and t["cwf"] >= CWF_FLOOR,
              "no_answer_le_10pct": t["empty_or_no_answer"] <= MAX_NOANS_FRAC * t["n"], "median_finished_ge_300": t["median_finished_len"] is not None and t["median_finished_len"] >= MIN_MEDIAN_FIN}
    ok = all(checks.values())
    ad = {a[0]: a[1] for a in res["arms"]}
    doc = {"rule_commit": RULE_COMMIT, "table": table, "checks": checks, "pick": NEW if ok else None, "adapter_dir": ad[NEW] if ok else None,
           "verdict": "SCREEN" if ok else "STOP", "paired_vs_ckpt50": {k: vc[k] for k in ("success", "finish")}}
    Path(out).write_text(json.dumps(doc, indent=1)); print(json.dumps({k: doc[k] for k in ("table", "checks", "pick", "verdict")}, indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

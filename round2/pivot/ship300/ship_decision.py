#!/usr/bin/env python3
"""SHIP decision a2_s40 vs ckpt-50 (PREREG_SHIP300.md section 1), written before any ship300 record exists; applied exactly once. CPU, $0, no network.
Ship a2_s40 iff (1) success(a2_s40) >= success(ckpt50) on the 300 ship seeds AND every guard holds: (a) CWF(a2_s40) >= 0.9 x CWF(ckpt50);
(b) finish rate(a2_s40) >= finish rate(ckpt50) - 5.0 pp; (c) empty/no-answer outputs of a2_s40 <= 10% of 300 (dev_pick_fix.no_answer) and its median
finished length >= 300 tokens; (d) regression: the same-seed L3 comparison itself (no other suite in this run; the export/on-off gate of section 5
is owed if it ships). Otherwise ship ckpt-50. CWF = success / finished, compared as exact fractions; an undefined CWF fails guard (a).
Headline (information only, never in the decision): paired diff, paired Newcombe 95% CI, exact McNemar, discordant counts, Wilson CIs, finish, CWF.
Secondary (never decisive): the same statistics pooled over these 300 + the screen_a2 100 (400120-400219).
Usage: ship_decision.py --records r1.json r2.json r3.json [--seeds SHIP300_SEEDS.json] [--screen-records records.json] [--screen-seeds SEEDS.json] [--out SHIP_DECISION.json]
records: {arm: {item_id: {"text","n_tokens","finished"}}} as fs_eval_stage.run_multi writes them; merged per arm, ids disjoint across files."""
import argparse, hashlib, json, sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; FST = PIVOT / "forced_stop_train"
sys.path.insert(0, str(FST))
import dev_pick_a2 as DPA  # noqa: E402
import modal_fs_eval as MFE  # noqa: E402
import screen_gate as SG  # noqa: E402

RULE = "round2/pivot/ship300/PREREG_SHIP300.md section 1"
NEW, CHAMP = "a2_s40", "ckpt50"
N_SHIP = 300
CWF_FRAC, FINISH_MARGIN, MAX_NOANS_FRAC, MIN_MEDIAN_FIN = Fraction(9, 10), Fraction(5, 100), Fraction(1, 10), 300
SHIP_SEEDS = HERE / "out" / "ship300_seeds.json"
SCREEN_RECORDS = FST / "out" / "screen_a2" / "records.json"
SCREEN_SEEDS, SCREEN_LAUNCH = MFE.SEEDS_LOCAL, "launch_1"
OUT_PATH = HERE / "out" / "SHIP_DECISION.json"
STAGING_PATHS = [str(PIVOT / "modal")] + [f"/workspace/halo-staging/{d}" for d in ("ladder", "interp", "eval", "round2", "hcr", "scripts")]


def merge_records(docs, arms=(CHAMP, NEW)):
    """{arm: {id: rec}} merged over several records docs for the given arms; refuses an id twice for one arm or a missing arm."""
    merged = {a: {} for a in arms}
    for d in docs:
        for a in arms:
            assert a in d, f"records file has no arm {a!r} (arms {sorted(d)})"
            assert not set(merged[a]) & set(d[a]), f"records overlap for arm {a}"
            merged[a].update(d[a])
    return merged


def cwf(t):
    return Fraction(t["success"], t["finished"]) if t["finished"] else None


def decide(t, c, n=N_SHIP):
    """Section 1 on candidate row t (a2_s40) and champion row c (ckpt50), rows as dev_pick_a2.arm_table. -> named booleans with their numbers."""
    ct, cc = cwf(t), cwf(c)
    cond = {
        "1_success_ge_ckpt50": {"pass": t["success"] >= c["success"], "a2_s40": t["success"], "ckpt50": c["success"], "n": n, "tie": t["success"] == c["success"]},
        "2a_cwf_ge_0.9x_ckpt50": {"pass": ct is not None and cc is not None and ct >= CWF_FRAC * cc, "a2_s40": str(ct) if ct is not None else None,
                                  "ckpt50": str(cc) if cc is not None else None, "threshold": str(CWF_FRAC * cc) if cc is not None else None,
                                  "a2_s40_float": float(ct) if ct is not None else None, "threshold_float": float(CWF_FRAC * cc) if cc is not None else None},
        "2b_finish_ge_ckpt50_minus_5pp": {"pass": Fraction(t["finished"], n) >= Fraction(c["finished"], n) - FINISH_MARGIN, "a2_s40": t["finished"], "ckpt50": c["finished"],
                                          "n": n, "a2_s40_rate": t["finished"] / n, "threshold_rate": float(Fraction(c["finished"], n) - FINISH_MARGIN)},
        "2c_no_answer_le_10pct": {"pass": t["empty_or_no_answer"] <= MAX_NOANS_FRAC * n, "a2_s40": t["empty_or_no_answer"], "max": float(MAX_NOANS_FRAC * n)},
        "2c_median_finished_ge_300": {"pass": t["median_finished_len"] is not None and t["median_finished_len"] >= MIN_MEDIAN_FIN,
                                      "a2_s40": t["median_finished_len"], "min": MIN_MEDIAN_FIN},
        "2d_regression": {"pass": True, "note": "the only regression check run here is this same-seed L3 comparison; the committed non-L3 evidence for ckpt-50 is "
                                                "the existing screen/FULL artefacts; no other regression suite is available in this run (stated, not hidden)",
                          "owed_if_ships": "PREREG section 5: export/merge + on/off log-prob gate path and CPU l3_eval dry-run for a2_s40"},
    }
    guards = [k for k in cond if k.startswith("2")]
    ship_new = cond["1_success_ge_ckpt50"]["pass"] and all(cond[k]["pass"] for k in guards)
    return {"conditions": cond, "guards_pass": all(cond[k]["pass"] for k in guards), "ship_a2_s40": ship_new, "ship": NEW if ship_new else CHAMP}


def paired_block(g):
    """Headline statistics of one screen_gate.gate result (a2_s40 vs ckpt50): information only."""
    vc = g["gates"][NEW]["vs_champion"]; a = vc["arms"]
    out = {"n": g["n"]}
    for key in ("success", "finish"):
        p = vc[key]; lo, hi = p["paired_newcombe95_pp"]
        out[key] = {"a2_s40": a[NEW]["success" if key == "success" else "finished"], "ckpt50": a[CHAMP]["success" if key == "success" else "finished"],
                    "diff_a2_s40_minus_ckpt50_pp": p["diff_adapter_minus_base_pp"], "paired_newcombe95_pp": [lo, hi],
                    "ci_includes_0": lo is not None and hi is not None and lo <= 0 <= hi, "mcnemar_exact_p_two_sided": p["mcnemar_exact_p_two_sided"],
                    "discordant": {"a2_s40_only": p["adapter_only_c"], "ckpt50_only": p["base_only_b"]}, "both": p["both"], "neither": p["neither"]}
    out["wilson95"] = {arm: {"success": a[arm]["success_wilson95"], "finish": a[arm]["finished_wilson95"], "cwf": a[arm]["cwf_wilson95"]} for arm in (NEW, CHAMP)}
    out["cwf"] = {arm: {"rate": a[arm]["cwf_rate"], "counts": a[arm]["correct_when_finished"]} for arm in (NEW, CHAMP)}
    return out


def ship_items(seeds_path=SHIP_SEEDS):
    """The 300 L3-full items, block 1 then 2 then 3, after modal_fs_eval's seed-file checks."""
    sys.path[:0] = STAGING_PATHS
    return MFE.l3_full_items([s for b in dict.fromkeys(MFE.SHIP_KINDS.values()) for s in MFE.ship_block_seeds(seeds_path, b)])


def screen_items(seeds_path=SCREEN_SEEDS):
    sys.path[:0] = STAGING_PATHS
    return MFE.l3_full_items(MFE.launch_seeds(seeds_path, SCREEN_LAUNCH))


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(ship_docs, items, screen_doc, screen_its, gate=None):
    """Pure given the records docs and the items. -> the SHIP_DECISION document. The decision reads only the 300 ship items."""
    gate = gate or SG.gate
    ids = [i["id"] for i in items]
    assert len(ids) == N_SHIP and len(set(ids)) == N_SHIP, f"{len(ids)} ship items, want {N_SHIP} distinct"
    rec = merge_records(ship_docs)
    for a in (CHAMP, NEW):
        assert set(rec[a]) == set(ids), f"arm {a}: records cover {len(set(rec[a]) & set(ids))}/{N_SHIP} ship items, {len(set(rec[a]) - set(ids))} extra"
    g = gate(items, rec, [NEW], CHAMP, m=1)
    stats = g["gates"][NEW]["vs_champion"]["arms"]
    table = {a: DPA.arm_table(rec[a], ids, stats[a]) for a in (CHAMP, NEW)}
    decision = decide(table[NEW], table[CHAMP])
    doc = {"rule": RULE, "n": N_SHIP, "arms": [CHAMP, NEW], "table": table, "cwf_exact": {a: str(cwf(t)) if cwf(t) is not None else None for a, t in table.items()},
           "decision": decision, "SHIP": decision["ship"], "headline": paired_block(g) | {"note": "information only: the p-value and CI do not enter the decision"}}
    s_ids = [i["id"] for i in screen_its]
    srec = merge_records([screen_doc])
    assert not set(s_ids) & set(ids), "screen_a2 items overlap the ship items"
    for a in (CHAMP, NEW):
        assert set(srec[a]) >= set(s_ids), f"screen_a2 records miss items for arm {a}"
    pooled = {a: {**rec[a], **{i: srec[a][i] for i in s_ids}} for a in (CHAMP, NEW)}
    gp = gate(items + screen_its, pooled, [NEW], CHAMP, m=1)
    doc["secondary_pooled_400"] = {"label": "SECONDARY: pooled 300 ship + 100 screen_a2 seeds (400120-400219); reported, never decisive",
                                   "n": len(items) + len(screen_its), **paired_block(gp)}
    return doc


def verdict_line(doc):
    d = doc["decision"]; h = doc["headline"]["success"]
    failed = [k for k, v in d["conditions"].items() if not v["pass"]]
    return (f"SHIP {doc['SHIP']}  (a2_s40 {h['a2_s40']}/{doc['n']} vs ckpt50 {h['ckpt50']}/{doc['n']}, diff {h['diff_a2_s40_minus_ckpt50_pp']} pp, "
            f"paired 95% CI {h['paired_newcombe95_pp']}, McNemar p {h['mcnemar_exact_p_two_sided']} [information only]; "
            f"failed: {', '.join(failed) if failed else 'none'})")


def main(argv=None, items=None, screen_its=None, gate=None):
    """`items`, `screen_its` and `gate` default to the staged ladder items and screen_gate.gate (the frozen scorer); tests inject all three."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", nargs="+", required=True); ap.add_argument("--seeds", default=str(SHIP_SEEDS))
    ap.add_argument("--screen-records", default=str(SCREEN_RECORDS)); ap.add_argument("--screen-seeds", default=str(SCREEN_SEEDS)); ap.add_argument("--out", default=str(OUT_PATH))
    a = ap.parse_args(argv)
    docs = [json.load(open(p)) for p in a.records]; sdoc = json.load(open(a.screen_records))
    items = items if items is not None else ship_items(a.seeds)
    screen_its = screen_its if screen_its is not None else screen_items(a.screen_seeds)
    doc = run(docs, items, sdoc, screen_its, gate)
    doc["inputs"] = {"records": {p: file_sha(p) for p in a.records}, "seeds": {a.seeds: file_sha(a.seeds)} if Path(a.seeds).is_file() else None,
                     "screen_records": {a.screen_records: file_sha(a.screen_records)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(doc, indent=1))
    print(verdict_line(doc)); print(json.dumps({k: v["pass"] for k, v in doc["decision"]["conditions"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Analysis of the ckpt-40 general check (round2/hf_jobs/ckpt3040/PREREG.md section 2) and the ship decision (section 5).
Inputs: the ckpt-40 job dirs (A: ifeval+gsm8k, B: mmlu+tooluse; each has records_adapter.jsonl from general_check.py --arms adapter), the add-on's stored scored items
(ckpt-50 = arm "adapter", base = arm "base"; round2/hf_jobs/eff/evidence/general/scored_items_*.jsonl), and optionally the target job's target_result.json.
ckpt-40 rows are read from each job's scored_items.jsonl (scored in the job); the selection is re-derived here and checked against the add-on's items sha256.
Per task and macro: ckpt-40 minus base and ckpt-40 minus ckpt-50, paired 95% bootstrap CIs, exact McNemar, flags (general_check's own task_stats / macro_stats).
    python3 analyze_general.py --new-a DIR --new-b DIR --ref-dir evidence/general --data-dir DIR --out FILE [--target target_result.json]"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "round2/hf_jobs")]
import general_check as GC  # noqa: E402

JOBS = {"A": (["ifeval", "gsm8k"], "ifeval=240,gsm8k=96", "bd071713854ee9b8"), "B": (["mmlu", "tooluse"], "mmlu=192,tooluse=96", "60425b60b3730d22")}
TASK_FLAG_PP, MACRO_FLAG_PP = GC.TASK_FLAG_PP, GC.MACRO_FLAG_PP


def load_ref(ref_dir):
    """{(task, key): {"adapter": {...ckpt50}, "base": {...}}} from the add-on's scored_items files."""
    ref = {}
    for p in sorted(Path(ref_dir).glob("scored_items_*.jsonl")):
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln); ref.setdefault((r["task"], r["key"]), {})[r["arm"]] = {"correct": bool(r["correct"]), "finished": bool(r["finished"])}
    return ref


def score_new(job, new_dir, data_dir):
    """ckpt-40 rows from the job's own scored_items.jsonl (scored in the job, where the IFEval dependencies exist). The items are re-derived here and their sha256 is
    checked against the add-on's; every planned item must have a ckpt-40 row, else it counts as missing."""
    tasks, n, want_sha = JOBS[job]
    items, doc = GC.load_selection(tasks, GC._parse_n(n), 20261210, data_dir)
    with tempfile.TemporaryDirectory() as d: sha = GC.write_items(Path(d), doc)
    if not sha.startswith(want_sha): raise SystemExit(f"error: job {job} items sha256 {sha[:16]} != the add-on's {want_sha}")
    if hashlib.sha256((Path(new_dir) / "items.json").read_bytes()).hexdigest() != sha: raise SystemExit(f"error: job {job} items.json is not the add-on's selection")
    rows = {}
    for ln in (Path(new_dir) / "scored_items.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r["arm"] == "adapter": rows[(r["task"], r["key"])] = {"correct": bool(r["correct"]), "finished": bool(r["finished"])}
    out, missing = {}, 0
    for it in items:
        k = (it["task"], it["key"])
        if k in rows: out[k] = rows[k]
        else: missing += 1
    return items, out, missing


def build(items, new, ref, other):
    """rows_by_task for new (as 'adapter') versus other ('adapter' = ckpt50, or 'base') from the reference."""
    rows = {}
    for it in items:
        k = (it["task"], it["key"])
        if k in new and k in ref and other in ref[k]: rows.setdefault(it["task"], []).append({"adapter": new[k], "base": ref[k][other]})
    return rows


def compare(items, new, ref, other):
    rows = build(items, new, ref, other)
    tasks = {t: GC.task_stats(r) for t, r in rows.items()}
    return {"tasks": tasks, "macro": GC.macro_stats(rows) if rows else {}}


def decide(vs_base, vs_c50, n_missing, target):
    flags = [f"{t} vs base {s['diff_pp']} pp" for t, s in vs_base["tasks"].items() if s["diff_pp"] <= TASK_FLAG_PP]
    flags += [f"{t} vs ckpt50 {s['diff_pp']} pp" for t, s in vs_c50["tasks"].items() if s["diff_pp"] <= TASK_FLAG_PP]
    if vs_base["macro"].get("diff_pp", 0) <= MACRO_FLAG_PP: flags.append(f"macro vs base {vs_base['macro']['diff_pp']} pp")
    m = vs_c50["macro"]; lo = m.get("ci95_pp", [None])[0]
    general_ok = bool(n_missing == 0 and lo is not None and lo > 0 and not flags)
    t_ok = None if target is None else bool(target.get("target_ok"))
    ship = "ckpt40" if general_ok and t_ok else "ckpt50"
    why = ("incomplete general check (items missing): ckpt-50 stays" if n_missing else
           "general macro CI vs ckpt-50 not entirely above 0 or a flagged task: ckpt-50 stays" if not general_ok else
           "target not available" if t_ok is None else "target success significantly worse than ckpt-50: ckpt-50 stays" if not t_ok else "both conditions hold: ckpt-40")
    return {"general_ok": general_ok, "flags": flags, "macro_vs_ckpt50_ci_lower_pp": lo, "target_ok": t_ok, "ship": ship if t_ok is not None else "ckpt50 (target missing)", "reason": why}


def fmt(name, c):
    lines = [f"  {name}"] + [f"    {t:8s} n={s['n']:3d} diff {s['diff_pp']:+6.2f} pp  95% CI [{s['ci95_pp'][0]:+.2f}, {s['ci95_pp'][1]:+.2f}]  McNemar p {s['mcnemar_p']:.4f}  {'FLAGGED' if s['flagged'] else ''}" for t, s in c["tasks"].items()]
    m = c["macro"]; lines.append(f"    macro    ckpt40 {m['adapter_accuracy']:.4f} vs {m['base_accuracy']:.4f}  diff {m['diff_pp']:+.2f} pp  95% CI [{m['ci95_pp'][0]:+.2f}, {m['ci95_pp'][1]:+.2f}]  {'FLAGGED' if m['flagged'] else ''}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--new-a", required=True); ap.add_argument("--new-b", required=True); ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--target", default=None)
    a = ap.parse_args(argv)
    ref = load_ref(a.ref_dir); items, new, missing = [], {}, 0
    for job, d in (("A", a.new_a), ("B", a.new_b)):
        it, sc, m = score_new(job, d, a.data_dir); items += it; new.update(sc); missing += m
    target = None
    if a.target:
        tr = json.loads(Path(a.target).read_text()); target = (tr.get("stats") or {}).get("target_rule")
    vs_base, vs_c50 = compare(items, new, ref, "base"), compare(items, new, ref, "adapter")
    res = {"n_items": len(items), "n_missing_ckpt40": missing, "ckpt40_vs_base": vs_base, "ckpt40_vs_ckpt50": vs_c50, "decision": decide(vs_base, vs_c50, missing, target),
           "rule": {"task_flag_pp": TASK_FLAG_PP, "macro_flag_pp": MACRO_FLAG_PP, "flag_scope": "a task at or below -10 pp versus base OR versus ckpt-50, or the macro at or below -5 pp versus base"}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"items {len(items)}, ckpt-40 records missing {missing}"); print(fmt("ckpt-40 minus base", vs_base)); print(fmt("ckpt-40 minus ckpt-50", vs_c50))
    print("decision:", json.dumps(res["decision"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

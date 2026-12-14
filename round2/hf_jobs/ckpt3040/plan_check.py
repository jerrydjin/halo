#!/usr/bin/env python3
"""CPU proof that the ckpt-40 general jobs would run EXACTLY the add-on's items in EXACTLY the add-on's batches (so ckpt-40's outputs pair with the stored base and
ckpt-50 outputs item by item and batch by batch). Rebuilds, with general_check's own functions, the selection (items.json sha256), the rendered prompts, their token
lengths and the batch plan for job A (ifeval 240 + gsm8k 96) and job B (mmlu 192 + tooluse 96), and compares each with the stored add-on run:
    items.json sha256 and plan.json batches/seeds against the add-on's run_meta.json / plan.json.
    python3 plan_check.py --ref-a DIR --ref-b DIR --tok-dir DIR --data-dir DIR --out FILE"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "round2/hf_jobs")]
import general_check as GC  # noqa: E402

JOBS = {"A": ("ifeval,gsm8k", "ifeval=240,gsm8k=96"), "B": ("mmlu,tooluse", "mmlu=192,tooluse=96")}


def plan_for(tasks, n, tok_dir, data_dir, select_seed=20261210, effort=0.1, batch=48):
    nn = GC._parse_n(n)
    items, doc = GC.load_selection(tasks.split(","), nn, select_seed, data_dir)
    with tempfile.TemporaryDirectory() as d: sha = GC.write_items(Path(d), doc)
    owner, tok = GC.load_render_owner(tok_dir)
    texts = {it["key"]: GC.render(owner, it, effort) for it in items}
    lens = [GC.token_len(tok, texts[it["key"]]) for it in items]
    batches = GC.plan_batches(items, lens, batch)
    return items, sha, {"batches": batches, "seeds": [GC.SEED_BASE + b for b in range(len(batches))], "max_len": [max(dict(zip([i["key"] for i in items], lens))[k] for k in bk) for bk in batches]}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--ref-a", required=True); ap.add_argument("--ref-b", required=True); ap.add_argument("--tok-dir", required=True)
    ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv); rep, ok = {}, True
    for name, ref in (("A", a.ref_a), ("B", a.ref_b)):
        tasks, n = JOBS[name]
        items, sha, plan = plan_for(tasks, n, a.tok_dir, a.data_dir)
        ref_plan = json.loads((Path(ref) / "plan.json").read_text()); ref_meta = json.loads((Path(ref) / "summary.json").read_text())
        ref_sha = ref_meta["items_sha256"]
        same = {"items_sha256": sha == ref_sha, "batches": plan["batches"] == ref_plan["batches"], "seeds": plan["seeds"] == ref_plan["seeds"]}
        rep[name] = {"tasks": tasks, "n_items": len(items), "n_batches": len(plan["batches"]), "batch_sizes": [len(b) for b in plan["batches"]], "items_sha256": sha[:16],
                     "ref_items_sha256": ref_sha[:16], "plan_seeds": plan["seeds"], "identical_to_addon": same, "ref_dir": Path(ref).name}
        ok &= all(same.values()); print(name, json.dumps(rep[name]), flush=True)
    rep["pass"] = ok
    Path(a.out).write_text(json.dumps(rep, indent=1)); print("PLAN_CHECK_OK" if ok else "PLAN_CHECK_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

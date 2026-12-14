#!/usr/bin/env python3
"""Phase-1 dry run of the ckpt-40 general job's real code path, on the box, with no model and no GPU.
general_check.real_run (from the PACK tree, the exact code a job would run) is driven with a fake loader and a fake generator that REPLAYS the stored ckpt-50 texts of the
evidence add-on, one-arm (--arms adapter) exactly as the c40-general presets run it. It writes the real job output files (items.json, plan.json, run_meta.json,
records_adapter.jsonl, scored_items.jsonl). Then analyze_general.py is run on those directories with ckpt-50 standing in for ckpt-40.
punkt_tab is not downloadable on the box (network block), so a regex sentence splitter stands in for nltk's ONLY here; the real job installs punkt_tab.
    dryrun_replay.py --pack PACKROOT --evidence ADDON_JOB_DIRS_ROOT --data-dir DIR --tok DIR --work DIR"""
import argparse, json, re, sys, shutil, types
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--pack", required=True); ap.add_argument("--evidence", required=True); ap.add_argument("--data-dir", required=True)
ap.add_argument("--tok", required=True); ap.add_argument("--work", required=True); ap.add_argument("--repo", required=True)
a = ap.parse_args()
sys.path[:0] = [a.pack + "/round2/hf_jobs", a.pack + "/round2/pivot", a.pack + "/round2/pivot/grpo_r2", a.pack + "/round2/pivot/modal"]
import nltk  # noqa: E402


class _Sent:
    def tokenize(self, text): return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


nltk.data.load = lambda *x, **k: _Sent()
nltk.tokenize.sent_tokenize = lambda text, language="english": _Sent().tokenize(text)
import general_check as GC  # noqa: E402
print(f"general_check imported from {GC.__file__}")
EV = {"A": ("general_6b1a101d27757469b9713e9e", "ifeval,gsm8k", "ifeval=240,gsm8k=96"), "B": ("general_6b19f70627757469b970f91a", "mmlu,tooluse", "mmlu=192,tooluse=96")}
work = Path(a.work); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
for job, (ev, tasks, n) in EV.items():
    print(f"\n===== job {job}: real_run, --arms adapter, tasks {tasks}, n {n}, replaying stored ckpt-50 texts as the generator =====")
    out = work / f"job_{job}"
    args = GC.parse_args(["--adapter", "x", "--out", str(out), "--tasks", tasks, "--n", n, "--select-seed", "20261210", "--arms", "adapter", "--data-dir", a.data_dir,
                          "--tokenizer-dir", a.tok, "--tiny-model", "x", "--tiny-adapter", "x"])
    owner, tok = GC.load_render_owner(a.tok)
    stored = GC.read_records(Path(a.evidence) / ev, "adapter")
    items, _ = GC.load_selection(args.tasks, args.n, args.select_seed, args.data_dir)
    by_text = {}
    for it in items: by_text.setdefault(GC.render(owner, it, args.effort), []).append(it["key"])
    assert all(len(v) == 1 for v in by_text.values()), "rendered prompts are not unique"
    def gen_fn(model, tokenizer, texts, seed, sp):
        res = []
        for t in texts:
            r = stored[by_text[t][0]]; res.append((r["text"], r["n_tokens"], r["finished"]))
        return res
    def loader(args, sp): return types.SimpleNamespace(model=None, processor=owner), tok
    rc = GC.real_run(args, loader=loader, gen_fn=gen_fn, log=lambda m: print(m) if "[general] batch" not in m or m.startswith("[general] batch 0 ") else None)
    print("real_run returned", rc)
    print("files:", {p.name: p.stat().st_size for p in sorted(out.iterdir())})
    meta = json.loads((out / "run_meta.json").read_text()); print("run_meta.json:", json.dumps({k: meta[k] for k in ("items_sha256", "harness_sha256")}), "arms", meta["protocol"]["arms"], "adapter", meta["protocol"]["adapter"], "code_sha", meta["code_sha"])
    plan = json.loads((out / "plan.json").read_text()); print("plan.json:", len(plan["batches"]), "batches, rows", [len(b) for b in plan["batches"]], "seeds", plan["seeds"])
    ref_plan = json.loads((Path(a.evidence) / ev / "plan.json").read_text()); print("batch plan identical to the add-on's plan.json:", plan["batches"] == ref_plan["batches"] and plan["seeds"] == ref_plan["seeds"])
    ref_items = (Path(a.evidence) / ev / "items.json").read_bytes(); print("items.json byte-identical to the add-on's:", (out / "items.json").read_bytes() == ref_items)
    rec0 = json.loads((out / "records_adapter.jsonl").read_text().splitlines()[0]); rec0["text"] = rec0["text"][:50] + "..."; print("records_adapter.jsonl line 1:", json.dumps(rec0))
    rows = [json.loads(l) for l in (out / "scored_items.jsonl").read_text().splitlines()]
    print(f"scored_items.jsonl: {len(rows)} rows, arms {sorted({r['arm'] for r in rows})}, line 1: {json.dumps(rows[0])}")
    ref_rows = {(r["task"], r["key"]): r for p in sorted(Path(a.repo, "round2/hf_jobs/eff/evidence/general").glob(f"scored_items_{job}_*.jsonl")) for l in p.read_text().splitlines() if l.strip() for r in [json.loads(l)] if r["arm"] == "adapter"}
    bad = [(r["task"], r["key"]) for r in rows if ref_rows[(r["task"], r["key"])]["correct"] != r["correct"] or ref_rows[(r["task"], r["key"])]["n_tokens"] != r["n_tokens"]]
    print(f"replayed ckpt-50 vs committed scored_items (arm adapter): {len(rows) - len(bad)}/{len(rows)} rows identical in correct+n_tokens; same row keys: {set(ref_rows) == {(r['task'], r['key']) for r in rows}}; differing: {sorted({t for t, _ in bad})} {len(bad)} (stand-in sentence splitter)")
    # the analyzer's stand-in input: the committed ckpt-50 rows (scored with the real punkt in the add-on), in exactly the job's file layout
    (out / "scored_items.jsonl.replay").write_text((out / "scored_items.jsonl").read_text())
    (out / "scored_items.jsonl").write_text("".join(json.dumps(ref_rows[(r["task"], r["key"])]) + chr(10) for r in rows))
    print("row field sets equal (job vs add-on):", {tuple(sorted(r)) for r in rows} == {tuple(sorted(r)) for r in ref_rows.values()} or sorted({tuple(sorted(r)) for r in rows}))

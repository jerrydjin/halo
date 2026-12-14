#!/usr/bin/env python3
"""Evidence add-on (b) (prereg section 9b), run INSIDE an HF job on the vLLM image (vllm/vllm-openai:nightly-f8d35134...): tokens per solved task for
the pinned base vs merged ckpt-50 on vLLM, the serving setup the judges say they use for token / latency claims ("measure them on the same serving setup").
  workload: L3-full seeds 420000-420299 (the preregistered confirm block; ckpt-50 and base outcomes are read here, no candidate is evaluated),
            1 sample per item, T 1.0, top_p 1.0, effort 0.1, max_tokens 2,048 (the judged cap), request seed 10 x seed, identical for both arms;
  arms: base (the pinned release, unmerged) first, then ckpt-50 merged into a copy of the release (eff_sample_job.prepare_merged, the strength-matched path);
        one vLLM server at a time, same flags (grpo_r2 L.VLLM_CMD), same concurrency;
  scoring: the frozen scorer pivot_filter.classify (ok and finished) on every record; unfinished / error = not solved.
Reports per arm: solved, finished, total generated tokens, mean tokens, tokens per solved task (total tokens / solved), mean tokens over solved items, wall seconds,
tokens per second (steady rate and total / wall); paired: Newcombe on solved, paired bootstrap on tokens per solved and on mean tokens.
--twin: CPU twin against r2_sample_stage's fake OpenAI server with stub scoring (no model, no GPU)."""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; CODE = HERE.parents[2]; PIVOT = CODE / "round2" / "pivot"
sys.path[:0] = [str(PIVOT), str(PIVOT / "modal"), str(PIVOT / "grpo_r2"), str(HERE)]
SEEDS = tuple(range(420000, 420300)); STRATUM = "L3-full"; MAX_TOKENS = 2048; MAX_MODEL_LEN = 8192; K = 1
TOKDIR = os.environ.get("EFF_TOKDIR") or str(PIVOT / "tok")
ARMS = ("base", "ckpt50")


def arm_metrics(items, recs, classify):
    """Pure given classify. recs: one record per item id (id, n_tokens, finished, finish_reason, text)."""
    by = {r["id"]: r for r in recs}
    rows = []
    for it in items:
        r = by.get(it["id"])
        if r is None: rows.append({"id": it["id"], "missing": True, "ok": False, "n_tokens": 0, "finished": False}); continue
        c = classify(it, r)
        rows.append({"id": it["id"], "seed": it["seed"], "ok": bool(c["ok"] and c["finished"]), "n_tokens": int(r["n_tokens"]), "finished": bool(r.get("finished")),
                     "error": r.get("finish_reason") == "error"})
    n = len(rows); solved = sum(x["ok"] for x in rows); tot = sum(x["n_tokens"] for x in rows)
    ts = sorted(x["n_tokens"] for x in rows)
    q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))] if ts else None
    return {"n": n, "solved": solved, "finished": sum(x["finished"] for x in rows), "errors": sum(x.get("error", False) for x in rows), "missing": sum(x.get("missing", False) for x in rows),
            "total_tokens": tot, "mean_tokens_all": round(tot / n, 2) if n else None, "tokens_per_solved": round(tot / solved, 2) if solved else None,
            "mean_tokens_solved_items": round(sum(x["n_tokens"] for x in rows if x["ok"]) / solved, 2) if solved else None,
            "tokens_p50": q(0.5), "tokens_p90": q(0.9)}, rows


def paired(rows_base, rows_ck, n_boot=4000, seed=1):
    import eff_common as E
    a = [x["ok"] for x in rows_ck]; b = [x["ok"] for x in rows_base]          # a = ckpt-50, b = base
    both = sum(x and y for x, y in zip(a, b)); a_only = sum(x and not y for x, y in zip(a, b)); b_only = sum(y and not x for x, y in zip(a, b)); neither = len(a) - both - a_only - b_only
    d, lo, hi = E.paired_newcombe(both, a_only, b_only, neither)
    tk = [x["n_tokens"] for x in rows_ck]; tb = [x["n_tokens"] for x in rows_base]
    rng = random.Random(seed); n = len(a); tps, mt = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sk, sb = sum(a[i] for i in idx), sum(b[i] for i in idx)
        tk_s, tb_s = sum(tk[i] for i in idx), sum(tb[i] for i in idx)
        if sk and sb: tps.append((tk_s / sk) / (tb_s / sb))
        if tb_s: mt.append(tk_s / tb_s)
    ci = lambda v: [round(sorted(v)[int(0.025 * len(v))], 4), round(sorted(v)[int(0.975 * len(v)) - 1], 4)] if v else None
    tot = lambda t, s: (sum(t) / sum(s)) if sum(s) else None
    rk, rb = tot(tk, a), tot(tb, b)
    return {"success_diff_ckpt50_minus_base_pp": round(100 * d, 2), "newcombe95_pp": [round(100 * lo, 2), round(100 * hi, 2)], "table": {"both": both, "ckpt50_only": a_only, "base_only": b_only, "neither": neither},
            "tokens_per_solved_ratio_ckpt50_over_base": round(rk / rb, 4) if rk and rb else None, "tokens_per_solved_ratio_ci95": ci(tps),
            "mean_tokens_ratio_ckpt50_over_base": round(sum(tk) / sum(tb), 4) if sum(tb) else None, "mean_tokens_ratio_ci95": ci(mt), "n_boot": n_boot}


def run_arm(name, model_path, items, out, launch, timeout_s, dl, R, classify, concurrency, twin_port=None):
    od = Path(out) / name; od.mkdir(parents=True, exist_ok=True)
    kw = dict(concurrency=concurrency, tokdir=TOKDIR, kind="efftok-" + name, max_tokens=MAX_TOKENS, max_model_len=MAX_MODEL_LEN, merged_path=model_path)
    if twin_port:
        kw.update(start_server=R._twin_start, base_url=f"http://127.0.0.1:{twin_port}", exit_fn=lambda c: None, p0_s=30)
    t0 = time.time()
    res = R.run_sample(launch, timeout_s, dl, __import__("eff_sample_job").NoVolume(), items, K, str(od), **kw)
    recs = R.read_records(od / "samples.jsonl")
    m, rows = arm_metrics(items, recs, classify)
    st = res.get("throughput") or {}
    m.update(verdict=res.get("verdict"), wall_s=res.get("wall_s"), job_s=round(time.time() - t0, 1), completion_tokens=res.get("completion_tokens"), steady_tok_per_s=st.get("tok_per_s"), steady_basis=st.get("basis"),
             overall_tok_per_s=round(res["completion_tokens"] / res["wall_s"], 1) if res.get("wall_s") and res.get("completion_tokens") else None,
             server_ready_since_launch=res.get("server_ready_since_launch"))
    (od / "arm_rows.json").write_text(json.dumps(rows))
    return m, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/out"); ap.add_argument("--adapter", default="/bucket/adapter/ckpt50"); ap.add_argument("--timeout-s", type=int, required=True)
    ap.add_argument("--work", default="/tmp/effwork"); ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--twin", action="store_true"); ap.add_argument("--twin-items", type=int, default=8)
    a = ap.parse_args(argv)
    launch = float(os.environ.get("EFF_JOB_START") or time.time())
    import r2_sample_stage as R
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.twin:
        items = R.twin_items(a.twin_items)
        classify = lambda it, r: {"ok": "CLAIM" in (R.answer_part(r["text"]) or ""), "finished": bool(r.get("finished"))}
        srv = R.fake_server(18766, merged=True); paths = {"base": "/twin/base", "ckpt50": "/twin/merged"}
        try:
            return finish(out, items, paths, a, launch, R, classify, twin_port=18766)
        finally: srv.shutdown()
    import pivot_items as pi, pivot_filter as PF, eff_sample_job as ES
    items = [pi.build_item(s, STRATUM) for s in SEEDS]
    classify = PF.classify
    try:
        merged, conv, prep = ES.prepare_merged(a.adapter, a.work)
    except Exception as e:
        (out / "result.json").write_text(json.dumps({"verdict": "STOP_prepare_failed", "error": repr(e)[:800]})); print("EFF_TOKENS STOP_prepare_failed", repr(e)[:300]); return 3
    (out / "prepare.json").write_text(json.dumps(prep, indent=1))
    return finish(out, items, {"base": prep["base"], "ckpt50": merged}, a, launch, R, classify)


def finish(out, items, paths, a, launch, R, classify, twin_port=None):
    arms, rows = {}, {}
    for name in ARMS:
        left = a.timeout_s - (time.time() - launch)
        m, rows[name] = run_arm(name, paths[name], items, out, launch, int(left) if not twin_port else 600, (a.timeout_s - 90) if not twin_port else 510, R, classify, a.concurrency, twin_port)
        arms[name] = m; print("EFF_TOKENS_ARM", name, json.dumps(m), flush=True)
        (out / "tokens_partial.json").write_text(json.dumps({"arms": arms}))
        if m["verdict"] != "DONE": break
    res = {"workload": {"stratum": STRATUM, "seeds": [items[0]["seed"], items[-1]["seed"]], "n": len(items), "max_tokens": MAX_TOKENS, "k": K, "temperature": 1.0, "top_p": 1.0, "effort": 0.1,
                        "engine": "vllm (grpo_r2 L.VLLM_CMD flags), merged weights for ckpt50, released weights for base", "concurrency": a.concurrency}, "arms": arms}
    if len(arms) == 2 and all(x["verdict"] == "DONE" for x in arms.values()): res["paired"] = paired(rows["base"], rows["ckpt50"])
    (out / "tokens_result.json").write_text(json.dumps(res, indent=1))
    print("EFF_TOKENS", json.dumps({"arms": {k: {x: v.get(x) for x in ("solved", "finished", "total_tokens", "mean_tokens_all", "tokens_per_solved", "steady_tok_per_s", "wall_s")} for k, v in arms.items()},
                                   "paired": res.get("paired")}))
    return 0 if "paired" in res else 4


if __name__ == "__main__":
    sys.exit(main())

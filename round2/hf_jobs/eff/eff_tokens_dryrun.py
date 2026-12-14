#!/usr/bin/env python3
"""CPU dry run (zero spend, nothing launched) of the evidence add-on (b) job eff_tokens_job.py:
  1 twin     the REAL run_sample + arm loop + scoring + paired stats against r2_sample_stage's fake OpenAI server, both arms, stub scorer
  2 items    the 300 real L3-full items (seeds 420000-420299): built, prompts rendered with the Mini tokenizer, longest prompt + 2,048 fits max-model-len 8192;
             the real frozen scorer (pivot_filter.classify) runs on fake records of these items
  3 stats    arm_metrics / paired on hand records with known answers
  4 spec     the launcher preset ev-tokens: argv, timeout, cap
Prints EFF_TOKENS_DRYRUN_OK."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "round2/pivot"), str(REPO / "round2/pivot/modal"), str(REPO / "round2/pivot/grpo_r2"), str(HERE.parent)]
import eff_tokens_job as T  # noqa: E402
ok_all = True


def step(n, ok, d):
    global ok_all
    ok_all &= bool(ok); print(f"[{'OK' if ok else 'FAIL'}] {n}: {d}", flush=True)


def s1():
    out = Path(tempfile.mkdtemp(prefix="eff_tokens_twin_"))
    rc = T.main(["--twin", "--out", str(out), "--timeout-s", "900"])
    res = json.loads((out / "tokens_result.json").read_text())
    a = res["arms"]; pd = res.get("paired")
    print("   arms:", json.dumps({k: {x: v.get(x) for x in ("n", "solved", "finished", "total_tokens", "tokens_per_solved", "verdict", "steady_tok_per_s", "wall_s")} for k, v in a.items()}))
    print("   paired:", json.dumps(pd))
    step("1 twin", rc == 0 and all(v["verdict"] == "DONE" and v["n"] == 8 and v["missing"] == 0 for v in a.values()) and pd is not None and (out / "base" / "samples.jsonl").is_file() and (out / "ckpt50" / "samples.jsonl").is_file(),
         "two arms through the real run_sample (fake server), records + metrics + paired stats written")


def s2():
    import r2_sample_stage as R, pivot_items as pi, pivot_filter as PF
    items = [pi.build_item(s, T.STRATUM) for s in T.SEEDS]
    rend = __import__("pivot_sample").Renderer(T.TOKDIR)
    lens = [len(rend.ids(it["prompt"])) for it in items]
    fit = R.fit_report(lens, T.MAX_TOKENS, T.MAX_MODEL_LEN)
    recs = [{"id": it["id"], "n_tokens": 100, "finished": True, "finish_reason": "stop", "text": "thinking only, no answer"} for it in items]
    m, rows = T.arm_metrics(items, recs, PF.classify)
    print("   items", len(items), "seeds", items[0]["seed"], "-", items[-1]["seed"], "max prompt tokens", max(lens), "context fit", json.dumps({k: fit.get(k) for k in ("ok", "max_prompt", "max_total", "max_model_len") if k in fit}), "| real scorer on fake text:", json.dumps({k: m[k] for k in ("n", "solved", "finished", "tokens_per_solved")}))
    step("2 items", len(items) == 300 and len({it["id"] for it in items}) == 300 and fit["ok"] and m["solved"] == 0 and m["n"] == 300, "300 distinct real items, fits the context, frozen scorer runs")


def s3():
    items = [{"id": f"i{k}", "seed": k} for k in range(4)]
    cls = lambda it, r: {"ok": r["text"] == "y", "finished": r["finished"]}
    base = [{"id": f"i{k}", "n_tokens": t, "finished": True, "finish_reason": "stop", "text": x} for k, (t, x) in enumerate([(1000, "y"), (1000, "y"), (1000, "n"), (1000, "n")])]
    ck = [{"id": f"i{k}", "n_tokens": t, "finished": True, "finish_reason": "stop", "text": x} for k, (t, x) in enumerate([(500, "y"), (500, "n"), (500, "y"), (500, "n")])]
    mb, rb = T.arm_metrics(items, base, cls); mc, rc = T.arm_metrics(items, ck, cls); p = T.paired(rb, rc, n_boot=200)
    print("   base", json.dumps({k: mb[k] for k in ("solved", "total_tokens", "tokens_per_solved")}), "ckpt50", json.dumps({k: mc[k] for k in ("solved", "total_tokens", "tokens_per_solved")}), "paired", json.dumps(p))
    step("3 stats", mb["tokens_per_solved"] == 2000 and mc["tokens_per_solved"] == 1000 and p["table"] == {"both": 1, "ckpt50_only": 1, "base_only": 1, "neither": 1} and p["tokens_per_solved_ratio_ckpt50_over_base"] == 0.5, "tokens per solved = total tokens / solved; paired table and ratio exact")


def s4():
    import eff_launch as L, guard
    tag, fl, t, argv = L.build_argv("ev-tokens", "0" * 40)
    print("   argv:", " ".join(argv)); print("   cap USD", round(guard.job_cap_usd(fl, t), 2))
    step("4 spec", t == 3000 and "vllm/vllm-openai" in " ".join(argv) and "eff_job_entry.sh tokens eff-ev-tokens" in " ".join(argv) and guard.job_cap_usd(fl, t) < 5.9, "vLLM image, 3,000 s timeout, cap under the 5.9 allowed in the prereg")


if __name__ == "__main__":
    s1(); s2(); s3(); s4()
    print("EFF_TOKENS_DRYRUN_OK" if ok_all else "EFF_TOKENS_DRYRUN_FAIL"); sys.exit(0 if ok_all else 1)

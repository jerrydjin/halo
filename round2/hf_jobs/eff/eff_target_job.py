#!/usr/bin/env python3
"""ckpt-40 target job (round2/hf_jobs/ckpt3040/PREREG.md section 3), run INSIDE an HF job on the vLLM image (the same image and path as eff_tokens_job.py).
  workload: L3-full on a FRESH 300-seed block (default 440000-440299; the job refuses any seed in 420000-420299 or 430000-430029), 1 sample per item,
            T 1.0, top_p 1.0, effort 0.1, max_tokens 2,048, request seed 10 x seed, identical across arms;
  arms, in order: ckpt50 and ckpt40 (each merged into a copy of the release by the strength-matched path, run, merged copy deleted), then base (the pinned
            release) only if enough of the timeout remains; one vLLM server at a time, same flags and concurrency as eff_tokens_job;
  scoring: the frozen scorer pivot_filter.classify (ok and finished); unfinished or error = not solved.
Reports per arm solved/n with a Wilson CI and tokens per solved task with a bootstrap CI; ckpt40 vs ckpt50 paired (Newcombe, exact McNemar, tokens ratios);
base pairs when base ran (eff_c3040_stats). Writes target_result.json. --twin: CPU twin on r2_sample_stage's fake OpenAI server (no model, no GPU)."""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; CODE = HERE.parents[2]; PIVOT = CODE / "round2" / "pivot"
sys.path[:0] = [str(PIVOT), str(PIVOT / "modal"), str(PIVOT / "grpo_r2"), str(HERE)]
import eff_tokens_job as T  # noqa: E402
import eff_c3040_stats as S  # noqa: E402

DEFAULT_SEEDS = "440000-440299"
ADAPTER_ROOT = "/bucket/adapter"
ARM_ORDER = ("ckpt50", "ckpt40", "base")
FORBIDDEN = set(range(420000, 420300)) | set(range(430000, 430030))     # confirm block already used for the ckpt50-vs-base tokens run; retry dev block
BASE_MIN_LEFT_S = 600                                                      # base only if at least this much of the timeout remains after ckpt40


def parse_seeds(s):
    a, _, b = s.partition("-")
    return tuple(range(int(a), int(b or a) + 1))


def run_all(out, items, arms, get_path, a, launch, R, classify, twin_port=None):
    done, rows, skipped = {}, {}, {}
    for name in arms:
        left = a.timeout_s - (time.time() - launch)
        if name == "base" and left < BASE_MIN_LEFT_S and not twin_port:
            skipped[name] = f"only {left:.0f}s of the timeout left (< {BASE_MIN_LEFT_S}s)"; print("EFF_TARGET_SKIP", name, skipped[name], flush=True); continue
        path, cleanup = get_path(name)
        m, rows[name] = T.run_arm(name, path, items, out, launch, int(left) if not twin_port else 600, (a.timeout_s - 90) if not twin_port else 510, R, classify, a.concurrency, twin_port)
        cleanup()
        done[name] = m; print("EFF_TARGET_ARM", name, json.dumps(m), flush=True)
        (Path(out) / "target_partial.json").write_text(json.dumps({"arms": done, "skipped": skipped}))
        if m["verdict"] != "DONE": break
    return done, rows, skipped


def finish(out, items, arms, get_path, a, launch, R, classify, twin_port=None):
    done, rows, skipped = run_all(out, items, arms, get_path, a, launch, R, classify, twin_port)
    ok_rows = {k: v for k, v in rows.items() if done[k]["verdict"] == "DONE"}
    res = {"workload": {"stratum": T.STRATUM, "seeds": [items[0]["seed"], items[-1]["seed"]], "n": len(items), "max_tokens": T.MAX_TOKENS, "k": T.K, "temperature": 1.0, "top_p": 1.0,
                        "effort": 0.1, "engine": "vllm (grpo_r2 L.VLLM_CMD flags), merged weights for ckpt50 / ckpt40, released weights for base", "concurrency": a.concurrency},
           "arms_run": done, "skipped": skipped}
    if "ckpt50" in ok_rows and "ckpt40" in ok_rows: res["stats"] = S.analyze(ok_rows)
    (Path(out) / "target_result.json").write_text(json.dumps(res, indent=1))
    print("EFF_TARGET", json.dumps({"arms": {k: {x: v.get(x) for x in ("solved", "finished", "total_tokens", "tokens_per_solved", "wall_s", "verdict")} for k, v in done.items()},
                                    "skipped": skipped, "rule": (res.get("stats") or {}).get("target_rule")}))
    return 0 if "stats" in res else 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/out"); ap.add_argument("--seeds", default=DEFAULT_SEEDS); ap.add_argument("--arms", default=",".join(ARM_ORDER))
    ap.add_argument("--timeout-s", type=int, required=True); ap.add_argument("--work", default="/tmp/effwork"); ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--adapter-root", default=ADAPTER_ROOT); ap.add_argument("--twin", action="store_true"); ap.add_argument("--twin-items", type=int, default=8)
    a = ap.parse_args(argv)
    arms = tuple(x for x in a.arms.split(",") if x)
    if tuple(x for x in ARM_ORDER if x in arms) != arms or not {"ckpt50", "ckpt40"} <= set(arms):
        print("EFF_TARGET refused: --arms must be an ordered subset of ckpt50,ckpt40,base that includes ckpt50 and ckpt40"); return 2
    launch = float(os.environ.get("EFF_JOB_START") or time.time())
    import r2_sample_stage as R
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.twin:
        items = R.twin_items(a.twin_items)
        classify = lambda it, r: {"ok": "CLAIM" in (R.answer_part(r["text"]) or ""), "finished": bool(r.get("finished"))}
        srv = R.fake_server(18767, merged=True)
        try:
            return finish(out, items, arms, lambda n: ("/twin/" + n, lambda: None), a, launch, R, classify, twin_port=18767)
        finally: srv.shutdown()
    seeds = parse_seeds(a.seeds)
    bad = sorted(set(seeds) & FORBIDDEN)
    if bad or len(seeds) != len(set(seeds)):
        (out / "result.json").write_text(json.dumps({"verdict": "STOP_seed_block", "overlap": bad[:10]})); print("EFF_TARGET STOP_seed_block", bad[:5]); return 3
    import pivot_items as pi, pivot_filter as PF, eff_sample_job as ES
    from huggingface_hub import snapshot_download
    import convert_adapter as CA, merge_adapter as MA
    items = [pi.build_item(s, T.STRATUM) for s in seeds]
    (out / "seeds_used.json").write_text(json.dumps({"seeds": a.seeds, "n": len(items), "first": seeds[0], "last": seeds[-1]}))
    t0 = time.time(); base = snapshot_download(ES.BASE_MODEL, revision=ES.MODEL_REV, token=False)
    prep = {"base": base, "download_s": round(time.time() - t0, 1), "merges": {}}

    def get_path(name):
        if name == "base": return base, (lambda: None)
        t1 = time.time(); work = Path(a.work)
        try:
            rel = work / f"{name}_release"; conv = CA.convert(str(Path(a.adapter_root) / name), rel); conv["ok"] = True
            dst = work / f"merged_{name}"; rep = MA.merge(base, str(rel), str(dst), log=print)
        except Exception as e:
            (out / "result.json").write_text(json.dumps({"verdict": "STOP_prepare_failed", "arm": name, "error": repr(e)[:800]})); print("EFF_TARGET STOP_prepare_failed", name, repr(e)[:300]); raise SystemExit(3)
        prep["merges"][name] = {"merge_s": round(time.time() - t1, 1), **{k: rep.get(k) for k in ("adapter_sha256", "scale", "n_targets", "reused") if k in rep}}
        (out / "prepare.json").write_text(json.dumps(prep, indent=1))
        return str(dst), (lambda: shutil.rmtree(dst, ignore_errors=True))
    (out / "prepare.json").write_text(json.dumps(prep, indent=1))
    return finish(out, items, arms, get_path, a, launch, R, PF.classify)


if __name__ == "__main__":
    sys.exit(main())

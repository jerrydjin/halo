#!/usr/bin/env python3
"""Efficiency shot, stage 1 (prereg section 2.1), run INSIDE an HF job on the vLLM image (vllm/vllm-openai:nightly-f8d35134...):
  1. snapshot the pinned Inkling-2-Mini release (public, token=False);
  2. convert ckpt-50 (bucket adapter/ckpt50, sha-checked by the entry script) to the release names (grpo_r2/convert_adapter.convert);
  3. merge it into a copy of the release (grpo_r2/merge_adapter.merge; the gate #3 STRENGTH_MATCH merged path);
  4. grpo_r2/r2_sample_stage.run_sample on the merged weights: k=4, T 1.0, top_p 1.0, effort 0.1, max_tokens 4096, --max-model-len 8192
     (exactly A2's a2sample kind), samples.jsonl + result.json (partial result every 60 s) under --out, mirrored to the bucket by sync_run.py.
CPU twin: --twin runs steps 4 against r2_sample_stage's fake OpenAI server with fake items (no model, no GPU)."""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; CODE = HERE.parents[2]; PIVOT = CODE / "round2" / "pivot"
sys.path[:0] = [str(PIVOT), str(PIVOT / "modal"), str(PIVOT / "grpo_r2"), str(HERE)]
BASE_MODEL, MODEL_REV = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
K, MAX_TOKENS, MAX_MODEL_LEN, CHECKPOINT_EVERY_S = 4, 4096, 8192, 60
TOKDIR = os.environ.get("EFF_TOKDIR") or str(PIVOT / "tok")


class NoVolume:
    def commit(self):  # sync_run.py mirrors --out to the bucket; nothing to commit here
        return None


def prepare_merged(adapter, work, log=print):
    from huggingface_hub import snapshot_download
    import convert_adapter as CA, merge_adapter as MA
    t0 = time.time()
    base = snapshot_download(BASE_MODEL, revision=MODEL_REV, token=False)
    t1 = time.time(); log(f"[eff-sample] base snapshot {base} in {t1 - t0:.0f}s")
    rel = Path(work) / "ckpt50_release"; conv = CA.convert(adapter, rel); conv["ok"] = True
    rep = MA.merge(base, str(rel), str(Path(work) / "merged_ckpt50"), log=log)
    log(f"[eff-sample] merged in {time.time() - t1:.0f}s")
    return str(Path(work) / "merged_ckpt50"), conv, {"base": base, "download_s": round(t1 - t0, 1), "merge_s": round(time.time() - t1, 1),
                                                    "merge": {k: rep.get(k) for k in ("adapter_sha256", "scale", "n_targets", "reused") if k in rep}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True); ap.add_argument("--out", default="/tmp/out"); ap.add_argument("--adapter", default="/bucket/adapter/ckpt50")
    ap.add_argument("--timeout-s", type=int, required=True, help="the job's own --timeout (deadline = launch + timeout - margin)")
    ap.add_argument("--work", default="/tmp/effwork"); ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--twin", action="store_true", help="CPU twin: fake vLLM server, fake items, no download / merge")
    ap.add_argument("--twin-items", type=int, default=6)
    a = ap.parse_args(argv)
    launch = float(os.environ.get("EFF_JOB_START") or time.time())
    import r2_sample_stage as R
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.twin:
        res = R.stage_twin_sample(TOKDIR, 18765, n_items=a.twin_items, k=2, out_dir=str(out), merged=True, max_tokens=64)
        print("EFF_SAMPLE_TWIN", json.dumps({k: res.get(k) for k in ("verdict", "requests", "errors", "n_items", "k")} if isinstance(res, dict) else res))
        return 0
    seed_items = R.read_seeds(a.seeds)
    items = R.build_seed_items(seed_items)
    (out / "seeds_used.json").write_text(json.dumps({"seeds_file": a.seeds, "n": len(items), "first": seed_items[0], "last": seed_items[-1]}))
    try:
        merged, conv, prep = prepare_merged(a.adapter, a.work)
    except Exception as e:
        (out / "result.json").write_text(json.dumps({"verdict": "STOP_prepare_failed", "error": repr(e)[:800]})); print("EFF_SAMPLE STOP_prepare_failed", repr(e)[:300])
        return 3
    (out / "prepare.json").write_text(json.dumps(prep, indent=1))
    res = R.run_sample(launch, a.timeout_s, a.timeout_s - 90, NoVolume(), items, K, str(out), concurrency=a.concurrency, tokdir=TOKDIR,
                       adapter_conversion=conv, merged_path=merged, kind="effsample", max_tokens=MAX_TOKENS, max_model_len=MAX_MODEL_LEN,
                       checkpoint_every_s=CHECKPOINT_EVERY_S)
    keys = ("verdict", "n_items", "k", "requests", "errors", "finished", "mean_n_tokens", "throughput", "deadline_hit", "server_ready_since_launch", "since_launch_s")
    print("EFF_SAMPLE", json.dumps({k: res.get(k) for k in keys}))
    return 0 if res.get("verdict") in ("DONE",) else 4


if __name__ == "__main__":
    sys.exit(main())

"""Merge ckpt-50 into the Inkling-2-Mini release weights on Modal (app `pivot-r2-merge`), CPU only: convert the adapter to the release names
(modal_r2_sample.convert_adapter_report), then merge_adapter.merge(BASE_SNAPSHOT, ADAPTER_RELEASE_C, MERGED_C) and commit the volume. Image and volume
are modal_r2_sample.py's (its _build_image and constants, not a fork). House rules as modal_r2_sample.py: literal decorator timeout (test_r2_merge.py
pins it to KINDS), retries=0, max_containers=1, the CPU `preflight` must pass first, local entrypoints read PIVOT_DEADLINE_S / PIVOT_LAUNCH_TS and
spawn. Importable without modal (app = None). Output: MERGED_C (+ MERGE_DONE.json) and /mnt/halo/pivot/r2_merge/result.json.
Worst case cost: (1500 + 100) s x ($0.0000131 x 4 cores + $0.00000222 x 32 GiB) = 1600 x $0.00012344 = $0.1975 <= $0.30 (test_r2_merge.py)."""
import json, os, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (str(HERE), "/code/round2/pivot/grpo_r2"):                    # the sibling modules locally and in the container
    if _d not in sys.path: sys.path.insert(0, _d)
import modal_r2_sample as S

HAS_MODAL = S.HAS_MODAL
modal = S.modal
KINDS = {"merge": {"timeout": 1500, "deadline": 1488, "cpu": 4.0, "memory": 32768}}
CPU_CORE_USD_S, MEM_GIB_USD_S, START_OVERHEAD_S, COST_CAP_USD = 0.0000131, 0.00000222, 100, 0.30
BASE_SNAPSHOT = f"/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/{S.MODEL_REV}"
BASE_FILES = (".gitattributes", "README.md", "chat_template.jinja", "config.json", "generation_config.json", "hf_quant_config.json",
              "model-00001-of-00001.safetensors", "model.safetensors.index.json", "mtp.safetensors", "processor_config.json", "special_tokens_map.json",
              "tiktoken", "tokenizer.json", "tokenizer_config.json")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
OUT = f"{S.OUT_ROOT}/r2_merge"
volume = None
app = None


def worst_case_usd(timeout_s, cpu, memory_mib):
    """Modal CPU billing upper bound: (timeout + start overhead) x (cores x core rate + GiB x memory rate)."""
    return (timeout_s + START_OVERHEAD_S) * (cpu * CPU_CORE_USD_S + memory_mib / 1024 * MEM_GIB_USD_S)


def merge_body(launch, vol):
    sys.path[:0] = S.PATHS
    import merge_adapter as MA, r2_sample_stage as R
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    conv = S.convert_adapter_report()
    res = {"kind": "merge", "adapter_conversion": conv, "base": BASE_SNAPSHOT, "dst": S.MERGED_C}
    if not conv["ok"]:
        res["verdict"] = "STOP_convert_failed"
    else:
        try:
            rep = MA.merge(BASE_SNAPSHOT, S.ADAPTER_RELEASE_C, S.MERGED_C, log=lambda m: print(m, flush=True))
            sha_ok = rep["adapter_sha256"] == conv["sha256"]
            res.update(verdict="DONE" if sha_ok else "FAIL_adapter_sha", merge={k: rep.get(k) for k in
                       ("n_targets", "per_module", "stats", "bytes_copied", "verified", "secs", "scale", "adapter_sha256", "backend", "reused")})
        except Exception as e:
            res.update(verdict="FAIL_merge", error=repr(e)[:800])
    res["since_launch_s"] = round(time.time() - launch, 1)
    R._write_json(out / "result.json", res)
    vol.commit()
    return res


def preflight_body(dl):
    sys.path[:0] = S.PATHS
    import merge_adapter as MA, pivot_modal_lib as L
    rep = L.preflight_report(["numpy", "torch", "convert_adapter", "merge_adapter", "modal_r2_sample", "r2_sample_stage", "pivot_modal_lib"])
    rep["args"] = {"dl": dl, "table_dl": KINDS["merge"]["deadline"], "match": dl == KINDS["merge"]["deadline"]}
    rep["base_files"] = {f: (Path(BASE_SNAPSHOT) / f).exists() for f in BASE_FILES}
    rep["adapter_files"] = {f: (Path(S.ADAPTER_C) / f).is_file() for f in ADAPTER_FILES}
    rep["adapter_conversion"] = S.convert_adapter_report()
    t0 = time.time()
    rep["merge_preflight"] = (MA.preflight_merge(BASE_SNAPSHOT, S.ADAPTER_RELEASE_C, tempfile.mkdtemp(prefix="r2_merge_pf_"))
                              if rep["adapter_conversion"]["ok"] else {"ok": False, "error": "adapter conversion failed: nothing to merge"})
    rep["merge_preflight"]["secs"] = round(time.time() - t0, 1)
    rep["merged"] = S.merged_dir_report(S.MERGED_C, rep["adapter_conversion"].get("sha256"))      # report only: pending before the first merge
    rep["worst_case_usd"] = round(worst_case_usd(KINDS["merge"]["timeout"], KINDS["merge"]["cpu"], KINDS["merge"]["memory"]), 4)
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and all(rep["base_files"].values()) and all(rep["adapter_files"].values())
                     and rep["adapter_conversion"]["ok"] and rep["merge_preflight"]["ok"] and rep["worst_case_usd"] <= COST_CAP_USD)
    return rep


if HAS_MODAL:
    image = S._build_image()
    volume = S.volume
    app = modal.App("pivot-r2-merge")
    KW = dict(volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10, image=image)

    @app.function(timeout=1500, cpu=4.0, memory=32768, **KW)
    def remote_merge(launch: float) -> dict:
        return merge_body(launch, volume)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW)
    def preflight(dl: float) -> dict:
        return preflight_body(dl)

    @app.local_entrypoint()
    def preflight_main(kind: str = "merge"):
        assert kind in KINDS, "kind must be merge"
        dl = float(os.environ.get("PIVOT_DEADLINE_S", KINDS[kind]["deadline"]))      # the launcher's value; the body checks it against KINDS
        rep = preflight.remote(dl)
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
        print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def main(kind: str = "merge"):
        assert kind in KINDS, "kind must be merge"
        assert float(os.environ["PIVOT_DEADLINE_S"]) == KINDS[kind]["deadline"], "launcher deadline != hard-coded deadline"
        launch = float(os.environ["PIVOT_LAUNCH_TS"])
        call = remote_merge.spawn(launch)                                            # spawn, never .remote()
        print(f"[pivot] spawned r2 merge call_id {call.object_id}", flush=True)

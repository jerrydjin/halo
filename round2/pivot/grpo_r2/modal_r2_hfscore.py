"""HF/peft reference scorer on Modal (app pivot-r2-hfscore): one H100, one Inkling-2-Mini + ckpt50 load on the halo image, per-token log-probs of the
fixed hf_ref.json "score" sequence with the adapter and inside disable_adapter(). Image as forced_stop_train/modal_fs_probe.py plus hf_score_stage.py
and hf_ref.json. House rules: literal decorator timeout (test_r2_sample.py pins it to KINDS), retries=0, max_containers=1, spawn only for the GPU
function, the CPU `preflight` uses the same image and volume spec minus the GPU. Importable without modal (app = None). Output: /mnt/halo/pivot/r2_hfscore/."""
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; MODAL_DIR = PIVOT / "modal"; FS_DIR = PIVOT / "forced_stop_train"
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": "/tmp"}
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
KINDS = {"hfscore": {"timeout": 170, "deadline": 158}}
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
MIN_SCORE_CONT = 128                                                     # the shortest continuation the scorer accepts; any longer one is scored whole
HF_REF_C = "/code/hf_ref.json"
PATHS = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]
OUT = "/mnt/halo/pivot/r2_hfscore"


def gpu_body(launch, volume):
    sys.path[:0] = PATHS
    import hf_score_stage as H
    cfg = KINDS["hfscore"]
    score = json.loads(Path(HF_REF_C).read_text())["score"]
    res = H.run_hf_score(launch, cfg["timeout"], cfg["deadline"], volume, score, OUT)
    keys = ("id", "n_cont", "done", "error", "lora_error", "base_error", "skipped", "fingerprint", "load_done_since_launch", "since_launch_s")
    return {k: res.get(k) for k in keys}


def score_report(sc):
    """The hf_ref.json "score" the scorer reads: a non-empty prompt and >= MIN_SCORE_CONT continuation ids. Raises KeyError on a missing list."""
    rep = {"id": sc.get("id"), "n_prompt_ids": len(sc["prompt_ids"]), "n_cont_ids": len(sc["cont_ids"])}
    rep["n_tokens"] = rep["n_prompt_ids"] + rep["n_cont_ids"]
    rep["ok"] = rep["n_prompt_ids"] > 0 and rep["n_cont_ids"] >= MIN_SCORE_CONT
    return rep


def preflight_body(dl):
    sys.path[:0] = PATHS
    import pivot_modal_lib as L
    rep = L.preflight_report(["torch", "transformers", "peft", "run_eval", "hf_score_stage", "fs_eval_stage", "pivot_modal_lib"], extra_paths=[HF_REF_C])
    import hf_score_stage as H
    rep["dl_match"] = dl == KINDS["hfscore"]["deadline"]
    try:
        sc = json.loads(Path(HF_REF_C).read_text())["score"]
        rep["score"] = score_report(sc)
    except Exception as e:
        rep["score"] = {"ok": False, "error": repr(e)[:300]}
    rep["adapter"] = {f: os.path.isfile(os.path.join(CKPT50, f)) for f in ("adapter_config.json", "adapter_model.safetensors")}
    t0 = time.time()
    try: rep["twin"] = H.hf_score_twin()
    except Exception as e: rep["twin"] = {"ok": False, "error": repr(e)[:400]}
    rep["twin"]["secs"] = round(time.time() - t0, 1)
    rep["ok"] = bool(rep["ok"] and rep["dl_match"] and rep["score"]["ok"] and all(rep["adapter"].values()) and rep["twin"].get("ok"))
    return rep


try:
    import modal
except ImportError:
    modal = None
HAS_MODAL = modal is not None and hasattr(modal, "App") and hasattr(modal, "Image")
app = volume = None
if HAS_MODAL:
    image = (modal.Image.from_registry(IMAGE_REF).entrypoint([]).env(ENV)
             .add_local_dir(str(STG / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
             .add_local_dir(str(STG / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
             .add_local_dir(str(STG / "eval"), "/code/eval", copy=True, ignore=["__pycache__"])
             .add_local_dir(str(STG / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
             .add_local_file(str(MODAL_DIR / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_stage_eval.py"), "/code/pivot_stage_eval.py", copy=True)
             .add_local_file(str(FS_DIR / "fs_eval_stage.py"), "/code/fs_eval_stage.py", copy=True)
             .add_local_file(str(HERE / "hf_score_stage.py"), "/code/hf_score_stage.py", copy=True)
             .add_local_file(str(HERE / "out" / "hf_ref.json"), HF_REF_C, copy=True))
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    app = modal.App("pivot-r2-hfscore")
    KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)

    @app.function(timeout=170, gpu="H100", **KW0)
    def remote_hfscore(launch: float) -> dict:
        return gpu_body(launch, volume)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW0)
    def preflight(dl: int) -> dict:
        return preflight_body(dl)

    @app.local_entrypoint()
    def preflight_main(kind: str = "hfscore"):
        assert kind in KINDS, "kind must be hfscore"
        assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == KINDS[kind]["deadline"], "launcher deadline != hard-coded deadline"
        rep = preflight.remote(float(os.environ["PIVOT_DEADLINE_S"]))
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def main(kind: str = "hfscore"):
        assert kind in KINDS, "kind must be hfscore"
        assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == KINDS[kind]["deadline"], "launcher deadline != hard-coded deadline"
        call = remote_hfscore.spawn(float(os.environ["PIVOT_LAUNCH_TS"]))      # spawn, never .remote()
        print(f"[pivot] spawned r2 hfscore call_id {call.object_id}", flush=True)

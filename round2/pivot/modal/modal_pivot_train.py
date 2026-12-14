"""PIVOT stage S2: LoRA SFT with the fail-fast health gate (competition/repro/train_with_gate.py) on one H200. NOT LAUNCHED.
Refuses to run (inside the container, before loading anything) unless the sampling stage wrote STOP_RULE_OK (>=300 counted accepted traces)
and the dataset has >=300 rows. Hard-coded timeout 1440 s / deadline 1428 s (S2 worst $2.1776; S2+E0 $3.2126; plus preflights ≲$0.01 → $3.2226 of the remaining $3.26 envelope). TRAIN_LAUNCH_APPROVED is True (Jerry, 21:38 UTC 5 Dec: rerun S2 with a 120 GiB memory gate, then E0). Same house rules as modal_pivot_vllm.py."""
import os, sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
REPO = Path("/workspace/halo-pkg/repo")                  # tip checkout used by the GPU tip smoke (halo/, competition/, scripts/)
T_FN, DL = 1440, 1428   # amendment 5: S2 worst (1440+100)*0.001414=$2.1776; + E0 $1.0350 + preflights <= $0.01 = $3.2226 <= $3.26 remaining
TRAIN_LAUNCH_APPROVED = True             # Jerry, 21:38 UTC 5 Dec: "yes, rerun S2 with a 120 GiB memory gate, then E0" (amendment 5)
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
image = (modal.Image.from_registry(IMAGE_REF).entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "CUDA_DEVICE_MAX_CONNECTIONS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "WANDB_MODE": "disabled", "TMPDIR": "/mnt/halo/tmp"})
         .add_local_dir(str(REPO / "halo"), "/workspace/halo", copy=True, ignore=["**/__pycache__", "**/.ruff_cache", "**/*.pyc"])
         .add_local_dir(str(REPO / "scripts"), "/workspace/scripts", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_dir(str(REPO / "competition"), "/workspace/competition", copy=True, ignore=["**/__pycache__", "**/*.pyc", "interp_env/tests"])
         .add_local_file(str(PIVOT / "configs" / "sft_health_gate_pivot.yaml"), "/workspace/competition/configs/sft_health_gate_pivot.yaml", copy=True)
         .add_local_file(str(PIVOT / "configs" / "interp-pivot-mini-lora.yaml"), "/workspace/pivot.yaml", copy=True)
         .add_local_file(str(HERE / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
         .add_local_file(str(HERE / "pivot_stage_train.py"), "/code/pivot_stage_train.py", copy=True)
         .add_local_file(str(PIVOT / "import_closure.py"), "/code/import_closure.py", copy=True)
         .add_local_file(str(HERE / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
         .add_local_file(str(HERE / "pivot_real_preflight.py"), "/code/pivot_real_preflight.py", copy=True)
         .add_local_dir(str(PIVOT / "tok"), "/code/tok", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-train")


KW = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # the CPU preflight uses exactly this spec (no gpu)


@app.function(gpu="H200", timeout=1440, **KW)
def remote_train(launch: float) -> dict:
    sys.path[:0] = ["/code"]
    import pivot_stage_train as T
    for d in ("tmp", "checkpoints", "hf/datasets"): Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
    res = T.run_train(launch, 1440, 1428, volume=volume); volume.commit(); return res


@app.function(timeout=240, cpu=1.0, memory=3072, **KW)
def preflight(dl: int) -> dict:
    """CPU twin of remote_train: same image/volumes/spec, trivial body. UNTESTED ON MODAL until its first use (must pass before any train launch)."""
    sys.path[:0] = ["/code", "/workspace/competition/interp_env"]
    import pivot_modal_lib as L, import_closure as IC, pivot_stage_train as T, tempfile, pivot_real_preflight as R
    rep = L.preflight_report(["numpy", "yaml", "torch", "transformers", "peft", "pivot_modal_lib", "pivot_stage_train", "import_closure", "pivot_tiny_model", "pivot_real_preflight", "sft_health_gate"],
                             extra_paths=["/workspace/competition", "/workspace/pivot.yaml", "/workspace/competition/configs/sft_health_gate_pivot.yaml",
                                          "/workspace/competition/repro/train_with_gate.py", "/code/pivot_stage_train.py", "/code/tok/tokenizer.json",
                                          "/workspace/competition/interp_env/sft_health_gate.py"])
    rep["args"] = {"dl": dl, "match": dl == DL}
    rep["import_closure"] = IC.preflight_closure(["pivot_stage_train", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_preflight"], list(dict.fromkeys(["/code", "/workspace", "/workspace/competition/interp_env", "/workspace/halo-pkg/repo"] + sys.path)))
    work = tempfile.mkdtemp(prefix="pf_train_")
    rep["stage_twin"] = T.stage_twin("/workspace/pivot.yaml" if __import__("os").path.exists("/workspace/pivot.yaml") else str(PIVOT / "configs" / "interp-pivot-mini-lora.yaml"), work)
    rep["real_trainer"] = R.train_real_preflight(work + "/real")
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and rep["import_closure"].get("ok") and rep["stage_twin"].get("ok") and rep["real_trainer"].get("ok"))
    return rep


def _parse():
    assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == DL, "launcher deadline != hard-coded deadline"
    return int(DL)


@app.local_entrypoint()
def preflight_main():
    import json
    rep = preflight.remote(_parse())
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"): sys.exit(1)


@app.local_entrypoint()
def main():
    if not TRAIN_LAUNCH_APPROVED:
        raise SystemExit("S2 pending approval; TRAIN_LAUNCH_APPROVED is False. Not spawning.")
    launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0")); _parse()
    call = remote_train.spawn(launch)
    print(f"[pivot] spawned train call_id {call.object_id}", flush=True)

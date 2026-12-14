"""PIVOT stage G1: offline GRPO (Halo 1.3.0 scripts/training/grpo/offline.py) for Inkling-2-Mini on one H200, with the fail-fast health gate and a deadline stop-and-save.
Approved by Jerry, 5 Dec 2026 (card answered "Yes, offline GRPO then E0, cap $3.50"). The launcher still requires GRPO_LAUNCH_APPROVED=1 (typo guard), dry by default.
Hard-coded timeout 1040 s / deadline 1028 s: worst (1040+100)*0.001414 = $1.6120; plus E0 (stage e0g in modal_pivot_eval.py, timeout 1200) worst $1.8382 = $3.4502 <= $3.50.
Same house rules as modal_pivot_train.py. Never retried."""
import os, sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; GRPO = PIVOT / "grpo"
REPO = Path("/workspace/halo-pkg/repo")
T_FN, DL = 1040, 1028
GRPO_LAUNCH_APPROVED = True        # Jerry, 5 Dec 2026: "Yes, offline GRPO then E0, cap $3.50"
EXPECT_SHA = "161305c08fec7fdedef945b8325e22ef525259da325294afd9e56625d6935e8a"; EXPECT_ROWS = 311   # grpo/data/GRPO_DATASET_REPORT.json
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
image = (modal.Image.from_registry(IMAGE_REF).entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "CUDA_DEVICE_MAX_CONNECTIONS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "WANDB_MODE": "disabled", "TMPDIR": "/mnt/halo/tmp"})
         .add_local_dir(str(REPO / "halo"), "/workspace/halo", copy=True, ignore=["**/__pycache__", "**/.ruff_cache", "**/*.pyc"])
         .add_local_dir(str(REPO / "scripts"), "/workspace/scripts", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_dir(str(REPO / "competition"), "/workspace/competition", copy=True, ignore=["**/__pycache__", "**/*.pyc", "interp_env/tests"])
         .add_local_file(str(PIVOT / "configs" / "grpo_health_gate_pivot.yaml"), "/workspace/competition/configs/grpo_health_gate_pivot.yaml", copy=True)
         .add_local_file(str(PIVOT / "configs" / "grpo-pivot-mini-lora.yaml"), "/workspace/grpo.yaml", copy=True)
         .add_local_file(str(PIVOT / "configs" / "interp-pivot-mini-lora.yaml"), "/workspace/pivot_sft.yaml", copy=True)
         .add_local_file(str(GRPO / "data" / "grpo_offline_dataset.jsonl"), "/workspace/grpo_data/grpo_offline_dataset.jsonl", copy=True)
         .add_local_file(str(HERE / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
         .add_local_file(str(HERE / "pivot_stage_grpo.py"), "/code/pivot_stage_grpo.py", copy=True)
         .add_local_file(str(HERE / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
         .add_local_file(str(PIVOT / "import_closure.py"), "/code/import_closure.py", copy=True)
         .add_local_file(str(GRPO / "grpo_callbacks.py"), "/code/grpo_callbacks.py", copy=True)
         .add_local_file(str(GRPO / "grpo_reward.py"), "/code/grpo_reward.py", copy=True)
         .add_local_file(str(GRPO / "train_grpo_with_gate.py"), "/code/train_grpo_with_gate.py", copy=True)
         .add_local_file(str(GRPO / "tiny_offline_grpo_body.py"), "/code/tiny_offline_grpo_body.py", copy=True)
         .add_local_file(str(GRPO / "run_tiny_offline_grpo.py"), "/code/run_tiny_offline_grpo.py", copy=True)
         .add_local_dir(str(PIVOT / "tok"), "/code/tok", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-grpo")

KW = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # the CPU preflight uses this spec (no gpu); it only adds cpu/memory/timeout


@app.function(gpu="H200", timeout=1040, **KW)
def remote_grpo(launch: float) -> dict:
    sys.path[:0] = ["/code"]
    import pivot_stage_grpo as G
    for d in ("tmp", "checkpoints", "hf/datasets"): Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
    res = G.run_grpo(launch, 1040, 1028, volume=volume, expect_sha=EXPECT_SHA, expect_rows=EXPECT_ROWS or None, wrapper="/code/train_grpo_with_gate.py"); volume.commit(); return res


@app.function(timeout=420, cpu=2.0, memory=8192, **KW)
def preflight(dl: int) -> dict:
    """CPU twin of remote_grpo: same image/volumes/spec (cpu+memory added), trivial body + the real tiny trainer at 256 tokens. Must pass before any GPU spawn."""
    sys.path[:0] = ["/code", "/workspace/competition/interp_env"]
    import pivot_modal_lib as L, import_closure as IC, pivot_stage_grpo as G, tempfile, json
    rep = L.preflight_report(["numpy", "yaml", "torch", "transformers", "peft", "trl", "datasets", "halo", "pivot_modal_lib", "pivot_stage_grpo", "import_closure", "pivot_tiny_model",
                              "grpo_callbacks", "grpo_reward", "sft_health_gate", "halo.trainers.grpo.offline.trainer", "halo.configs.grpo_offline"],
                             extra_paths=["/workspace/grpo.yaml", "/workspace/pivot_sft.yaml", "/workspace/competition/configs/grpo_health_gate_pivot.yaml", "/workspace/grpo_data/grpo_offline_dataset.jsonl",
                                          "/workspace/scripts/training/grpo/offline.py", "/code/train_grpo_with_gate.py", "/code/tok/tokenizer.json", "/code/tok/chat_template.jinja",
                                          "/workspace/competition/interp_env/sft_health_gate.py"])
    rep["args"] = {"dl": dl, "match": dl == DL}
    ds = "/workspace/grpo_data/grpo_offline_dataset.jsonl"
    rep["dataset"] = {"sha_match": G.sha256(ds) == EXPECT_SHA, "rows": sum(1 for _ in open(ds)), "rows_expected": EXPECT_ROWS}
    rep["dataset"]["ok"] = rep["dataset"]["sha_match"] and rep["dataset"]["rows"] == EXPECT_ROWS
    rep["import_closure"] = IC.preflight_closure(["pivot_stage_grpo", "pivot_modal_lib", "pivot_tiny_model", "grpo_callbacks", "run_tiny_offline_grpo"], list(dict.fromkeys(["/code", "/workspace", "/workspace/competition/interp_env"] + sys.path)))
    work = tempfile.mkdtemp(prefix="pf_grpo_")
    rep["stage_twin"] = G.stage_twin("/workspace/grpo.yaml", work, "/code/train_grpo_with_gate.py")
    os.environ.update(PIVOT_REPO_ROOT="/workspace", PIVOT_MODAL_DIR="/code", PIVOT_TOKDIR="/code/tok", PIVOT_GRPO_DATA=ds, PIVOT_GRPO_CFG="/workspace/grpo.yaml",
                      PIVOT_SFT_CFG="/workspace/pivot_sft.yaml", PIVOT_GATE_CFG="/workspace/competition/configs/grpo_health_gate_pivot.yaml")
    sys.path[:0] = ["/code"]; import run_tiny_offline_grpo as R
    rep["real_trainer"] = R.main(work=work + "/tiny", steps=1, accum=1, n_groups=2, max_len=256, timeout=360)
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and rep["dataset"]["ok"] and rep["import_closure"].get("ok") and rep["stage_twin"].get("ok") and rep["real_trainer"].get("ok"))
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
    if not GRPO_LAUNCH_APPROVED:
        raise SystemExit("GRPO pending approval; GRPO_LAUNCH_APPROVED is False. Not spawning.")
    launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0")); _parse()
    call = remote_grpo.spawn(launch)
    print(f"[pivot] spawned grpo call_id {call.object_id}", flush=True)

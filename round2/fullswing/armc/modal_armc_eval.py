"""Modal app `interp-armc-eval`: arm C's final dev60 (kind cdev60, full_eval_lib.ARMC_KINDS) through the OFFICIAL eval_interp.py on one H200,
every protocol flag explicit (full_eval_lib.PROTOCOL_ARGV). WRITTEN, NOT LAUNCHED by its author.
    kind    adapter                                     arms     blocks                     T_FN   cap     worst (T_FN+100) x $0.001414
    cdev60  --adapter-root in ARMC_ROOTS, --expect-sha  trained  (20000, 30), (20060, 30)   2900   $4.25   $4.25 (4.242)
The adapter is the newest checkpoint-N under --adapter-root (one of /mnt/halo/checkpoints/interp-armc-s{1,2,3}-lora); run_guarded stops the
remaining blocks at (cap - $0.30 - $0.06) / rate; result.json is written after every block and whatever the child did.
    modal run round2/fullswing/armc/modal_armc_eval.py::preflight_main --adapter-root DIR [--require-adapter] [--expect-sha SHA]   (CPU)
    modal run round2/fullswing/armc/modal_armc_eval.py::main --adapter-root DIR --expect-sha SHA                                  (.spawn())"""
import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
FSW = HERE.parent
REPO = FSW.parents[1] if len(FSW.parents) > 1 else FSW   # container: module sits at /root
sys.path[:0] = [str(FSW), str(REPO / "round2" / "fullcap"), "/code"]
import full_eval_lib as E  # noqa: E402

KIND = "cdev60"
T_FN = {"cdev60": 2900}
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "TMPDIR": "/tmp", "HF_HUB_DISABLE_TELEMETRY": "1"}
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env(ENV)
         .add_local_dir(str(REPO / "competition" / "interp_env"), "/code/competition/interp_env", copy=True, ignore=["__pycache__", "tests"])
         .add_local_file(str(REPO / "round2" / "fullcap" / "fullcap_lib.py"), "/code/fullcap_lib.py", copy=True)
         .add_local_file(str(FSW / "full_eval_lib.py"), "/code/full_eval_lib.py", copy=True)
         .add_local_file(str(FSW / "eval_interp_anyseed.py"), "/code/eval_interp_anyseed.py", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("interp-armc-eval")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight: no gpu
KW = dict(gpu="H200", **KW0)


def check_args(adapter_root, expect_sha, require_sha=True):
    """Refuse before any spend: the root must be one of ARMC_ROOTS and, for the GPU run, --expect-sha must be given."""
    spec = E.require_kind(KIND)
    assert T_FN[KIND] == spec["t_fn"] and E.worst_case_usd(KIND) <= spec["cap_usd"] <= 10.0, f"spend literals of {KIND} do not hold"
    if adapter_root not in E.ARMC_ROOTS:
        raise ValueError(f"--adapter-root {adapter_root!r} is not one of {list(E.ARMC_ROOTS)}")
    if require_sha and not expect_sha:
        raise ValueError("cdev60 evaluates the final arm C adapter: pass --expect-sha (adapter_sha256 from the stage's train result.json)")
    return spec


@app.function(timeout=2900, **KW)
def eval_cdev60(launch: float, adapter_root: str, expect_sha: str) -> dict:
    return E.eval_body(KIND, launch, expect_sha, volume=volume, adapter_root=adapter_root)


@app.function(timeout=900, cpu=2.0, memory=8192, **KW0)
def preflight(adapter_root: str, require_adapter: bool, expect_sha: str) -> dict:
    rep = E.preflight_body(KIND, require_adapter, expect_sha, adapter_root=adapter_root)
    rep["T_FN"] = T_FN[KIND]
    rep["ok"] = bool(rep.get("ok") and T_FN[KIND] == E.ARMC_KINDS[KIND]["t_fn"])
    return rep


@app.local_entrypoint()
def preflight_main(adapter_root: str, require_adapter: bool = False, expect_sha: str = ""):
    check_args(adapter_root, expect_sha, require_sha=False)
    rep = preflight.remote(adapter_root, require_adapter, expect_sha)
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(adapter_root: str, expect_sha: str = ""):
    check_args(adapter_root, expect_sha)
    launch = time.time()
    call = eval_cdev60.spawn(launch, adapter_root, expect_sha)
    print(f"[armc-eval] spawned kind={KIND} adapter_root={adapter_root} launch={int(launch)} call_id {call.object_id}", flush=True)

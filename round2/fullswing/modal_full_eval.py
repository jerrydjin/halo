"""Modal app `interp-fullswing-eval`: the OFFICIAL competition/interp_env/eval_interp.py (screen, dagsample: through eval_interp_anyseed.py) on one H200,
every protocol flag explicit (full_eval_lib.PROTOCOL_ARGV), one function per kind so each timeout is a literal. WRITTEN, NOT LAUNCHED by its author.
    kind      adapter            arms           blocks                       T_FN   cap     worst (T_FN+100) x $0.001414
    dev30new  ckpt-50 (pinned)   base,trained   (20060, 30)                  2000   $2.97   $2.97
    sftdev60  SFT (--expect-sha) trained        (20000, 30), (20060, 30)     3300   $4.81   $4.81
    screen    SFT (--expect-sha) base,trained   (510000, 100) via launcher   6500   $9.34   $9.33
    dagsample ckpt-50 (pinned)   trained        (610013, 60) via launcher    1500   $2.27   $2.27 (2.2624)
    dagdev60  dagger (--expect-sha) trained     (20000, 30), (20060, 30)     2900   $4.25   $4.25 (4.242); block 2 skipped iff solved + 30 < 8
run_guarded stops the remaining blocks at (cap - $0.30 - $0.06) / rate; result.json is written after every block and whatever the child did.
    modal run round2/fullswing/modal_full_eval.py::preflight_main --kind dev30new [--require-adapter] [--expect-sha SHA]   (CPU, no GPU)
    modal run round2/fullswing/modal_full_eval.py::main --kind dev30new [--expect-sha SHA]                                  (.spawn())"""
import json, sys, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(REPO / "round2" / "fullcap"), "/code"]
import full_eval_lib as E  # noqa: E402

T_FN = {"dev30new": 2000, "sftdev60": 3300, "screen": 6500}
DAGGER_T_FN = {"dagsample": 1500, "dagdev60": 2900}
ALL_T_FN = {**T_FN, **DAGGER_T_FN}
VOL = "/mnt/halo"
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "TMPDIR": "/tmp", "HF_HUB_DISABLE_TELEMETRY": "1"}
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env(ENV)
         .add_local_dir(str(REPO / "competition" / "interp_env"), "/code/competition/interp_env", copy=True, ignore=["__pycache__", "tests"])
         .add_local_file(str(REPO / "round2" / "fullcap" / "fullcap_lib.py"), "/code/fullcap_lib.py", copy=True)
         .add_local_file(str(HERE / "full_eval_lib.py"), "/code/full_eval_lib.py", copy=True)
         .add_local_file(str(HERE / "eval_interp_anyseed.py"), "/code/eval_interp_anyseed.py", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("interp-fullswing-eval")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight uses exactly this (no gpu)
KW = dict(gpu="H200", **KW0)


@app.function(timeout=2000, **KW)
def eval_dev30new(launch: float, expect_sha: str) -> dict:
    return E.eval_body("dev30new", launch, expect_sha, volume=volume)


@app.function(timeout=3300, **KW)
def eval_sftdev60(launch: float, expect_sha: str) -> dict:
    return E.eval_body("sftdev60", launch, expect_sha, volume=volume)


@app.function(timeout=6500, **KW)
def eval_screen(launch: float, expect_sha: str) -> dict:
    return E.eval_body("screen", launch, expect_sha, volume=volume)


@app.function(timeout=1500, **KW)
def eval_dagsample(launch: float, expect_sha: str) -> dict:
    return E.eval_body("dagsample", launch, expect_sha, volume=volume)


@app.function(timeout=2900, **KW)
def eval_dagdev60(launch: float, expect_sha: str) -> dict:
    return E.eval_body("dagdev60", launch, expect_sha, volume=volume)


FUNCS = {"dev30new": eval_dev30new, "sftdev60": eval_sftdev60, "screen": eval_screen, "dagsample": eval_dagsample, "dagdev60": eval_dagdev60}


@app.function(timeout=900, cpu=2.0, memory=8192, **KW0)
def preflight(kind: str, require_adapter: bool, expect_sha: str) -> dict:
    rep = E.preflight_body(kind, require_adapter, expect_sha)
    rep["T_FN"] = ALL_T_FN.get(kind)
    rep["ok"] = bool(rep.get("ok") and ALL_T_FN.get(kind) == E.ALL_KINDS.get(kind, {}).get("t_fn"))
    return rep


@app.local_entrypoint()
def preflight_main(kind: str = "dev30new", require_adapter: bool = False, expect_sha: str = ""):
    E.require_kind(kind)
    rep = preflight.remote(kind, require_adapter, expect_sha)
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(kind: str, expect_sha: str = ""):
    spec = E.require_kind(kind)
    assert ALL_T_FN[kind] == spec["t_fn"] and E.worst_case_usd(kind) <= spec["cap_usd"] <= 10.0, f"spend literals of {kind} do not hold"
    if spec["adapter"] in ("sft", "dagger"):
        assert expect_sha, f"kind {kind} evaluates the {spec['adapter']} adapter: pass --expect-sha (adapter_sha256 from the train result.json)"
    launch = time.time()
    call = FUNCS[kind].spawn(launch, expect_sha)
    print(f"[fullswing-eval] spawned kind={kind} launch={int(launch)} call_id {call.object_id}", flush=True)

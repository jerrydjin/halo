"""PIVOT stage S3: staged evals on one H200 (Transformers+PEFT). NOT LAUNCHED. One app, four functions sharing one image (same as modal_r1.py's eval image):
  e0 (640 s)  adapter-only greedy L3-full screen            -> compared with the EXISTING greedy base ladder row (11/30 finished)
  e1 (3000 s) L3-full, 3 seeds x {base, adapter}, T=1.0
  e2 (3300 s) FULL task, one (arm, seed) pass, 2048/turn
  e3 (300 s)  regression check (scripts/regress.py unchanged)
Timeouts are literals; the launcher passes a deadline that must equal the table below; env is read only in the local entrypoint."""
import os, sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; CODE_ROOT = PIVOT.parent.parent
STAGES = {"e0": (640, 620), "e1": (3000, 2980), "e2": (3300, 3280), "e3": (300, 280), "e0_effort": (238, 226), "e0g": (1200, 1188)}  # name: (function timeout, deadline after launch)
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": "/tmp"}
base_img = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = (base_img.env(ENV)
         .add_local_dir(str(CODE_ROOT / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
         .add_local_dir(str(CODE_ROOT / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
         .add_local_dir(str(CODE_ROOT / "eval"), "/code/eval", copy=True, ignore=["__pycache__"])
         .add_local_dir(str(CODE_ROOT / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
         .add_local_file(str(CODE_ROOT / "round2" / "r2_second_pass.py"), "/code/round2/r2_second_pass.py", copy=True)
         .add_local_file(str(CODE_ROOT / "scripts" / "regress.py"), "/code/scripts/regress.py", copy=True)
         .add_local_file(str(HERE / "pivot_stage_eval.py"), "/code/pivot_stage_eval.py", copy=True)
         .add_local_file(str(HERE / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
         .add_local_file(str(PIVOT / "import_closure.py"), "/code/import_closure.py", copy=True)
         .add_local_file(str(HERE / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
         .add_local_file(str(HERE / "pivot_real_eval_preflight.py"), "/code/pivot_real_eval_preflight.py", copy=True)
         .add_local_file(str(HERE / "pivot_real_effort_preflight.py"), "/code/pivot_real_effort_preflight.py", copy=True)
         .add_local_dir(str(PIVOT / "tok"), "/code/tok", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-eval")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight uses exactly this (no gpu)
KW = dict(gpu="H200", **KW0)
PATHS = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]


@app.function(timeout=640, **KW)
def remote_e0(launch: float) -> dict:
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_l3("e0", ["adapter"], [0], 0.0, launch, 640, 620, volume)


@app.function(timeout=238, **KW)
def remote_e0_effort(launch: float) -> dict:
    """Base Mini only, efforts 0.2 then 0.1, same 30 L3 E0 items. Timeout is the $0.50-hard-cap ceiling (see amendment)."""
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_effort_probe([0.2, 0.1], launch, 238, 226, volume)


@app.function(timeout=1200, **KW)
def remote_e0g(launch: float) -> dict:
    """E0 for the offline-GRPO adapter: SAME 30 L3 items (seeds 20000-20029), greedy, effort 0.1, 2,048 tokens, adapter pass FIRST then base pass in ONE load.
    Timeout sized for COMPLETION of both full 2,048-token passes (E0 actuals: load ~46 s, one pass ~500 s => ~1,050 s), then checked against the cap (see amendment)."""
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_l3("e0g", ["adapter", "base"], [0], 0.0, launch, 1200, 1188, volume, ckpt=E.CKPT_GRPO)


@app.function(timeout=3000, **KW)
def remote_e1(launch: float) -> dict:
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_l3("e1", ["base", "adapter"], [0, 1, 2], 1.0, launch, 3000, 2980, volume)


@app.function(timeout=3300, **KW)
def remote_e2(launch: float, arm: str, seed: int) -> dict:
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_full(arm, seed, launch, 3300, 3280, volume)


@app.function(timeout=300, **KW)
def remote_e3(launch: float) -> dict:
    sys.path[:0] = PATHS; import pivot_stage_eval as E
    return E.run_regress(launch, 300, 280, volume)


@app.function(timeout=240, cpu=1.0, memory=3072, **KW0)
def preflight(stage: str, dl: int) -> dict:
    """CPU twin of the eval functions: same image/volumes/spec, trivial body. UNTESTED ON MODAL until its first use (must pass before any eval launch)."""
    sys.path[:0] = PATHS
    import pivot_modal_lib as L, import_closure as IC, pivot_stage_eval as E
    rep = L.preflight_report(["numpy", "torch", "transformers", "peft", "toy", "scorer", "build_ladder", "ladder_score", "second_pass", "r2_second_pass",
                              "run_eval", "regress", "thinking", "verifiers", "report", "pivot_stage_eval", "pivot_modal_lib", "import_closure"],
                             extra_paths=["/code/scripts/regress.py", "/code/pivot_stage_eval.py", "/code/pivot_modal_lib.py", "/code/import_closure.py", "/code/pivot_real_effort_preflight.py"])
    rep["args"] = {"stage": stage, "dl": dl, "match": stage in STAGES and dl == STAGES[stage][1]}
    rep["import_closure"] = IC.preflight_closure(["pivot_stage_eval", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_eval_preflight", "pivot_real_effort_preflight"], list(dict.fromkeys(PATHS + sys.path)))
    rep["stage_twin"] = E.stage_twin()
    import tempfile, pivot_real_eval_preflight as ER
    rep["real_scorer"] = ER.eval_real_preflight(tempfile.mkdtemp(prefix="pf_e0_"))
    import pivot_real_effort_preflight as EP
    rep["effort_render"] = EP.effort_render_preflight()
    rep["effort_twin"] = E.effort_twin()
    rep["e0g_twin"] = E.e0g_twin()
    ok_parts = [rep["ok"], rep["args"]["match"], rep["import_closure"].get("ok"), rep["stage_twin"].get("ok"),
                rep["real_scorer"].get("ok"), rep["effort_render"].get("ok"), rep["effort_twin"].get("ok"), rep["e0g_twin"].get("ok")]
    # e0_effort is a new entrypoint: the effort render/twin must pass. Existing e0/e1/e2/e3 also run them (cheap, $0 on this CPU box / Modal CPU).
    rep["ok"] = all(ok_parts)
    return rep


def _parse():
    stage = os.environ.get("PIVOT_STAGE", ""); launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0"))
    assert stage in STAGES, "PIVOT_STAGE must be e0|e1|e2|e3|e0_effort|e0g"
    assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == STAGES[stage][1], "launcher deadline != hard-coded deadline"
    arm = os.environ.get("PIVOT_ARM", "base"); seed = int(os.environ.get("PIVOT_SEED", "0")); assert arm in ("base", "adapter") and 0 <= seed <= 2
    return stage, launch, arm, seed


@app.local_entrypoint()
def preflight_main():
    import json
    stage, _, _, _ = _parse(); rep = preflight.remote(stage, STAGES[stage][1])
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"): sys.exit(1)


@app.local_entrypoint()
def main():
    stage, launch, arm, seed = _parse()
    call = {"e0": lambda: remote_e0.spawn(launch), "e0_effort": lambda: remote_e0_effort.spawn(launch), "e0g": lambda: remote_e0g.spawn(launch), "e1": lambda: remote_e1.spawn(launch), "e2": lambda: remote_e2.spawn(launch, arm, seed), "e3": lambda: remote_e3.spawn(launch)}[stage]()
    print(f"[pivot] spawned {stage} {arm} {seed} call_id {call.object_id}", flush=True)

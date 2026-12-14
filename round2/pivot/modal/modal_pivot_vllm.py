"""PIVOT stages S0 (probe) and S1 (sampling) on one H200 with vLLM. NOT LAUNCHED except as approved. Launched only by run_pivot.sh (one detached `modal run` per stage).
House rules: all timeouts hard-coded (nothing that shapes the Modal definitions reads env vars; env is read only in the local entrypoints),
fn.spawn() only for GPU functions, retries=0, max_containers=1, in-container deadline (spawn + DL - 12) + watchdog thread, periodic volume.commit(),
local setsid watchdog in run_pivot.sh runs `modal app stop --yes` at spawn + DL + 12.
Image: vLLM nightly pinned by commit. Its Python lives under /opt/uv/python with no `python` on PATH, so Modal could not detect it (S0 attempt 1).
PY_MODE "symlink": a build layer puts the interpreter that owns the `vllm` CLI on PATH (python, python3). PY_MODE "add_python": Modal's own Python 3.12 + runtime deps
(vLLM then runs as a subprocess in its own interpreter). The CPU preflight (`preflight_main`, same image + same function spec minus the GPU) must pass before any GPU spawn."""
import os, sys, time
from pathlib import Path
import modal

PY_MODE = "symlink"                                      # hard-coded; "add_python" is the CPU-tested fallback
HERE = Path(__file__).resolve().parent                   # .../round2/pivot/modal
PIVOT = HERE.parent                                      # .../round2/pivot
CODE_ROOT = PIVOT.parent.parent                          # halo-staging (interp/, hcr/, ladder/, round2/)
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
STAGES = {  # name: function timeout, deadline seconds after SPAWN, server-ready deadline, config
    "probe": {"name": "probe", "fn_timeout": 710, "dl": 690, "p0_s": 330, "pool": "probe", "n_items": 40, "k": 4, "full_pool": "probe_full",
              "n_full": 4, "concurrency": 128, "adaptive": False, "preseed": None},
    "sample": {"name": "sample", "fn_timeout": 3005, "dl": 2993, "p0_s": 420, "pool": "main", "n_items": 2400, "k": 4, "full_pool": "main_full",
               "n_full": 60, "concurrency": 128, "adaptive": True, "preseed": "probe", "full_gate_from": "probe"},
}
assert (STAGES["probe"]["fn_timeout"], STAGES["sample"]["fn_timeout"]) == (710, 3005)   # must equal the literal timeouts in the decorators below

# Put the interpreter that owns `vllm` on PATH. Shebang of the vllm script first; fall back to the uv-installed python. Build fails (CPU, cheap) if it has no vllm.
SYMLINK_PY = ("set -e; P=$(head -1 $(which vllm) | sed -e 's/^#!//' -e 's/ .*//'); "
              "case \"$P\" in ''|/usr/bin/env*) P=$(ls /opt/uv/python/*/bin/python3 2>/dev/null | head -1);; esac; "
              "[ -x \"$P\" ] || P=$(find /opt/uv/python -name 'python3.*' -path '*/bin/*' -type f 2>/dev/null | head -1); "
              "echo vllm-interpreter=$P; test -x \"$P\"; ln -sf \"$P\" /usr/local/bin/python; ln -sf \"$P\" /usr/local/bin/python3; "
              "python --version; python -c \"import importlib.util as u; assert u.find_spec('vllm') and u.find_spec('transformers') and u.find_spec('numpy')\"")
_base = modal.Image.from_registry(VLLM_IMAGE, add_python="3.12") if PY_MODE == "add_python" else modal.Image.from_registry(VLLM_IMAGE)
_base = _base.uv_pip_install("numpy", "transformers", "tokenizers") if PY_MODE == "add_python" else _base.run_commands(SYMLINK_PY)
image = (_base.entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "TOKENIZERS_PARALLELISM": "false", "VLLM_LOGGING_LEVEL": "INFO"})
         .add_local_dir(str(CODE_ROOT / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
         .add_local_dir(str(CODE_ROOT / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
         .add_local_dir(str(CODE_ROOT / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
         .add_local_file(str(CODE_ROOT / "round2" / "r2_second_pass.py"), "/code/round2/r2_second_pass.py", copy=True)
         .add_local_file(str(PIVOT / "deps" / "interp_splits.py"), "/code/scripts/interp_splits.py", copy=True)
         .add_local_file(str(PIVOT / "deps" / "items.json"), "/code/ladder/items.json", copy=True)
         .add_local_dir(str(PIVOT), "/code/round2/pivot", copy=True, ignore=["__pycache__", "modal", "filtered", "DRYRUN*", "*.md", "*.txt", "configs"])
         .add_local_dir(str(HERE), "/code/round2/pivot/modal", copy=True, ignore=["__pycache__"]))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-vllm")
KW = dict(volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10, image=image)   # the preflight uses exactly this spec (no gpu)
GPU = dict(gpu="H200", **KW)
TOKDIR = "/code/round2/pivot/tok"
PATHS = ["/code/interp", "/code/ladder", "/code/round2", "/code/round2/pivot", "/code/round2/pivot/modal", "/code/hcr", "/code/scripts"]


def _body(stage: str, launch: float) -> dict:
    sys.path[:0] = PATHS
    import pivot_stage_vllm as S
    res = S.run_stage(STAGES[stage], launch, volume=volume)
    volume.commit()
    return {k: res.get(k) for k in ("stage", "verdict", "P0_server_ready", "server_ready_since_launch", "gates", "totals", "sampling",
                                    "since_launch_s", "deadline_hit", "preseeded_counted", "contamination")}


@app.function(timeout=710, **GPU)
def remote_probe(launch: float) -> dict:
    return _body("probe", launch)


@app.function(timeout=3005, **GPU)
def remote_sample(launch: float) -> dict:
    return _body("sample", launch)


@app.function(timeout=240, cpu=1.0, memory=3072, **KW)
def preflight(stage: str, dl: int) -> dict:
    """CPU twin: same image, same volumes/retries/startup spec; trivial body. Checks Python detection (it ran), imports, volume, vllm CLI flags,
    the scorer modules, and runs the REAL stage body (run_stage) end to end against a local fake completions server (no GPU, no model)."""
    sys.path[:0] = PATHS
    import pivot_modal_lib as L, import_closure as IC, pivot_stage_vllm as S, time as _t
    extras = ["/code/round2/pivot/pivot_seeds.json", TOKDIR + "/tokenizer.json", TOKDIR + "/chat_template.jinja",
              "/code/scripts/interp_splits.py", "/code/ladder/items.json"]
    rep = L.preflight_report(["numpy", "transformers", "tokenizers", "vllm", "toy", "scorer", "iprotocol", "loop", "build_ladder", "ladder_score", "second_pass",
                              "r2_second_pass", "toy_scaled", "interp_splits", "pivot_seeds", "pivot_items", "pivot_sample", "pivot_filter", "pivot_stage_vllm"],
                             extra_paths=extras)
    rep["args"] = {"stage": stage, "dl": dl, "table_dl": STAGES[stage]["dl"], "match": dl == STAGES[stage]["dl"]}
    rep["vllm_flags"] = L.vllm_cli_has_flags([a for a in L.VLLM_CMD if a.startswith("--")])
    rep["import_closure"] = IC.preflight_closure(["pivot_stage_vllm", "pivot_seeds", "pivot_filter", "pivot_modal_lib"], PATHS)
    t0 = _t.time()
    port = 18771 if stage == "probe" else 18772
    twin = S.stage_twin(stage, STAGES, TOKDIR, f"/tmp/pf_{stage}", port)
    twin["secs"] = round(_t.time() - t0, 1)
    # the sample twin MUST go through contamination_check (not the probe path)
    if stage == "sample" and not twin.get("has_contamination"): twin["ok"] = False
    if stage == "probe" and not twin.get("has_gates"): twin["ok"] = False
    rep["stage_twin"] = twin
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and rep["vllm_flags"].get("ok") and rep["import_closure"].get("ok") and twin.get("ok"))
    return rep


def _parse():
    stage = os.environ.get("PIVOT_STAGE", ""); dl = float(os.environ.get("PIVOT_DEADLINE_S", "0"))
    assert stage in STAGES, "PIVOT_STAGE must be probe|sample"
    assert dl == STAGES[stage]["dl"], "launcher deadline != hard-coded deadline"
    return stage, int(dl)


@app.local_entrypoint()
def main():
    stage, _ = _parse()
    launch = time.time()      # the entrypoint runs AFTER the image is built: in-container deadline and watchdog are anchored at spawn
    call = {"probe": remote_probe, "sample": remote_sample}[stage].spawn(launch)      # spawn, never .remote()
    print(f"[pivot] spawned {stage} call_id {call.object_id}", flush=True)


@app.local_entrypoint()
def preflight_main():
    import json
    stage, dl = _parse()
    rep = preflight.remote(stage, dl)                      # CPU only, attached, <= 180 s
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"): sys.exit(1)

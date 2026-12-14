"""Modal app `interp-fullcap`: the OFFICIAL competition/interp_env/eval_interp.py at a per-turn cap of 2,048 (later 1,024), base vs
GRPO checkpoint-50 in one model load on one H200. Same targets and protocol as the manifest eval_command except `--repeats 1 --seed 0`
(pass 0 = the round-1 sampling seeds): the manifest's --repeats 3 does not fit the budget at this cap.
Spend guards: (1) function timeout T_FN = 6,500 s, worst case (6500 + 100) x $0.001414 = $9.33 < $9.50; (2) run_guarded SIGTERMs the
eval at guard_trip_s() (~6,464 s, est. $9.20) and SIGKILLs 15 s later; (3) --deadline-s 0 (no per-pass deadline, per Andrej 2026-12-08): no episode is cut by a deadline; if the $9.50 guard trips the run is flagged incomplete.
Only cap 2,048 can be launched; 1,024 and 4,096 wait for Jerry."""
import importlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), "/code"]
import fullcap_lib as L  # noqa: E402

T_FN = 6500
DEADLINE_BY_CAP = {2048: 0}   # 0 = eval_interp's own 'no per-pass deadline': no episode is ever cut by a deadline; only the $9.50 run_guarded trip can end the run. 1,024 and 4,096 wait for Jerry.
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"   # pins.json adapter.runtime_path
VOL = "/mnt/halo"
RUN_ROOT = "/mnt/halo/fullcap"
HF_SNAPSHOTS = "/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots"
EVAL_OUT = "/tmp/fullcap_eval_out"
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "TMPDIR": "/tmp", "HF_HUB_DISABLE_TELEMETRY": "1"}
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env(ENV)
         .add_local_dir(str(REPO / "competition" / "interp_env"), "/code/competition/interp_env", copy=True, ignore=["__pycache__", "tests"])
         .add_local_file(str(HERE / "fullcap_lib.py"), "/code/fullcap_lib.py", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("interp-fullcap")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight uses exactly this (no gpu)
KW = dict(gpu="H200", **KW0)


def _commit(vol):
    try:
        vol.commit()
    except Exception as e:  # noqa: BLE001 - a failed periodic commit must not kill the run; the final commit retries
        print("[fullcap] commit failed", type(e).__name__, flush=True)


def _commit_loop(stop):
    while not stop.wait(30):
        _commit(volume)


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def _arm_summary(metrics):
    arms = (metrics or {}).get("arms") or {}
    return {arm: [{k: p.get(k) for k in ("repeat", "seconds", "solved", "n", "oom", "skipped_deadline_turns")} for p in a.get("per_repeat", [])]
            for arm, a in arms.items()}


@app.function(timeout=6500, **KW)
def remote_eval(cap: int, launch: float) -> dict:
    run_dir = Path(RUN_ROOT) / f"cap{cap}_{int(launch)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    res = {"cap": cap, "launch": launch, "run_dir": str(run_dir)}
    if cap not in DEADLINE_BY_CAP:
        res["error"] = f"cap {cap} not in {sorted(DEADLINE_BY_CAP)}"
        _write_json(run_dir / "result.json", res); _commit(volume)
        return res
    adapter = L.verify_adapter(CKPT50)
    res["adapter"] = adapter
    res["adapter_sha256"] = adapter.get("sha256")
    res["eval_interp_sha256"] = L.file_sha256(L.EVAL_SCRIPT) if os.path.isfile(L.EVAL_SCRIPT) else None
    if not adapter["ok"]:
        res["error"] = "adapter check failed; model not loaded"
        _write_json(run_dir / "result.json", res); _commit(volume)
        return res
    cmd = L.build_eval_cmd(cap, DEADLINE_BY_CAP[cap], CKPT50, EVAL_OUT)
    res["argv"] = cmd
    stop = threading.Event()
    threading.Thread(target=_commit_loop, args=(stop,), daemon=True).start()
    try:
        res.update(L.run_guarded(cmd, trip_s=L.guard_trip_s(), log_path=str(run_dir / "eval.log"), env=L.child_env()))
    except Exception as e:  # noqa: BLE001 - result.json is written whatever happened to the child
        res["error"] = f"run_guarded raised {type(e).__name__}: {str(e)[:300]}"
    finally:
        stop.set()
        try:
            if os.path.isdir(EVAL_OUT):
                shutil.copytree(EVAL_OUT, run_dir / "eval_out", dirs_exist_ok=True)
            got = L.collect_outputs(EVAL_OUT)
            res["outputs_missing"] = got["missing"]
            res["arms"] = _arm_summary(got["metrics"])
            res["metrics_complete"] = (got["metrics"] or {}).get("complete")
            records = {arm: v["records"] for arm, v in got["arms"].items() if v["records"] is not None}
            _write_json(run_dir / "turn_tokens.json", L.turn_token_table(records))
        except Exception as e:  # noqa: BLE001
            res["collect_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        _write_json(run_dir / "result.json", res)
        _commit(volume)
    return res


@app.function(timeout=300, cpu=2.0, memory=8192, **KW0)
def preflight(cap: int) -> dict:
    """CPU twin of remote_eval: same image/volume/KW0, no GPU. Reports, never raises."""
    rep = {"cap": cap, "imports": {}, "paths": {}}
    for m in ("torch", "transformers", "peft", "numpy"):
        try:
            rep["imports"][m] = str(getattr(importlib.import_module(m), "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            rep["imports"][m] = "FAIL " + repr(e)[:160]
    for p in (L.EVAL_SCRIPT, "/code/fullcap_lib.py"):
        rep["paths"][p] = os.path.isfile(p)
    try:
        rep["multimodal_loader"] = hasattr(importlib.import_module("transformers"), "AutoModelForMultimodalLM")
    except Exception as e:  # noqa: BLE001
        rep["multimodal_loader"] = False; rep["multimodal_loader_error"] = repr(e)[:160]
    rep["adapter"] = L.verify_adapter(CKPT50)
    snaps = sorted(os.listdir(HF_SNAPSHOTS)) if os.path.isdir(HF_SNAPSHOTS) else []
    rep["hf_cache"] = {"snapshots": snaps, "has_pinned_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9" in snaps,
                       "warning": None if snaps else "no Inkling-2-Mini snapshot in the volume HF cache; the GPU run downloads it"}
    known = cap in DEADLINE_BY_CAP
    rep["cap_allowed"] = known
    if known:
        argv = L.build_eval_cmd(cap, DEADLINE_BY_CAP[cap], CKPT50, "/tmp/pf_out")
        rep["argv"] = argv
        try:
            r = subprocess.run(argv + ["--dry-run"], capture_output=True, text=True, timeout=180, env=L.child_env(), check=False)
            rep["dry_run"] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-1500:]}
        except Exception as e:  # noqa: BLE001
            rep["dry_run"] = {"rc": None, "error": repr(e)[:300]}
    rep["wrapper_twin"] = L.wrapper_twin()
    rep["literals"] = {"T_FN": T_FN, "DEADLINE_BY_CAP": DEADLINE_BY_CAP, "CKPT50": CKPT50, "RATE": L.RATE, "OVERHEAD_USD": L.OVERHEAD_USD,
                       "HARD_STOP_USD": L.HARD_STOP_USD, "guard_trip_s": round(L.guard_trip_s(), 1),
                       "worst_case_usd": round((T_FN + 100) * L.RATE, 4), "adapter_sha256_pinned": L.ADAPTER_SHA256}
    rep["ok"] = bool(known and all(not v.startswith("FAIL") for v in rep["imports"].values()) and all(rep["paths"].values())
                     and rep["multimodal_loader"] and rep["adapter"]["ok"] and rep["dry_run"].get("rc") == 0 and rep["wrapper_twin"]["ok"])
    return rep


@app.local_entrypoint()
def preflight_main(cap: int = 2048):
    rep = preflight.remote(cap)
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(cap: int = 2048):
    launch = time.time()
    assert cap in DEADLINE_BY_CAP, f"cap {cap} not allowed; allowed {sorted(DEADLINE_BY_CAP)}"
    call = remote_eval.spawn(cap, launch)
    print(f"[fullcap] spawned cap={cap} call_id {call.object_id}", flush=True)

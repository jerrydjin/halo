"""Modal app `l3-smoke`: run the manifest's finetune.eval_command (competition/submission.yaml) exactly as written, from a clean checkout
at /checkout, with one substitution: the adapter placeholder -> the ckpt-50 adapter on the halo-runs volume.
preflight() (CPU) dry-runs the substituted command and checks adapter, base snapshot and imports; smoke() (one H200) runs it for real.
Spend guard: function timeout 2,680 s, in-process SIGTERM of the eval's process group at 2,640 s (SIGKILL 15 s later);
worst case (2680 + 100) x $0.001414/s = $3.93 < $4. The checkout is the sibling `checkout/` directory (build it with make_checkout.sh)."""
import hashlib
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

# yaml is imported lazily inside build_command(): the local Modal client environment has no pyyaml, the container image does.

HERE = Path(__file__).resolve().parent
CHECKOUT_LOCAL = HERE / "checkout"
CHECKOUT = "/checkout"
MANIFEST = "/checkout/competition/submission.yaml"
PLACEHOLDER = "TODO-HF-ORG/TODO-ADAPTER-NAME"
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
ADAPTER_SHA256 = "11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598"
BASE_SNAPSHOTS = "/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
STAGING = "/workspace/halo-staging"
RUN_ROOT = "/mnt/halo/l3smoke"
EVAL_OUT = "/tmp/halo-l3-eval"            # l3_eval.py's default --out; the command does not pass --out
RATE = 0.001414                            # $/s, H200
GUARD_TRIP_S = 2640
KILL_GRACE_S = 15
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "TMPDIR": "/tmp", "HF_HUB_DISABLE_TELEMETRY": "1"}

image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env(ENV)
         .add_local_dir(str(CHECKOUT_LOCAL), CHECKOUT, copy=True, ignore=[".git", "**/__pycache__", "**/*.pyc"]))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("l3-smoke")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)
KW = dict(gpu="H200", **KW0)


def _sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return {"unreadable": f"{type(e).__name__}: {str(e)[:200]}"} if Path(path).exists() else None


def _commit():
    try:
        volume.commit()
    except Exception as e:  # noqa: BLE001 - a failed periodic commit must not kill the run; the final commit retries
        print("[l3smoke] commit failed", type(e).__name__, flush=True)


def require_no_staging():
    """Raises if the staging tree exists: the smoke must prove the command needs only the clean checkout."""
    if os.path.exists(STAGING):
        raise RuntimeError(f"{STAGING} exists in the container; the smoke must run without it")


def build_command():
    """Returns (command, info): the manifest's eval_command with the placeholder replaced once by CKPT50, and the shas around it.
    Raises if the placeholder does not occur exactly once or the command does not end with `--seeds 3`."""
    import yaml  # noqa: PLC0415 - lazy: absent in the local client env
    original = yaml.safe_load(Path(MANIFEST).read_text())["finetune"]["eval_command"]
    count = original.count(PLACEHOLDER)
    if count != 1:
        raise RuntimeError(f"placeholder {PLACEHOLDER} occurs {count} times in eval_command, expected exactly 1")
    if not original.endswith("--seeds 3"):
        raise RuntimeError(f"eval_command does not end with `--seeds 3`: ...{original[-60:]!r}")
    command = original.replace(PLACEHOLDER, CKPT50, 1)
    if command.count(CKPT50) != 1 or command.replace(CKPT50, PLACEHOLDER, 1) != original:
        raise RuntimeError("substitution changed more than the placeholder")
    return command, {"sha256_before": _sha256_text(original), "sha256_after": _sha256_text(command), "substitution_count": count,
                     "seeds_3": "--seeds 3" in original, "adapter": CKPT50}


def check_adapter():
    cfg = Path(CKPT50) / "adapter_config.json"
    weights = Path(CKPT50) / "adapter_model.safetensors"
    got = _sha256_file(weights) if weights.is_file() else None
    return {"dir": os.path.isdir(CKPT50), "adapter_config": cfg.is_file(), "sha256": got, "sha256_pinned": ADAPTER_SHA256,
            "ok": cfg.is_file() and got == ADAPTER_SHA256}


def check_base_snapshot():
    snaps = sorted(os.listdir(BASE_SNAPSHOTS)) if os.path.isdir(BASE_SNAPSHOTS) else []
    return {"snapshots": snaps, "ok": BASE_REVISION in snaps}


def _copy_out(run_dir):
    if os.path.isdir(EVAL_OUT):
        shutil.copytree(EVAL_OUT, run_dir / "out", dirs_exist_ok=True)


def _tee(pipe, log):
    for line in iter(pipe.readline, b""):
        log.write(line)
        log.flush()
        sys.stdout.buffer.write(line)
        sys.stdout.flush()


def _sync_loop(stop, run_dir):
    while not stop.wait(30):
        try:
            _copy_out(run_dir)
        except OSError as e:
            print("[l3smoke] copy failed", type(e).__name__, flush=True)
        _commit()


def run_guarded(command, log_path):
    """Runs `bash -c command` in its own process group, cwd /checkout, output streamed to log_path and stdout.
    SIGTERMs the group at GUARD_TRIP_S of elapsed time and SIGKILLs it KILL_GRACE_S later. Returns rc, elapsed, tripped."""
    t0 = time.monotonic()
    tripped = False
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(["bash", "-c", command], cwd=CHECKOUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True)
        tee = threading.Thread(target=_tee, args=(proc.stdout, log), daemon=True)
        tee.start()
        while proc.poll() is None:
            if not tripped and time.monotonic() - t0 >= GUARD_TRIP_S:
                tripped = True
                print(f"[l3smoke] guard tripped at {time.monotonic() - t0:.0f}s: SIGTERM process group", flush=True)
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(KILL_GRACE_S)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            time.sleep(1)
        tee.join(10)
    return {"rc": proc.returncode, "elapsed": round(time.monotonic() - t0, 1), "tripped": tripped}


@app.function(timeout=2680, **KW)
def smoke(run: str) -> dict:
    os.chdir(CHECKOUT)
    run_dir = Path(RUN_ROOT) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    res = {"run": run, "run_dir": str(run_dir), "rc": None, "elapsed": None, "tripped": False}
    stop = threading.Event()
    try:
        require_no_staging()
        command, info = build_command()
        res.update(info)
        (run_dir / "command.txt").write_text(command)
        _commit()
        threading.Thread(target=_sync_loop, args=(stop, run_dir), daemon=True).start()
        res.update(run_guarded(command, run_dir / "eval.log"))
    except Exception as e:  # noqa: BLE001 - result.json is written whatever happened
        res["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    finally:
        stop.set()
        try:
            _copy_out(run_dir)
        except OSError as e:
            res["copy_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        res["log_json"] = _read_json(Path(EVAL_OUT) / "log.json")
        res["summary_json"] = _read_json(Path(EVAL_OUT) / "summary.json")
        res["usd_est"] = round(((res["elapsed"] or 0) + 100) * RATE, 3)
        _write_json(run_dir / "result.json", res)
        _commit()
    return res


@app.function(timeout=900, cpu=2.0, memory=8192, **KW0)
def preflight() -> dict:
    """CPU twin of smoke(): same image, volume and KW0, no GPU. Reports, never raises."""
    os.chdir(CHECKOUT)
    rep = {"staging_absent": not os.path.exists(STAGING), "imports": {}}
    for m in ("torch", "transformers", "peft"):
        try:
            rep["imports"][m] = str(getattr(importlib.import_module(m), "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            rep["imports"][m] = "FAIL " + repr(e)[:160]
    try:
        command, info = build_command()
        rep["command"] = info
        r = subprocess.run(["bash", "-c", command + " --dry-run"], cwd=CHECKOUT, capture_output=True, text=True, timeout=600, check=False)
        out = r.stdout + r.stderr
        rep["dry_run"] = {"rc": r.returncode, "dryrun_ok": "DRYRUN_OK" in out and "DRYRUN_FAIL" not in out, "tail": out[-2000:]}
    except Exception as e:  # noqa: BLE001
        rep["command_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        rep["dry_run"] = {"rc": None, "dryrun_ok": False}
    rep["adapter"] = check_adapter()
    rep["base_snapshot"] = check_base_snapshot()
    rep["literals"] = {"timeout_s": 2680, "guard_trip_s": GUARD_TRIP_S, "kill_grace_s": KILL_GRACE_S, "rate": RATE,
                       "worst_case_usd": round((2680 + 100) * RATE, 2)}
    rep["ok"] = bool(rep["staging_absent"] and "command" in rep and rep["dry_run"]["rc"] == 0 and rep["dry_run"]["dryrun_ok"]
                     and all(not v.startswith("FAIL") for v in rep["imports"].values())
                     and rep["adapter"]["ok"] and rep["base_snapshot"]["ok"])
    return rep


@app.local_entrypoint()
def preflight_main():
    rep = preflight.remote()
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def smoke_main():
    """Launch detached: `modal run --detach round2/l3smoke/modal_l3_smoke.py::smoke_main`."""
    run = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    call = smoke.spawn(run)
    print(f"[l3smoke] spawned run={run} call_id {call.object_id} -> {RUN_ROOT}/{run}", flush=True)

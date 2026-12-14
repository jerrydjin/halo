"""Offline-GRPO stage body (Halo 1.3.0 scripts/training/grpo/offline.py + health gate + deadline stop-and-save). CPU-importable; the subprocess command is injectable for tests."""
import hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
import pivot_modal_lib as L

DATA_IMG = "/workspace/grpo_data/grpo_offline_dataset.jsonl"
OUT_CKPT = "/mnt/halo/checkpoints/interp-pivot-grpo-lora"
OUT = "/mnt/halo/pivot/grpo"
STOP_MARGIN_S = 50      # training stops (and saves) this long before the stage deadline; one step is ~10-20 s, an adapter save a few s
MIN_STEPS = 20


def prepare_config(src, dst, data=DATA_IMG, out=OUT_CKPT):
    import yaml
    c = yaml.safe_load(Path(src).read_text()); c["dataset"] = [data]; c["output_dir"] = out
    Path(dst).write_text(yaml.safe_dump(c, sort_keys=False)); return c


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_grpo(launch, fn_timeout, dl, volume=None, data=DATA_IMG, expect_sha=None, expect_rows=None, cmd=None, cfg_src="/workspace/grpo.yaml", cfg_dst="/workspace/grpo_run.yaml",
             out_dir=OUT, ckpt=OUT_CKPT, exit_fn=None, gate_cfg="/workspace/competition/configs/grpo_health_gate_pivot.yaml", wrapper="/workspace/code/train_grpo_with_gate.py"):
    t_fn = time.time(); deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": "grpo", "boot_s_since_launch": round(t_fn - launch, 1)}
    def done(v):
        res["verdict"] = v; res["since_launch_s"] = round(time.time() - launch, 1); (out / "result.json").write_text(json.dumps(res, indent=1)); return res
    if not Path(data).is_file(): return done("REFUSED_dataset_missing")
    n_rows = sum(1 for _ in open(data)); res["rows"] = n_rows; res["dataset_sha256"] = sha256(data)
    if expect_sha and res["dataset_sha256"] != expect_sha: return done("REFUSED_dataset_sha_mismatch")
    if expect_rows and n_rows != expect_rows: return done("REFUSED_row_count_mismatch")
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    try:
        prepare_config(cfg_src, cfg_dst, data, ckpt)
        env = dict(os.environ); env["HALO_SFT_HEALTH_GATE"] = gate_cfg; env["PIVOT_GRPO_OUT"] = str(out); env["PIVOT_GRPO_STOP_TS"] = str(deadline_end - STOP_MARGIN_S)
        cmd = cmd or [sys.executable, wrapper, cfg_dst]
        t0 = time.time(); lines = []
        p = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        def watch():
            while p.poll() is None:
                if time.time() > deadline_end - 15: res["deadline_kill"] = True; p.terminate(); return
                time.sleep(2)
        threading.Thread(target=watch, daemon=True).start()
        with open(out / "grpo_stdout.txt", "w") as f:
            for line in p.stdout:
                f.write(line); lines.append(line.rstrip())
                if any(k in line for k in ("[grpo]", "train_runtime", "health_gate", "Error", "Traceback", "drop_degenerate", "OutOfMemory")): print("[g]", round(time.time() - t0, 1), line.rstrip()[:260], flush=True)
        rc = p.wait(); res.update(grpo_rc=rc, grpo_wall_s=round(time.time() - t0, 1), tail=lines[-15:], summary=[l for l in lines if "train_runtime" in l][-2:],
                                  deadline_stop=(out / "DEADLINE_HIT").is_file())
        ck = sorted(Path(ckpt).rglob("adapter_config.json"), key=lambda x: x.stat().st_mtime) if Path(ckpt).exists() else []
        res["adapter"] = str(ck[-1].parent) if ck else None
        mp = out / "grpo_metrics.json"; met = json.loads(mp.read_text()) if mp.is_file() else {}
        sys.path[:0] = [str(Path(wrapper).parent)]
        import grpo_callbacks as C
        res["metrics_summary"] = {"n_logged": len(met.get("logs", [])), "peak_mem_gib": met.get("peak_mem_gib"), "train_wall_s": met.get("train_wall_s")}
        res["health"] = C.grpo_health_verdict(met, min_steps=MIN_STEPS) if met else None
        if rc == 2: v = "GATE_ABORT_rc2"
        elif rc == 0 and res["adapter"] and not res.get("deadline_kill"): v = "TRAINED_HEALTHY" if (res["health"] and res["health"]["ok"]) else "TRAINED_UNHEALTHY"
        else: v = "FAILED"
        return done(v)
    finally:
        guard.close()


def stage_twin(cfg_src, work, wrapper):
    """Run the REAL run_grpo body: refusal paths (missing / wrong sha / wrong rows), a fake healthy training command, a fake unhealthy one, a gate-abort (rc 2) and a crash. No model."""
    import sys, time
    data = os.path.join(work, "grpo.jsonl"); sha = None
    kw = dict(launch=time.time(), fn_timeout=120, dl=120, data=data, out_dir=os.path.join(work, "out"), ckpt=os.path.join(work, "ckpt"),
              exit_fn=lambda c: None, cfg_src=cfg_src, cfg_dst=os.path.join(work, "run.yaml"), wrapper=wrapper)
    out = {}
    out["missing"] = run_grpo(**kw)["verdict"] == "REFUSED_dataset_missing"
    open(data, "w").write("\n".join('{"a":1}' for _ in range(5)))
    out["bad_sha"] = run_grpo(expect_sha="0" * 64, **kw)["verdict"] == "REFUSED_dataset_sha_mismatch"
    out["bad_rows"] = run_grpo(expect_rows=7, **kw)["verdict"] == "REFUSED_row_count_mismatch"
    healthy = ("import json,os,pathlib; o=pathlib.Path(os.environ['PIVOT_GRPO_OUT']); c=pathlib.Path(" + repr(os.path.join(work, "ckpt")) + ")/'checkpoint-50'; c.mkdir(parents=True,exist_ok=True); (c/'adapter_config.json').write_text('{}');"
               "logs=[{'step':i+1,'loss':0.1-0.002*i,'positive/logps_mean':-0.5+0.01*i,'negative/logps_mean':-0.6-0.01*i} for i in range(30)]; (o/'grpo_metrics.json').write_text(json.dumps({'logs':logs,'step_times':[20]+[12]*29,'peak_mem_gib':70})); print('[grpo] ok')")
    r = run_grpo(cmd=[sys.executable, "-c", healthy], **kw); out["healthy"] = r["verdict"] == "TRAINED_HEALTHY" and r["health"]["ok"]
    sick = healthy.replace("'peak_mem_gib':70", "'peak_mem_gib':130")
    r = run_grpo(cmd=[sys.executable, "-c", sick], **kw); out["unhealthy"] = r["verdict"] == "TRAINED_UNHEALTHY" and any("peak" in x for x in r["health"]["reasons"])
    out["gate_abort"] = run_grpo(cmd=[sys.executable, "-c", "import sys; sys.exit(2)"], **kw)["verdict"] == "GATE_ABORT_rc2"
    out["crash"] = run_grpo(cmd=[sys.executable, "-c", "import sys; sys.exit(1)"], **kw)["verdict"] == "FAILED"
    out["ok"] = all(out[k] for k in ("missing", "bad_sha", "bad_rows", "healthy", "unhealthy", "gate_abort", "crash"))
    return out

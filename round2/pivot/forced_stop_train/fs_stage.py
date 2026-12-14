"""Forced-stop training stage body (fs_offline_grpo.py wrapper + health gate + deadline stop-and-save), modelled on modal/pivot_stage_grpo.run_grpo.
Pure python and CPU-importable (no modal import): the training command is injectable, so stage_twin() exercises the real body with fake commands."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "modal", HERE.parent / "grpo", Path("/code")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))
import pivot_modal_lib as L  # noqa: E402

import fs_common as F  # noqa: E402

STOP_MARGIN_S = 50
MIN_STEPS = 20
ADAPTER_R, ADAPTER_ALPHA = 16, 32


def prepare_config(src, dst, data, out_ckpt, init_adapter=None):
    """Rewrite the dataset placeholder and output_dir (volume paths); set init_adapter when given (the wrapper pops it before Halo parses)."""
    import yaml
    c = yaml.safe_load(Path(src).read_text())
    c["dataset"] = [str(data)]; c["output_dir"] = str(out_ckpt)
    if init_adapter:
        c["init_adapter"] = str(init_adapter)
    Path(dst).write_text(yaml.safe_dump(c, sort_keys=False)); return c


def check_adapter_dir(path, r=ADAPTER_R, alpha=ADAPTER_ALPHA):
    p = Path(path); out = {"dir": str(p), "exists": p.is_dir()}
    out["safetensors"] = (p / "adapter_model.safetensors").is_file(); out["config"] = (p / "adapter_config.json").is_file()
    if out["config"]:
        ac = json.loads((p / "adapter_config.json").read_text()); out["r"] = ac.get("r"); out["lora_alpha"] = ac.get("lora_alpha")
        out["target_modules"] = ac.get("target_modules")
    out["ok"] = bool(out["exists"] and out["safetensors"] and out["config"] and out.get("r") == r and float(out.get("lora_alpha") or 0) == float(alpha))
    return out


def run_fs(launch, fn_timeout, dl, *, data, cfg_src, cfg_dst, out_dir, ckpt, wrapper, volume=None, expect_sha=None, expect_rows=None, cmd=None,
           exit_fn=None, gate_cfg="/workspace/competition/configs/grpo_health_gate_pivot.yaml", cwd="/workspace", init_adapter=None):
    t_fn = time.time(); deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": "fs_train", "boot_s_since_launch": round(t_fn - launch, 1), "init_adapter": init_adapter}

    def done(v):
        res["verdict"] = v; res["since_launch_s"] = round(time.time() - launch, 1); (out / "result.json").write_text(json.dumps(res, indent=1)); return res
    if not Path(data).is_file():
        return done("REFUSED_dataset_missing")
    n_rows = sum(1 for _ in open(data)); res["rows"] = n_rows; res["dataset_sha256"] = F.sha256_file(data)
    if expect_sha and res["dataset_sha256"] != expect_sha:
        return done("REFUSED_dataset_sha_mismatch")
    if expect_rows and n_rows != expect_rows:
        return done("REFUSED_row_count_mismatch")
    if init_adapter:
        res["init_adapter_check"] = check_adapter_dir(init_adapter)
        if not res["init_adapter_check"]["ok"]:
            return done("REFUSED_init_adapter")
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    try:
        prepare_config(cfg_src, cfg_dst, data, ckpt, init_adapter)
        env = dict(os.environ, HALO_SFT_HEALTH_GATE=gate_cfg, PIVOT_GRPO_OUT=str(out), PIVOT_GRPO_STOP_TS=str(deadline_end - STOP_MARGIN_S))
        cmd = cmd or [sys.executable, wrapper, cfg_dst]
        t0 = time.time(); lines = []
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

        def watch():
            while p.poll() is None:
                if time.time() > deadline_end - 15:
                    res["deadline_kill"] = True; p.terminate(); return
                time.sleep(2)
        threading.Thread(target=watch, daemon=True).start()
        with open(out / "fs_stdout.txt", "w") as f:
            for line in p.stdout:
                f.write(line); lines.append(line.rstrip())
                if any(k in line for k in ("[grpo]", "[fs]", "fs_offline_grpo:", "train_runtime", "health_gate", "Error", "Traceback", "drop_degenerate", "OutOfMemory")):
                    print("[fs]", round(time.time() - t0, 1), line.rstrip()[:260], flush=True)
        rc = p.wait()
        res.update(rc=rc, wall_s=round(time.time() - t0, 1), tail=lines[-15:], summary=[l for l in lines if "train_runtime" in l][-2:],
                   deadline_stop=(out / "DEADLINE_HIT").is_file(), init_adapter_line=[l for l in lines if l.startswith("[fs] init_adapter")][:1])
        ck = sorted(Path(ckpt).rglob("adapter_config.json"), key=lambda x: x.stat().st_mtime) if Path(ckpt).exists() else []
        res["adapter"] = str(ck[-1].parent) if ck else None
        mp = out / "grpo_metrics.json"; met = json.loads(mp.read_text()) if mp.is_file() else {}
        import grpo_callbacks as C
        res["metrics_summary"] = {"n_logged": len(met.get("logs", [])), "peak_mem_gib": met.get("peak_mem_gib"), "train_wall_s": met.get("train_wall_s")}
        res["health"] = C.grpo_health_verdict(met, min_steps=MIN_STEPS) if met else None
        if rc == 2:
            v = "GATE_ABORT_rc2"
        elif rc == 0 and res["adapter"] and not res.get("deadline_kill"):
            v = "TRAINED_HEALTHY" if (res["health"] and res["health"]["ok"]) else "TRAINED_UNHEALTHY"
        else:
            v = "FAILED"
        if init_adapter and v.startswith("TRAINED") and not res["init_adapter_line"]:
            v = "FAILED_init_adapter_not_logged"
        return done(v)
    finally:
        guard.close()


def stage_twin(cfg_src, work, wrapper):
    """Run the REAL run_fs body on fake commands: refusals (missing / wrong sha / wrong rows / bad init adapter), healthy, unhealthy, gate abort, crash,
    and the config rewrite (dataset + output_dir + init_adapter kept for the wrapper). No model, no torch."""
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    data = work / "groups.jsonl"; ck = work / "ckpt"
    kw = dict(launch=time.time(), fn_timeout=120, dl=120, data=str(data), out_dir=str(work / "out"), ckpt=str(ck), exit_fn=lambda c: None,
              cfg_src=cfg_src, cfg_dst=str(work / "run.yaml"), wrapper=wrapper, cwd=str(work))
    out = {}
    out["missing"] = run_fs(**kw)["verdict"] == "REFUSED_dataset_missing"
    data.write_text("\n".join(json.dumps({"prompt": "<|message_user|>x", "completions": ["a", "b"], "rewards": [1.0, 0.0]}) for _ in range(5)) + "\n")
    out["bad_sha"] = run_fs(expect_sha="0" * 64, **kw)["verdict"] == "REFUSED_dataset_sha_mismatch"
    out["bad_rows"] = run_fs(expect_rows=7, **kw)["verdict"] == "REFUSED_row_count_mismatch"
    out["bad_init_adapter"] = run_fs(init_adapter=str(work / "no_such_adapter"), **kw)["verdict"] == "REFUSED_init_adapter"
    ad = work / "init_adapter"; ad.mkdir(exist_ok=True); (ad / "adapter_model.safetensors").write_bytes(b"x")
    (ad / "adapter_config.json").write_text(json.dumps({"r": ADAPTER_R, "lora_alpha": ADAPTER_ALPHA, "target_modules": "x"}))
    healthy = ("import json,os,pathlib; o=pathlib.Path(os.environ['PIVOT_GRPO_OUT']); c=pathlib.Path(" + repr(str(ck)) + ")/'checkpoint-50'; c.mkdir(parents=True,exist_ok=True); (c/'adapter_config.json').write_text('{}');"
               "logs=[{'step':i+1,'loss':0.1-0.002*i,'positive/logps_mean':-0.5+0.01*i,'negative/logps_mean':-0.6-0.01*i} for i in range(30)]; (o/'grpo_metrics.json').write_text(json.dumps({'logs':logs,'step_times':[20]+[12]*29,'peak_mem_gib':70})); print('[grpo] ok')")
    r = run_fs(cmd=[sys.executable, "-c", healthy], **kw); out["healthy"] = r["verdict"] == "TRAINED_HEALTHY" and r["health"]["ok"]
    import yaml
    c = yaml.safe_load((work / "run.yaml").read_text())
    out["config_rewritten"] = c["dataset"] == [str(data)] and c["output_dir"] == str(ck)
    init_cmd = healthy.replace("print('[grpo] ok')", "print('[fs] init_adapter ok')")
    r = run_fs(cmd=[sys.executable, "-c", init_cmd], init_adapter=str(ad), **kw)
    c = yaml.safe_load((work / "run.yaml").read_text())
    out["init_adapter_healthy"] = r["verdict"] == "TRAINED_HEALTHY" and c.get("init_adapter") == str(ad)
    out["init_adapter_not_logged"] = run_fs(cmd=[sys.executable, "-c", healthy], init_adapter=str(ad), **kw)["verdict"] == "FAILED_init_adapter_not_logged"
    sick = healthy.replace("'peak_mem_gib':70", "'peak_mem_gib':130")
    r = run_fs(cmd=[sys.executable, "-c", sick], **kw); out["unhealthy"] = r["verdict"] == "TRAINED_UNHEALTHY" and any("peak" in x for x in r["health"]["reasons"])
    out["gate_abort"] = run_fs(cmd=[sys.executable, "-c", "import sys; sys.exit(2)"], **kw)["verdict"] == "GATE_ABORT_rc2"
    out["crash"] = run_fs(cmd=[sys.executable, "-c", "import sys; sys.exit(1)"], **kw)["verdict"] == "FAILED"
    out["ok"] = all(v for v in out.values())
    return out

"""SFT stage body (tip checkout + health gate). CPU-importable; the subprocess command is injectable for tests."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import pivot_modal_lib as L

MARKER = "/mnt/halo/pivot/sample/filtered/STOP_RULE_OK"
DATA = "/mnt/halo/pivot/sample/filtered/sft_pivot.jsonl"
OUT_CKPT = "/mnt/halo/checkpoints/interp-pivot-mini-lora"


def prepare_config(src, dst, data=DATA, out=OUT_CKPT):
    import yaml
    c = yaml.safe_load(Path(src).read_text()); c["dataset"] = [data]; c["output_dir"] = out
    c["save_strategy"] = "steps"; c["save_steps"] = 10                      # periodic adapter saves so a deadline stop still leaves an adapter
    Path(dst).write_text(yaml.safe_dump(c, sort_keys=False)); return c


def run_train(launch, fn_timeout, dl, volume=None, marker=MARKER, data=DATA, cmd=None, cfg_src="/workspace/pivot.yaml", cfg_dst="/workspace/pivot_run.yaml",
              out_dir="/mnt/halo/pivot/train", exit_fn=None, gate_cfg="/workspace/competition/configs/sft_health_gate_pivot.yaml"):
    t_fn = time.time(); deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": "train", "boot_s_since_launch": round(t_fn - launch, 1)}
    if not Path(marker).exists():                                           # stop rule 1 enforced INSIDE the container
        res["verdict"] = "REFUSED_stop_rule_1_marker_missing"; (out / "result.json").write_text(json.dumps(res)); return res
    n_rows = sum(1 for _ in open(data)); res["rows"] = n_rows
    if n_rows < 300:
        res["verdict"] = "REFUSED_fewer_than_300_rows"; (out / "result.json").write_text(json.dumps(res)); return res
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    try:
        prepare_config(cfg_src, cfg_dst, data)
        env = dict(os.environ); env["HALO_SFT_HEALTH_GATE"] = gate_cfg
        cmd = cmd or [sys.executable, "/workspace/competition/repro/train_with_gate.py", cfg_dst]
        t0 = time.time(); lines = []
        p = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        def watch():
            while p.poll() is None:
                if time.time() > deadline_end - 25: res["deadline_hit"] = True; p.terminate(); return
                time.sleep(2)
        threading.Thread(target=watch, daemon=True).start()
        with open(out / "sft_stdout.txt", "w") as f:
            for line in p.stdout:
                f.write(line); lines.append(line.rstrip())
                if any(k in line for k in ("'loss'", "train_runtime", "health", "Error", "Traceback")): print("[sft]", round(time.time() - t0, 1), line.rstrip()[:240], flush=True)
        rc = p.wait(); res.update(sft_rc=rc, sft_wall_s=round(time.time() - t0, 1), loss_lines=[l for l in lines if "'loss'" in l][-60:], tail=lines[-15:],
                                  summary=[l for l in lines if "train_runtime" in l][-2:])
        ck = sorted(Path(OUT_CKPT).rglob("adapter_config.json"), key=lambda x: x.stat().st_mtime) if Path(OUT_CKPT).exists() else []
        res["adapter"] = str(ck[-1].parent) if ck else None
        res["verdict"] = "TRAINED" if rc == 0 and res["adapter"] and not res.get("deadline_hit") else ("GATE_ABORT_rc2" if rc == 2 else "FAILED")
        res["since_launch_s"] = round(time.time() - launch, 1); (out / "result.json").write_text(json.dumps(res, indent=1)); return res
    finally:
        guard.close()


def stage_twin(cfg_src, work):
    """Run the REAL run_train body: the two refusal paths, a fake successful command, and a gate-abort (rc 2). No model."""
    import os, sys, time
    data, marker = os.path.join(work, "sft.jsonl"), os.path.join(work, "STOP_RULE_OK")
    kw = dict(launch=time.time(), fn_timeout=60, dl=60, marker=marker, data=data, out_dir=os.path.join(work, "out"),
              exit_fn=lambda c: None, cfg_src=cfg_src, cfg_dst=os.path.join(work, "run.yaml"))
    out = {}
    out["no_marker"] = run_train(**kw)["verdict"] == "REFUSED_stop_rule_1_marker_missing"
    open(marker, "w").write("ok")
    open(data, "w").write("\n".join('{"a":1}' for _ in range(299)))
    out["few_rows"] = run_train(**kw)["verdict"] == "REFUSED_fewer_than_300_rows"
    open(data, "w").write("\n".join('{"a":1}' for _ in range(300)))
    r = run_train(cmd=[sys.executable, "-c", "print(\"{'loss': 1.2}\")"], **kw)
    out["ran"] = r["sft_rc"] == 0 and r["loss_lines"] and "'loss'" in r["loss_lines"][0]
    r2 = run_train(cmd=[sys.executable, "-c", "import sys; sys.exit(2)"], **kw)
    out["gate_abort"] = r2["verdict"] == "GATE_ABORT_rc2"
    out["ok"] = all(out[k] for k in ("no_marker", "few_rows", "ran", "gate_abort"))
    return out

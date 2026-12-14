#!/usr/bin/env python3
"""CPU dry-run of the forced-stop wrapper, modelled on grpo/run_tiny_offline_grpo.py: Halo's real offline-GRPO trainer through fs_offline_grpo.run() on a
tiny Inkling2Loop with the real Mini vocab/tokenizer/chat template, real groups (data/groups.jsonl, or built from the fixtures with a deterministic fake
scorer), our fs config (only model / lora targets+rank / accum / steps / lengths / precision overridden), real HealthGate + recorder, adapter save + reload.
--init-adapter makes a tiny adapter with non-zero lora_B first and continues from it (the from-grpo50 path). $0, no Modal, no GPU.
Prints one line `TINY_FS_RESULT {...}`."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
E = os.environ.get
sys.path[:0] = [E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"), str(PIVOT / "grpo"), str(HERE)]
import fs_common as F  # noqa: E402


def fake_scored(samples):
    """Deterministic stand-in for the frozen scorer (tests / dry-runs only): k in {0, 2} is 'correct'."""
    return {(s["tid"], int(s["nominal"]), int(s["k"])): {"ok": int(s["k"]) % 2 == 0} for s in samples}


def groups_from_fixtures(tok, out_path, n_groups):
    import build_groups as B
    fx = HERE / "fixtures"; D = json.load(open(fx / "pilot_data.json")); samples = F.read_jsonl(fx / "samples.jsonl")
    rows, _ = B.build_groups(D["traces"], samples, F.read_jsonl(fx / "s1_records.jsonl"), tok, scored=fake_scored(samples))
    F.write_jsonl(out_path, rows[:n_groups]); return out_path


def make_init_adapter(mdir, out_dir, r, alpha, targets):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from tiny_fs_body import tiny_loader  # noqa: F401  (forces the CPU conv reference)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    torch.manual_seed(0)
    m = get_peft_model(Inkling2LoopForCausalLM.from_pretrained(str(mdir), dtype=torch.float32),
                       LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets, task_type=TaskType.CAUSAL_LM, init_lora_weights=False))
    m.save_pretrained(str(out_dir)); return out_dir


def main(work=None, arm="base", steps=1, accum=2, n_groups=4, max_len=256, timeout=1500, dataset=None):
    import yaml
    from run_tiny_offline_grpo import build_tiny_model_dir, tiny_model_vocab
    from pivot_tiny_model import LORA_TARGETS
    work = Path(work or tempfile.mkdtemp(prefix="tiny_fs_")); work.mkdir(parents=True, exist_ok=True)
    tokdir = Path(E("PIVOT_TOKDIR") or F.default_tokdir())
    mdir = build_tiny_model_dir(work / "tiny_model", tokdir)
    ds = Path(dataset or E("FS_GROUPS") or HERE / "data" / "groups.jsonl")
    if not ds.is_file():
        tok = F.load_tokenizer(tokdir); ds = groups_from_fixtures(tok, work / "tiny_groups.jsonl", n_groups)
    else:
        rows = F.read_jsonl(ds); ds = work / "tiny_groups.jsonl"; F.write_jsonl(ds, rows[:n_groups])
    cfg_name = {"base": "fs-reinforce-from-base.yaml", "grpo50": "fs-reinforce-from-grpo50.yaml", "combined": "fs-combined-grpo-plus-forced.yaml", "combined50": "fs-combined-from-grpo50.yaml", "fix50": "fs-fix-from-ckpt50.yaml", "ansstop50": "fs-ansstop-from-ckpt50.yaml", "grpo_r2": "fs-grpo-r2-from-ckpt50.yaml", "grpo_a2": "fs-grpo-a2-from-ckpt50.yaml"}[arm]
    cfg = yaml.safe_load((Path(E("FS_CFG_DIR") or HERE / "configs") / cfg_name).read_text())
    cfg.update(model_name_or_path=str(mdir), dataset=[str(ds)], output_dir=str(work / "out"), lora_target_modules=LORA_TARGETS, lora_r=4, lora_alpha=8,
               gradient_accumulation_steps=accum, max_steps=steps, warmup_steps=0, save_steps=steps, bf16=False, fp16=False, use_cpu=True, logging_steps=1,
               max_prompt_length=max_len, max_completion_length=min(int(cfg["max_completion_length"]), max_len))
    if arm in ("grpo50", "combined50", "fix50", "ansstop50", "grpo_r2") + ("grpo_a2",):
        cfg["init_adapter"] = str(make_init_adapter(mdir, work / "init_adapter", 4, 8, LORA_TARGETS))
    cfg_p = work / "tiny_cfg.yaml"; cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    gate_src = Path(E("PIVOT_GATE_CFG") or PIVOT / "configs" / "grpo_health_gate_pivot.yaml")
    gate = work / "gate.yaml"; gate.write_text(gate_src.read_text().replace("max_seconds_per_step: 36", "max_seconds_per_step: 600"))
    repo = Path(E("PIVOT_REPO_ROOT") or PIVOT.parent.parent)
    env = dict(os.environ, HALO_SFT_HEALTH_GATE=str(gate), PIVOT_GRPO_OUT=str(work / "metrics"), PIVOT_GRPO_STOP_TS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false", PIVOT_REPO_ROOT=str(repo), FS_TINY_TOKSTATS=str(work / "tokstats.json"),
               PIVOT_MODAL_DIR=E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"),
               PYTHONPATH=os.pathsep.join([str(repo), str(HERE), str(PIVOT / "grpo"), E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"), E("PYTHONPATH", "")]))
    t0 = time.time()
    p = subprocess.run([sys.executable, str(HERE / "tiny_fs_body.py"), str(cfg_p)], cwd=str(repo), env=env, capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr; (work / "stdout.txt").write_text(out)
    met_p = work / "metrics" / "grpo_metrics.json"; met = json.loads(met_p.read_text()) if met_p.is_file() else {}
    ts_p = work / "tokstats.json"; ts = json.loads(ts_p.read_text()) if ts_p.is_file() else {}
    adapters = sorted(str(a.parent) for a in (work / "out").rglob("adapter_config.json"))
    reloaded = None
    if adapters:
        try:
            from peft import PeftModel
            PeftModel.from_pretrained(tiny_model_vocab(mdir), adapters[-1]); reloaded = True
        except Exception as e:  # noqa: BLE001  (reported, the caller fails on it)
            reloaded = f"ERR {repr(e)[:200]}"
    lines = out.splitlines()
    res = {"arm": arm, "rc": p.returncode, "secs": round(time.time() - t0, 1), "n_logs": len(met.get("logs", [])), "first_log": (met.get("logs") or [None])[0],
           "adapters": adapters, "adapter_reloaded": reloaded, "tokstats": ts, "work": str(work),
           "patch_line": [l for l in lines if l.startswith("fs_offline_grpo: patches")][:1], "init_adapter_line": [l for l in lines if l.startswith("[fs] init_adapter")][:1],
           "degenerate_line": [l for l in lines if "drop_degenerate_groups" in l][:1]}
    res["ok"] = bool(p.returncode == 0 and res["n_logs"] >= steps and adapters and reloaded is True and ts.get("rows", 0) > 0
                     and ts.get("natural_with_eos_or_end", 1) == 0 and ts.get("forced_template_exact") == ts.get("forced_rows")
                     and (arm not in ("grpo50", "combined50", "fix50", "ansstop50", "grpo_r2") + ("grpo_a2",) or res["init_adapter_line"]) and res["patch_line"] and "'close_patched': True" in res["patch_line"][0])
    if not res["ok"]:
        res["tail"] = lines[-30:]
    print("TINY_FS_RESULT " + json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("work", nargs="?"); ap.add_argument("--arm", choices=("base", "grpo50", "combined", "combined50", "fix50", "ansstop50", "grpo_r2") + ("grpo_a2",), default="base")
    ap.add_argument("--steps", type=int, default=1); ap.add_argument("--accum", type=int, default=2); ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=256); ap.add_argument("--dataset", default=None); a = ap.parse_args()
    r = main(work=a.work, arm=a.arm, steps=a.steps, accum=a.accum, n_groups=a.groups, max_len=a.max_len, dataset=a.dataset)
    sys.exit(0 if r["ok"] else 1)

#!/usr/bin/env python3
"""CPU preflight: a 2-step REAL Halo offline-GRPO trainer (scripts/training/grpo/offline.py via train_grpo_with_gate.py) on a tiny Inkling2Loop that has
the real Mini vocab/tokenizer/chat template, our dataset rows (real S1 groups + our rewards), our config (only model/lora-regex/accum/steps/precision
overridden), real HealthGate + recorder callbacks, adapter save and reload. $0, no Modal, no GPU. Prints one JSON line `TINY_GRPO_RESULT {...}`."""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; REPO = Path(os.environ.get("PIVOT_REPO_ROOT") or PIVOT.parent.parent)
E = os.environ.get   # env overrides so the same code runs flat inside the Modal image (/code + /workspace)
STG = Path(os.environ.get("PIVOT_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"), str(HERE), str(REPO / "competition" / "interp_env")]


def build_tiny_model_dir(d: Path, tokdir: Path):
    import shutil
    from pivot_tiny_model import TINY_TEXT, force_cpu_conv_reference
    force_cpu_conv_reference()
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    t = dict(TINY_TEXT); t.update(vocab_size=201024, unpadded_vocab_size=200058, eos_token_id=200057 if False else 2)
    m = Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**t)); m.save_pretrained(d)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if (tokdir / f).is_file(): shutil.copy(tokdir / f, d / f)
    return d


def main(work=None, steps=2, accum=2, n_groups=4, timeout=1500, abort_gate=False, max_len=None):
    import yaml
    work = Path(work or tempfile.mkdtemp(prefix="tiny_grpo_")); work.mkdir(parents=True, exist_ok=True)
    tokdir = Path(E("PIVOT_TOKDIR") or (PIVOT / "tok" if (PIVOT / "tok" / "tokenizer.json").is_file() else STG / "round2" / "pivot" / "tok"))
    mdir = build_tiny_model_dir(work / "tiny_model", tokdir)
    data = [json.loads(l) for l in open(E("PIVOT_GRPO_DATA") or HERE / "data" / "grpo_offline_dataset.jsonl")]
    # real groups: take a mix of L3 (long prompt) groups; the dataset's own order is seed order so spread the pick
    pick = [data[i] for i in range(0, len(data), max(1, len(data) // n_groups))][:n_groups]
    dpath = work / "tiny_ds.jsonl"; dpath.write_text("\n".join(json.dumps(r) for r in pick) + "\n")
    cfg = yaml.safe_load(Path(E("PIVOT_GRPO_CFG") or PIVOT / "configs" / "grpo-pivot-mini-lora.yaml").read_text())
    sft = yaml.safe_load(Path(E("PIVOT_SFT_CFG") or PIVOT / "configs" / "interp-pivot-mini-lora.yaml").read_text())
    same_targets = cfg["lora_target_modules"] == sft["lora_target_modules"]
    from pivot_tiny_model import LORA_TARGETS
    cfg.update(model_name_or_path=str(mdir), dataset=[str(dpath)], output_dir=str(work / "out"), lora_target_modules=LORA_TARGETS, lora_r=4, lora_alpha=8,
               gradient_accumulation_steps=accum, max_steps=steps, warmup_steps=0, save_steps=steps, bf16=False, fp16=False, use_cpu=True, logging_steps=1)
    if max_len: cfg.update(max_prompt_length=max_len, max_completion_length=max_len)
    cfg_p = work / "tiny_cfg.yaml"; cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    gate = work / "gate.yaml"; gate.write_text(Path(E("PIVOT_GATE_CFG") or PIVOT / "configs" / "grpo_health_gate_pivot.yaml").read_text().replace("max_seconds_per_step: 36", "max_seconds_per_step: " + ("1.0e-9" if abort_gate else "600")))
    env = dict(os.environ, HALO_SFT_HEALTH_GATE=str(gate), PIVOT_GRPO_OUT=str(work / "metrics"), PIVOT_GRPO_STOP_TS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="", WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false", PYTHONPATH=os.pathsep.join([str(REPO), str(HERE), E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"), os.environ.get("PYTHONPATH", "")]))
    t0 = time.time()
    env.update(PIVOT_REPO=str(REPO), PIVOT_GRPO_DIR=str(HERE), PIVOT_MODAL_DIR=E("PIVOT_MODAL_DIR") or str(PIVOT / "modal"))
    p = subprocess.run([sys.executable, str(HERE / "tiny_offline_grpo_body.py"), str(cfg_p)], cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr; (work / "stdout.txt").write_text(out)
    m = work / "metrics" / "grpo_metrics.json"; met = json.loads(m.read_text()) if m.is_file() else {}
    import grpo_callbacks as C
    verdict = C.grpo_health_verdict(met, max_s=600, min_steps=steps) if met else None
    adapters = sorted(str(a.parent) for a in (work / "out").rglob("adapter_config.json"))
    reloaded = None
    if adapters:
        try:
            from pivot_tiny_model import tiny_model
            from peft import PeftModel
            PeftModel.from_pretrained(tiny_model_vocab(mdir), adapters[-1]); reloaded = True
        except Exception as e: reloaded = f"ERR {repr(e)[:200]}"
    res = {"rc": p.returncode, "secs": round(time.time() - t0, 1), "same_lora_targets_as_sft": same_targets, "n_logs": len(met.get("logs", [])),
           "first_log": (met.get("logs") or [None])[0], "adapters": adapters, "adapter_reloaded": reloaded, "gate_pass_line": [l for l in out.splitlines() if "health_gate" in l][-1:],
           "grpo_lines": [l for l in out.splitlines() if l.startswith("[grpo]")][:4], "verdict_fn": verdict, "work": str(work),
           "dropped_groups_line": [l for l in out.splitlines() if "degenerate" in l.lower()][:3]}
    res["abort_gate"] = abort_gate
    res["ok"] = bool(same_targets and ((p.returncode == 2 and abort_gate and any("health_gate FAIL" in l for l in out.splitlines())) if abort_gate else
                                       (p.returncode == 0 and res["n_logs"] >= steps and adapters and reloaded is True and (steps < 3 or any("health_gate PASS" in l for l in out.splitlines())))))
    if not res["ok"]: res["tail"] = out.splitlines()[-25:]
    print("TINY_GRPO_RESULT " + json.dumps(res), flush=True); return res


def tiny_model_vocab(mdir):
    from pivot_tiny_model import force_cpu_conv_reference
    force_cpu_conv_reference()
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    return Inkling2LoopForCausalLM.from_pretrained(str(mdir))


if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("work", nargs="?"); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--abort-gate", action="store_true"); ap.add_argument("--max-len", type=int, default=None); ap.add_argument("--groups", type=int, default=4); a = ap.parse_args()
    r = main(work=a.work, steps=a.steps, accum=a.accum, abort_gate=a.abort_gate, max_len=a.max_len, n_groups=a.groups); sys.exit(0 if r["ok"] else 1)

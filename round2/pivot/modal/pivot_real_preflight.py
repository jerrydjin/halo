"""CPU real-path preflight for S2. Tiny Inkling2LoopForCausalLM, Mini chat template, LoRA, real HealthGateCallback, transformers.Trainer."""
from __future__ import annotations

import sys, time
from pathlib import Path

from pivot_tiny_model import (
    TINY_TEXT, LORA_TARGETS, PROD_LORA_TARGETS, mini_tokenizer, render_messages, tiny_model, apply_lora, _rows, _tokdir,
)

def _collator():
    """Prefer Halo's completion-only collator; fall back to a pad-to-longest LM collator (same tensor contract)."""
    try:
        from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
        return DataCollatorForCompletionOnlyLM(response_template="<|message_model|>", tokenizer=None)  # may need tok
    except Exception:
        pass

    import torch
    from torch.nn.utils.rnn import pad_sequence

    def collate(features):
        ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        labs = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        mask = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]
        return {"input_ids": pad_sequence(ids, batch_first=True, padding_value=0),
                "labels": pad_sequence(labs, batch_first=True, padding_value=-100),
                "attention_mask": pad_sequence(mask, batch_first=True, padding_value=0)}
    return collate


def _install_gate(config):
    sys.path[:0] = [p for p in (
        "/workspace/competition/interp_env",
        "/workspace/halo-pkg/repo/competition/interp_env",
        str(Path(__file__).resolve().parents[3] / "competition" / "interp_env") if len(Path(__file__).resolve().parts) > 3 else "",
        str(Path("/workspace/halo-pkg/repo/competition/interp_env")),
    ) if p and (Path(p) / "sft_health_gate.py").is_file()]
    # Also accept a vendored copy next to this file
    vend = Path(__file__).resolve().parent / "sft_health_gate.py"
    if vend.is_file() and str(vend.parent) not in sys.path:
        sys.path.insert(0, str(vend.parent))
    import sft_health_gate as G
    # install() is idempotent on Trainer; reset so each preflight run gets a fresh callback+config
    from transformers import Trainer
    if getattr(Trainer, "_halo_sft_health_gate", None) is not None:
        Trainer.__init__ = getattr(Trainer, "_halo_sft_health_gate_orig", Trainer.__init__)
        try:
            delattr(Trainer, "_halo_sft_health_gate")
        except AttributeError:
            pass
    if not hasattr(Trainer, "_halo_sft_health_gate_orig"):
        Trainer._halo_sft_health_gate_orig = Trainer.__init__
    cb = G.install(config)
    return G, cb


def run_tiny_sft(work: str, *, steps: int = 3, gate_config=None, save: bool = True) -> dict:
    """Run `steps` of the real Trainer + HealthGateCallback + LoRA + Mini chat template on a tiny Inkling2Loop."""
    import torch
    from transformers import Trainer, TrainingArguments
    sys.path[:0] = ["/workspace/halo-pkg/repo/competition/interp_env", "/workspace/competition/interp_env"]
    import sft_health_gate as G
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    tok = mini_tokenizer()
    model = apply_lora(tiny_model())
    cfg = gate_config or G.GateConfig(check_after_steps=3, max_seconds_per_step=36.0, max_peak_mem_gib=64.0, max_loss_increase=1e6)
    Gmod, cb = _install_gate(cfg)
    args = TrainingArguments(
        output_dir=str(work / "out"), per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=steps, logging_steps=1, save_strategy="no", report_to=[], learning_rate=1e-3,
        lr_scheduler_type="constant", warmup_steps=0, remove_unused_columns=False, seed=0,
        fp16=False, bf16=False, dataloader_num_workers=0, use_cpu=True,
    )
    rows = _rows(tok, n=max(6, steps + 2))
    # datasets-free: a tiny list dataset
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i): return rows[i]
    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=_collator())
    aborted = False; rc = 0; err = None
    try:
        trainer.train()
        rc = 0
    except Gmod.HealthGateAbort as e:
        aborted = True; rc = 2; err = e.result.summary() if e.result else "HealthGateAbort"
    except SystemExit as e:
        aborted = True; rc = int(e.code or 1); err = repr(e)
    adapter_dir = work / "adapter"
    if save and rc == 0:
        model.save_pretrained(str(adapter_dir))
    losses = list(cb.losses)
    return {
        "ok": (rc == 0 and "on_train_begin" in cb.events and "on_log" in cb.events and len(losses) >= 1 and adapter_dir.exists()) if save and not aborted
              else (rc == 2 if aborted else False),
        "rc": rc, "aborted": aborted, "error": err,
        "losses": losses, "n_losses": len(losses),
        "events": list(cb.events),
        "gate_result": None if cb.result is None else {"ok": cb.result.ok, "reasons": cb.result.reasons, "seconds_per_step": cb.result.seconds_per_step},
        "adapter_dir": str(adapter_dir) if adapter_dir.exists() else None,
        "adapter_files": sorted(p.name for p in adapter_dir.iterdir()) if adapter_dir.exists() else [],
        "n_lora_params": sum(p.numel() for n, p in model.named_parameters() if "lora_" in n),
        "train_begin": "on_train_begin" in cb.events,
    }


def train_real_preflight(work: str) -> dict:
    """Two real Trainer runs: a passing 3-step run (adapter saved), then an injected gate-abort (rc 2)."""
    import sft_health_gate as G
    t0 = time.time()
    passing = run_tiny_sft(str(Path(work) / "pass"), steps=3,
                           gate_config=G.GateConfig(check_after_steps=3, max_seconds_per_step=36.0, max_peak_mem_gib=64.0, max_loss_increase=1e6),
                           save=True)
    # Injected bad gate: any real step exceeds 1e-9 s, so after 3 logs the gate aborts with rc 2
    aborting = run_tiny_sft(str(Path(work) / "abort"), steps=3,
                            gate_config=G.GateConfig(check_after_steps=3, max_seconds_per_step=1e-9, max_peak_mem_gib=64.0, max_loss_increase=1e6),
                            save=False)
    # adapter reload
    reloaded = False
    if passing.get("adapter_dir"):
        try:
            from peft import PeftModel
            base = tiny_model()
            PeftModel.from_pretrained(base, passing["adapter_dir"])
            reloaded = True
        except Exception as e:
            passing["reload_error"] = repr(e)[:300]
    out = {
        "passing": passing, "aborting": aborting, "adapter_reloaded": reloaded,
        "secs": round(time.time() - t0, 1),
        "ok": bool(passing.get("ok") and passing.get("train_begin") and passing.get("n_losses") >= 3
                   and passing.get("adapter_dir") and reloaded
                   and aborting.get("rc") == 2 and aborting.get("aborted")),
    }
    return out

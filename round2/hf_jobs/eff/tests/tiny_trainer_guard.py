#!/usr/bin/env python3
"""Real transformers.Trainer on a tiny GPT-2 (CPU): the log-prob guard callback must stop training AND save a checkpoint AND exit cleanly.
Synthetic per-step positive/negative logps_mean (healthy -0.5 for 12 steps, then -0.12/step drift) are injected where Halo's trainer logs them."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "round2" / "pivot" / "grpo"))
import torch
from transformers import Trainer, TrainingArguments, GPT2Config, GPT2LMHeadModel
import logp_guard as LG

out = tempfile.mkdtemp()
model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=50, n_positions=16))
class DS(torch.utils.data.Dataset):
    def __len__(self): return 64
    def __getitem__(self, i): ids = torch.randint(0, 50, (8,)); return {"input_ids": ids, "labels": ids}
sched = [-0.5 - max(0, i - 12) * 0.12 for i in range(1, 100)]
class T(Trainer):
    def log(self, logs, *a, **k):
        i = self.state.global_step
        logs = dict(logs); logs["positive/logps_mean"] = sched[i - 1]; logs["negative/logps_mean"] = sched[i - 1] - 0.02
        return super().log(logs, *a, **k)
args = TrainingArguments(output_dir=out, max_steps=60, per_device_train_batch_size=2, logging_steps=1, save_strategy="steps", save_steps=1000, report_to=[], use_cpu=True, disable_tqdm=True)
tr = T(model=model, args=args, train_dataset=DS())
tr.add_callback(LG.make_guard_callback(out, floor=-0.8, window=5))
tr.train()
hit = json.load(open(os.path.join(out, "LOGP_GUARD_HIT")))
cks = sorted(d for d in os.listdir(out) if d.startswith("checkpoint"))
print("global_step at exit", tr.state.global_step, "of max_steps 60; guard record", json.dumps(hit)); print("checkpoints", cks)
ok = tr.state.global_step < 60 and hit["step"] == tr.state.global_step and cks == [f"checkpoint-{tr.state.global_step}"]
print("TINY_TRAINER_GUARD_OK" if ok else "TINY_TRAINER_GUARD_FAIL"); sys.exit(0 if ok else 1)

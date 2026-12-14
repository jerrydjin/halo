#!/usr/bin/env python3
"""Subprocess body of the CPU dry run (fsw_train_lib.tiny_dry_run): Halo's REAL sft.py main() through fsw_sft.run() on a tiny Inkling2Loop
with Mini's tokenizer, float32 on CPU. Only the module's load_policy_model is replaced (Halo's loader maps to an accelerator).
Usage: python tiny_sft_body.py TINY_CFG.yaml --init-adapter DIR --init-mode MODE --expect-lora 4,8"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("FSW_REPO_ROOT") or HERE.parents[1])
sys.path[:0] = [str(HERE), str(REPO / "round2" / "pivot" / "modal"), str(REPO / "round2" / "pivot" / "forced_stop_train")]
import torch  # noqa: E402
from pivot_tiny_model import force_cpu_conv_reference  # noqa: E402

force_cpu_conv_reference()
import fsw_sft  # noqa: E402


def tiny_loader(context, training_config, model_config, args, *, vlm_run=False, attn_default=None, init_from_scratch=False, mtp_head=None):
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    from halo.entrypoints.model_setup import PolicyLoad
    tok = AutoTokenizer.from_pretrained(model_config.model_name_or_path, trust_remote_code=True)
    tok.pad_token = training_config.pad_token or tok.pad_token
    model = Inkling2LoopForCausalLM.from_pretrained(model_config.model_name_or_path, dtype=torch.float32)
    return PolicyLoad(model, tok, tok, False)


if __name__ == "__main__":
    sys.exit(fsw_sft.run(sys.argv[1:], model_loader=tiny_loader))

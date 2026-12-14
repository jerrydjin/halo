"""Shared tiny Inkling2Loop + Mini tokenizer + LoRA helpers for CPU real-path preflights. No first-party imports."""
from __future__ import annotations

import json, os, shutil, sys, time
from pathlib import Path

TINY_TEXT = dict(
    hidden_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=32,
    n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
    vocab_size=512, unpadded_vocab_size=500,
    sliding_window_size=16, rel_extent=16, d_rel=4, n_layers_per_attn_res_block=2,
    loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=2, loop_gate_rank=8,
    eos_token_id=2, dtype="float32",
)
# Same suffixes as configs/interp-pivot-mini-lora.yaml, on the text-only module prefix.
LORA_TARGETS = r".*(?:language_model|model)\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
PROD_LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _tokdir():
    here = Path(__file__).resolve()
    cands = [
        here.parents[1] / "tok",                 # local: .../round2/pivot/tok
        Path("/code/tok"),                       # Modal train/eval images
        Path("/workspace/tok"),
        Path("/workspace/halo-staging/round2/pivot/tok"),
    ]
    for p in cands:
        if (p / "tokenizer.json").is_file():
            return str(p)
    raise FileNotFoundError("pivot Mini tokenizer not found")


def mini_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(_tokdir(), trust_remote_code=True)


def render_messages(tok, messages, effort="minimal"):
    """Real Mini chat template. Returns token ids remapped into the tiny vocab (template path is still real)."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, reasoning_effort=0.1)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    # keep 0 as pad-like; map the rest into 1..unpadded-1
    cap = TINY_TEXT["unpadded_vocab_size"] - 1
    return [1 + (i % cap) for i in ids] or [1, 2]


def force_cpu_conv_reference():
    """The hopper image ships CUDA causal_conv1d. Those kernels reject CPU tensors (E0 preflight:
    RuntimeError x.is_cuda() is false). Tombstone the package and reload the Inkling2Loop modeling
    module so @use_kernel_func_from_hub_with_fallback binds the PyTorch reference. GPU S2/E0 never
    call this (they load Mini on H200, not this tiny stand-in)."""
    import sys, importlib
    for k in list(sys.modules):
        if k == "causal_conv1d" or k.startswith("causal_conv1d."):
            sys.modules.pop(k, None)
    sys.modules["causal_conv1d"] = None
    for name in (
        "transformers.models.inkling2_loop.modeling_inkling2_loop",
        "transformers.models.inkling2_loop",
    ):
        if name in sys.modules:
            importlib.reload(sys.modules[name])


def tiny_model():
    force_cpu_conv_reference()
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    return Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**TINY_TEXT))


def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type=TaskType.CAUSAL_LM,
                     init_lora_weights=True)
    return get_peft_model(model, cfg)


def _rows(tok, n=6, seq=32):
    """Short SFT-style rows: Mini chat template → remapped ids, labels = input_ids (completion-only mask is applied by the collator when available)."""
    out = []
    for i in range(n):
        msgs = [{"role": "user", "content": f"Name the circuit for y0. seed={i}."},
                {"role": "assistant", "content": f"claim: L1.{i % 4} AND L2.0"}]
        ids = render_messages(tok, msgs)[:seq]
        if len(ids) < 4:
            ids = ids + [2] * (4 - len(ids))
        out.append({"input_ids": ids, "labels": list(ids), "attention_mask": [1] * len(ids)})
    return out

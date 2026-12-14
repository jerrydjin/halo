# Shipping the vLLM export alongside the PEFT adapter (ckpt-50)

The locked submission adapter is **checkpoint-50** (Jerry, 2026-12-08 23:41 UK: "Keep checkpoint-50, no more spend"). It exists in two key layouts that hold the same tensors:

| form | where | keys | sha256 (adapter_model.safetensors) |
|---|---|---|---|
| PEFT / Halo live-tree | Modal volume `halo-runs:/checkpoints/interp-pivot-grpo-lora/checkpoint-50/`, local copy `/workspace/halo-staging/proof/real/ckpt50/checkpoint-50/` (not in git, 15,471,984 bytes) | `model.language_model.layers.N.self_attn.*.linear` | `11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598` |
| vLLM release names | `round2/pivot/grpo_r2/export/ckpt50_release_names/` (in git, 15,465,456 bytes) | `model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wr_du,wo_ud}` | `493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a` |

- Our `eval_command` (`competition/l3_eval/l3_eval.py`) loads the **PEFT** form through transformers + PEFT. A clean-checkout smoke reproduced the n=100 screen adapter generations byte for byte (`round2/l3smoke/SMOKE_RESULT.md`).
- vLLM 0.35 refuses the live-tree key names. The release-named export is accepted by vLLM `add_lora`. Whether that vLLM LoRA path applies the adapter with the same strength as HF/peft was **not** validated (the strength gate, r = 1.038, was run on merged weights only). See `round2/pivot/grpo_r2/VLLM_EXPORT_GATE.md`.
- The judge inference engine is not stated in the official sources (`round2/COMPETITION_CONSTRAINTS.md`, "Judge inference path for a submitted checkpoint"). So the export is shipped as insurance, not as the judged form.

## Upload layout on the HF model repo (Jerry's step; nothing here uploads)

```
<hf-org>/<adapter-name>/
  adapter_model.safetensors        <- PEFT form (live-tree keys), sha256 11c18727...
  adapter_config.json
  README.md                        <- competition/cards/MODEL_CARD.md, placeholders filled
  vllm_release_names/
    adapter_model.safetensors      <- release-name export, sha256 493f037c...
    adapter_config.json
```

Keep the two forms in separate folders so a loader cannot pick the wrong one. Put the sha256 table above in the card. Both `.safetensors` files are about 15 MB, over the 10 MB per-file limit for the GitHub repository copy ("A file over 10 MB is left out of the copy", competition README), so they are linked from Hugging Face, not relied on from git.

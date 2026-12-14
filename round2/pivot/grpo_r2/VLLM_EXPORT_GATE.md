# vLLM-loadable ckpt-50 export and its on/off log-prob gate (Dec 8, 2026)

Judged eval stays transformers + PEFT (l3_eval.py; clean-checkout smoke f785d7f0, 46/35 byte-identical). This file records the vLLM-loadable form of ckpt-50 (used for round-2 on-policy sampling and kept as a submission-insurance artifact) and whether vLLM reproduces the HF/peft adapter.

## Artifacts
| artifact | where | sha256 |
|---|---|---|
| source adapter (live-tree keys; = competition/ckpt50/pins.json) | volume halo-runs:/checkpoints/interp-pivot-grpo-lora/checkpoint-50/adapter_model.safetensors | 11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598 |
| release-named LoRA export (own file, 240 keys renamed `model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wr_du,wo_ud}`, tensor bytes identical, lora_B abs-sum 1267.0765697 before = after) | `round2/pivot/grpo_r2/export/ckpt50_release_names/adapter_model.safetensors` (+ adapter_config.json sha256 957f9555ee22a9dd40d91a0fab700cdc6730fdc5eccb0701fed5d022289451ea) | **493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a** |
| merged release weights (W + 2·B·A in fp32 -> bf16 on the 120 attention tensors, everything else bit-identical) | volume halo-runs:/pivot/r2_merged/ckpt50/ (MERGE_DONE.json; copy in `out/merge/MERGE_DONE.json`) | built from the adapter above (adapter_sha256 493f037c…); full-shard sha256 not computed |
Code: convert_adapter.py (rename, shape-checked against the release tensor shapes), merge_adapter.py (in-place patch, header/windows verified), vLLM 0.35.0rc1.dev290 (image vllm/vllm-openai:nightly-f8d35134…).

## Gate results (fixed prompt = L3-full-20000 as rendered for eval, 1,784 tokens + the first n tokens of a ckpt-50 HF output)
1. **Renamed LoRA served by vLLM**: `add_lora` accepts the renamed keys (the original keys are rejected with `expected target modules in {wq_du,...}`; native vLLM name validation reproduces both outcomes on CPU). It acts (mean |lp(lora) − lp(base)| 0.149; HF 0.138) but the 128-token per-token slope vs HF was 0.47, CI [0.18, 0.75] (out/smoke/compare_lp_renamed_lora.json). That test is attenuated by engine noise (vLLM vs HF base differ by 0.0875 nat/token); the strength test below was not run on the LoRA path.
2. **Merged weights in vLLM, 128 tokens** (pre-registered slope rule): MERGED_PARTIAL, slope 0.55 [0.19, 0.83] (out/smoke/compare_lp_merged.json). Judged underpowered before any new data (log section 13.v).
3. **Merged weights in vLLM, 1,024 tokens, strength ratio** (pre-registered 13.v): r = Σ(lp_vLLM_merged − lp_HF_base) / Σ(lp_HF_lora − lp_HF_base) = **1.038**, 95% block-bootstrap CI (64-token blocks, 4000 resamples, seed 0) **[0.805, 1.360]** → **STRENGTH_MATCH** (rule: r ∈ [0.8, 1.2] and CI ∋ 1). Mean effect per token: HF +0.02253, vLLM +0.02338. mean|vLLM_merged − HF_lora| 0.0453 vs mean|vLLM_merged − HF_base| 0.0926. HF side: live lora_B fingerprint = file (120 tensors). Files: out/smoke/smoke_result_merged_1024.json, out/hfscore/hf_score.json, out/smoke/compare_strength_merged.json.
Caveats: one prompt/sequence; the CI is wide (the upper end allows 1.36x); the smoke's finish/sampling checks (hf_consistent, end_of_thinking) did not complete in the 330 s cap (eager mode ~10 tok/s/stream, 3 sampled requests not finished) and are not part of the gate; bf16 merge rounding changes 45% of the attention weight elements.

**Verdict: merged ckpt-50 served by vLLM is accepted for round-2 sampling; the renamed LoRA export is a loadable artifact but its strength was not validated.**

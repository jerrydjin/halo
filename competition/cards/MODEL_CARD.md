---
# DRAFT model card for the HF repo. TODO(Jerry): replace <hf-org>/<adapter-name>, confirm the license, then publish only on Jerry's word (the repo must be public by the final submission; official deadline Dec 13, 11:59 PM PT = Dec 14, 07:59 UK).
license: apache-2.0   # TODO(Jerry): confirm it follows the base model
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
tags:
  - lora
  - halo
  - white-circle-halo-competition
  - interpretability
---

# <hf-org>/<adapter-name> (DRAFT): Inkling-2-Mini offline-GRPO LoRA, checkpoint-50

A LoRA adapter for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), made for the **White Circle Halo Competition** (track `ft-inkling`). **This is the locked submission adapter** (Jerry, 2026-12-08 23:41 UK: "Keep checkpoint-50, no more spend").

## What it is

- Base: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- Method: offline GRPO with [Halo](https://github.com/whitecircle/halo) (`scripts/training/grpo/offline.py`, Halo 1.3.0), LoRA r16 / alpha 32 on the text tower's attention, 50 steps, one H200.
- Data: [`<hf-org>/<dataset-name>`](https://huggingface.co/datasets/<hf-org>/<dataset-name>), 311 non-degenerate groups / 1,244 rows from base-Mini S1 traces (`round2/pivot/grpo/data/grpo_offline_dataset.jsonl`, sha256 `161305c0...d6935e8a`).
- Recipe: `round2/pivot/configs/grpo-pivot-mini-lora.yaml` in the submission repo.
- Method credit: tolani007/halo branch `work` (public read of Mini offline-GRPO knobs; no code copied).

## Files in this repo

| file | what | sha256 |
|---|---|---|
| `adapter_model.safetensors` (+ `adapter_config.json`) | **PEFT adapter** in Halo live-tree key names (`model.language_model.layers.N.self_attn....linear`). This is the form our `eval_command` loads (transformers + PEFT). | `adapter_model.safetensors` `11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598`; `adapter_config.json` `878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0` |
| `vllm_release_names/adapter_model.safetensors` (+ `adapter_config.json`) | **vLLM export**: the same tensors with the 240 keys renamed to release names (`model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wr_du,wo_ud}`). Tensor bytes are identical (lora_B abs-sum 1267.0765697 before and after). | `493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a`; config `957f9555ee22a9dd40d91a0fab700cdc6730fdc5eccb0701fed5d022289451ea` |

Why two forms: vLLM 0.35 refuses the live-tree key names; the release-named export loads (`add_lora`). The judge inference engine is not stated in the official sources (`round2/COMPETITION_CONSTRAINTS.md`, "Judge inference path"), so the export is shipped as insurance. The merged release weights used for on-policy sampling are on the Modal volume only and are not part of this repo. Details: `round2/pivot/grpo_r2/VLLM_EXPORT_GATE.md`.

## Results

Task: single-step L3 ladder item (L3-full), 2,048 new tokens, reasoning effort 0.1, temperature 1.0, frozen scorer, one sample per item per arm.

| comparison | n | success | paired diff, 95% CI | McNemar p | outcome |
|---|---|---|---|---|---|
| checkpoint-50 vs base (fresh screen, seeds 400000-400099; the judged path) | 100 | 35 vs 24 | +11.0 pp [1.38, 20.39] | 0.043 | headline (finish 46 vs 29, p 0.0023) |
| a2_s40 (later masked-truncation GRPO arm) vs checkpoint-50, fresh screen (400120-400219) | 100 | 46 vs 41 | +5.0 pp [-5.8, +15.6] | 0.473 | not confirmed |
| a2_s40 vs checkpoint-50, 300-seed ship eval (360000-360299), halted on budget | 300 | 125 vs 118 (as observed) | +2.33 pp [-3.38, +8.02] | 0.494 | partial, no ship decision |

Other follow-on attempts (FULL multi-turn tool task; L3 arm A, which collapsed to 2/60) did not beat checkpoint-50. Full table and caveats: `competition/SUBMISSION.md`, section "Results". Correct-when-finished on the screen is slightly worse for the adapter (35/46 vs 24/29).

TL-20 follow-up (HF Jobs, 2026-12-09; prereg `round2/hf_jobs/PREREG_HF_JOBS.md` commit `8dacdad4`; results `round2/hf_jobs/results/RESULTS_HF_JOBS.md` commit `d612f938`). Same 100 items and the same judged path, 2,048 new tokens.

| pass | ckpt-50 | base | diff | McNemar exact p |
|---|---|---|---|---|
| 0 (screen) | 35/100 | 24/100 | +11 pp | 0.043 |
| 1 | 42/100 | 22/100 | +20 pp | 0.0005 |
| 2 | 36/100 | 23/100 | +13 pp | 0.035 |
| mean (3 passes) | 37.67 (SD 3.79, range 35-42) | 23.0 (SD 1.0, range 22-24) | +14.67 pp | ckpt-50 ahead in 3 of 3 passes |

General-capability check (ckpt-50 minus base, paired 95% bootstrap CI): IFEval n=48 -2.08 pp [-12.5, 8.33]; GSM8K n=48 0.0 pp [0.0, 0.0]; MMLU n=96 +4.17 pp [1.04, 8.33]; tool use (BFCL) n=48 +4.17 pp [-6.25, 14.58]; macro +1.56 pp [-2.34, 5.47]. Preregistered threshold: a task is flagged at a difference of <= -10 pp, a clear drop if also the CI upper bound < 0, and the macro is flagged at <= -5 pp. Result: **PASS**, no task flagged, no clear drop, macro not flagged.

Evidence add-on (HF Jobs, 2026-12-10; `round2/hf_jobs/eff/evidence/EVIDENCE_ADDON_RESULTS.md`). Bigger general check, ckpt-50 minus base, paired 95% bootstrap CI: IFEval n=240 -3.33 pp [-7.08, +0.42]; GSM8K n=96 0.00 pp [0.00, 0.00]; MMLU n=192 -3.12 pp [-6.25, -0.52]; tool use n=96 -9.38 pp [-15.62, -4.17]; macro -3.96 pp [-5.89, -2.16]. TL-20 preregistered threshold: PASS (no task flagged, no clear drop, macro not flagged), but the macro CI is entirely below 0, a small general-capability cost relative to base.

Tokens per solved task on vLLM (L3-full, 300 items, seeds 420000-420299, 2,048 tokens, one sample): base 70/300 solved, 8,060 tokens per solved task; ckpt-50 120/300 solved, 4,141 tokens per solved task; ratio 0.514 (95% CI 0.407-0.635); mean tokens per item ratio 0.881 (0.852-0.908); success +16.67 pp [10.85, 22.33]. Measured on one engine with one sample per item; "better and shorter", not "same accuracy, fewer tokens".

## Intended use and limits

Research artifact for the competition. Toy environment (8-bit inputs, 2-layer MLPs). One sample per seed per pass; the headline screen is pass 0, and two more sampling passes were run (TL-20). The n=100 screen success interval is positive only for the paired design (unpaired interval includes 0). The 300-seed ship eval is partial. TL-20 general check: with only 48-96 items per task, it rules out a large regression, not a small one. The IFEval CI reaches -12.5 pp. HF Jobs spend for TL-20: $13.33. Not for production. License follows the base model (Apache-2.0).

## Competition

For the White Circle Halo Competition. Submission code: TODO(Jerry): public fork URL.

Writeup: TODO(Jerry): public writeup URL (the track page asks each card for a link to the writeup).

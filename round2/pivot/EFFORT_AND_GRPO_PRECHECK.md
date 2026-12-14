# Effort, low-effort probe, and offline-GRPO precheck. 2026-12-05 (Europe/London = UTC)

Local $0 checks (items 1, 2, 3, 5) plus the approved e0_effort GPU probe (item 4, cap $0.50). No SFT, no GRPO, no push.

---

## 1. Which effort S0 / S1 / E0 actually ran at

**They ran at 0.1, not at the template default of 0.9.**

The Mini template (`round2/pivot/tok/chat_template.jinja`) does default to 0.9 when the kwarg is unset:

```1:5:round2/pivot/tok/chat_template.jinja
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
...
{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
```

That default is real, but our harness never left the kwarg unset.

| Stage | How the prompt is built | Effort actually passed | Evidence |
|---|---|---|---|
| S0 / S1 sampling | `Renderer.text` pre-renders token ids and POSTs them to `/v1/completions` (no server-side template) | `EFFORT = 0.1` | `pivot_sample.py:16`, `:29`; docstring `:7`. Same class is what `pivot_stage_vllm.run_stage` uses. |
| S0 dry-run (CPU, stored) | Same renderer | 0.1 | `DRYRUN_PROMPTS.md` line 3 and the stored prompt text: `Thinking effort level: 0.1` |
| E0 (and E1/E2/E3 path) | `run_eval.generate.render(..., chat_template_kwargs)` | 0.1 | `pivot_stage_eval.py:47,100,102` (`chat_template_kwargs: {"reasoning_effort": 0.1}` and `generate.render(p, {"reasoning_effort": 0.1})`). `run_eval.py:186-191,200-201` forwards the kwarg into `apply_chat_template`. |
| SFT rows | metadata only | `"minimal"` (= 0.1) | `pivot_filter.py:12,56` |

Stored S1/S0 `prompt_tokens` match a re-render of the same items, but **token count cannot tell 0.1 from 0.9**: both strings tokenize to the same length (E0 L3-full-20000 is 1,784 tokens at 0.1, 0.2, 0.9 and unset). The effort *line* is the check.

Rendered head of the first E0 item through the Mini tokenizer (`/workspace/halo-staging/round2/pivot/tok`, same template as `tok/chat_template.jinja`):

```
<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|><|message_user|><|content_text|>You are an interpretability researcher. A small neural network is in front of you; find the circuit that makes output y2 fire.
```

Unset (or a forgotten kwarg) emits `Thinking effort level: 0.9` instead. The Modal CPU preflight and the GPU probe both re-checked this on the real L3-full-20000 prompt (see item 4): 0.2 / 0.1 / 0.9 / unset all produced the expected line.

So the research hypothesis that “all S0/S1/E0 traces were near-max effort” is **not** what the harness did. The already-run greedy base ladder / E0-base cell (finished 11/30, success 8/30, median 1,565) is a 0.1 result. The new cell in item 4 is **0.2**.

---

## 4. Low-effort base probe (`e0_effort`) — ran under the $0.50 cap

**Approval.** Jerry's card in Andrej's transcript (23:15 UTC, position 807): “Yes, run the effort probe, cap $0.50”.

**Spec.** Base Mini only (no adapter), efforts 0.2 then 0.1, same 30 L3-full E0 items (seeds 20000–20029), greedy T=0, cap 2,048, stop_frac OFF, gen seed 0, same `l3_pass` / `score_pass` / `run_eval.load_generate` path as E0. Guard: `EFFORT_PROBE_LAUNCH_APPROVED=1`. Timeouts set so billed worst case cannot exceed the cap: function **238 s**, deadline **226 s**, launcher worst-case `(238+100)×$0.001414 = $0.4779`, with the remainder reserved for preflight + CPU/memory.

**Before GPU.** Local $0 preflight (`effort_probe/run_local_preflight.py`) verified the effort line at 0.2/0.1/0.9/unset, ran `effort_twin` on the real stage body, and checked the Modal function spec. The first Modal CPU preflight (`ap-4urRyVKDIDeZCbIHZddnHY`) crashed *before any sampling* on an eager `Path.parents[3]` lookup when the module lives at `/code/...` (IndexError). That is the standing one-retry case: the path check was fixed, local preflight re-ran, and Modal CPU preflight was retried once (`ap-CCaMdvK3M6DgDPcCxvfK5R`, PREFLIGHT_OK). On the image, render of L3-full-20000 was:

| kwarg | got | n_tokens |
|---|---:|---:|
| 0.2 | 0.2 | 1,784 |
| 0.1 | 0.1 | 1,784 |
| 0.9 | 0.9 | 1,784 |
| unset | 0.9 | 1,784 |

**GPU.** `ap-2ZO3W4uDZXV59GYwEDsaql`, spawned 23:28:45 UTC, finished cleanly (`done: true`) at 212 s since launch (boot 11.9 s, load 66.1 s). The 0.2 render check on the live model passed (`Thinking effort level: 0.2`, 1,784 prompt tokens). One 30-item chunk ran 144.6 s and was cut by `max_time`, not by the 2,048 cap. Only 2.0 s then remained, so **0.1 was skipped**.

### Results per effort

| effort | finished | finish rate (Wilson 95%) | success | success rate (Wilson 95%) | correct-when-finished | median / p90 finished length | vs E0 base (11/30 fin, 8/30 ok, med 1,565) | go (≥16/30 fin and ≥~70% acc\|fin) |
|---|---|---|---|---|---|---|---|---|
| **0.2** (ran) | **0/30** (all **time-cuts** at 561 tokens; 0 length-cuts) | 0.000 (0.000–0.114) | **0/30** | 0.000 (0.000–0.114) | n/a (none finished) | n/a | Not a like-for-like 2,048-budget comparison: every item was still mid-thinking when the clock ran out | **No** (and not a fair 2,048-token test) |
| **0.1** | not run (2.0 s left) | — | — | — | — | — | The frozen E0-base / ladder2048 greedy cell already *is* this condition | — |

All 30 traces at 0.2 have `n_tokens = 561`, a single `<|content_thinking|>` span, and no `<|content_text|>`. At ~3.9 tok/s in a 30-wide batch, 2,048 tokens would have taken ~530 s, in line with E0's 498 s chunk — so 0.2 did **not** early-stop in the first 561 tokens. We cannot say whether any would have finished under a full 2,048 budget; we can say low effort did not turn these L3 items into short answers in the time the $0.50 cap allowed.

Samples are on volume `halo-runs:pivot/eval/e0_effort/{records,result}.json` and on the box at `round2/pivot/effort_probe/e0_effort/`.

### Spend (Modal billing, hour 23:00 UTC, **provisional** until the hour closes; read 23:34 UTC)

| app | role | H200 | CPU | mem | other | subtotal |
|---|---|---:|---:|---:|---:|---:|
| ap-4urRyVKDIDeZCbIHZddnHY | CPU preflight attempt 1 (path bug, no GPU) | 0 | 0.00062 | 0.00025 | 0 | 0.00087 |
| ap-CCaMdvK3M6DgDPcCxvfK5R | CPU preflight OK | 0 | 0.00035 | 0.00017 | 0 | 0.00052 |
| ap-2ZO3W4uDZXV59GYwEDsaql | GPU probe | 0.31244 | 0.00259 | 0.00070 | 0.00000 | 0.31573 |
| **total** | | | | | | **$0.31712 of $0.50** |

H200 $0.31244 / $0.001414/s ≈ 221 billed seconds vs 212 s function wall.

---

## 2. Truncated L3 traces: reasoning vs tool calls vs tool output

L3 ladder items (S1 pool and E0) are single-turn evidence/ablation prompts. **There are no tools.** Token counts are Mini-tokenizer, completion text split on `<|content_thinking|>`, `<|content_text|>`, `<|message_tool|>`, and `CALL …` lines. Residual vs recorded `n_tokens` is the message/content tags (typically 2 tokens). Caps are 2,048.

“Truncated” = unfinished / `finish_reason=length`. “Correct finished” = frozen S1 candidate (stop, non-empty answer, scorer ok, no second pass); for E0 adapter, scorer-ok and finished.

| set | n | reasoning median / p90 | tool calls med / p90 (n>0) | tool output med / p90 (n>0) | answer (CLAIM) med / p90 | notes |
|---|---:|---:|---|---|---:|---|
| S1 L3 truncated | 1,504 | **2,046 / 2,046** | 0 / 0 (0) | 0 / 0 (0) | 0 / 0 (17 have any answer) | 1,487/1,504 still inside thinking; mean reasoning 2,045.8 |
| S1 L3 finished-correct | 321 | **1,423 / 1,848** | 0 / 0 (0) | 0 / 0 (0) | **36 / 37** | The CLAIM is short; length is almost all reasoning (min 658, max 1,997) |
| E0 adapter truncated | 20 | **2,046 / 2,046** | 0 / 0 (0) | 0 / 0 (0) | 0 / 0 (1 has any answer) | 19/20 reasoning-only |
| E0 adapter finished-correct | 6 | **1,864 / 1,964** | 0 / 0 (0) | 0 / 0 (0) | **37 / 37** | Same pattern, slightly longer thinking than S1 selected L3 |

A length-filter SFT on finished-correct L3 would still be training long reasoning (median ~1.4k–1.9k) plus a ~36-token claim. Truncation is a thinking-loop problem, not tool-output bloat.

Pool: merged S1+S0 already on the box (`merged_samples.jsonl`, 3,122 ladder / 2,082 L3). Details: `effort_probe/TRACES_AND_GROUPS.json`.

---

## 3. Offline GRPO pre-check (non-degenerate groups)

A group = all k samples of one prompt (or all trajectories of one FULL target). finished-correct = frozen S1 candidate (FULL: scorer success, every turn finished, no r2 second pass). truncated/wrong = every other sample. Non-degenerate = at least one of each. Almost every group has k=4 (S1 k=4; a few L3-mini have k=2, min 2).

| level | prompts | non-deg | frac | all-correct | all-bad | in a non-deg group: #correct med (p10–p90) | #bad med | #truncated med |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| L1-full | 180 | **60** | 0.333 | 0 | 120 | 1 (1–2) | 3 | 1 |
| L2-full | 40 | 6 | 0.150 | 32 | 2 | 3 (2–3) | 1 | 0 |
| L2-mid | 40 | 3 | 0.075 | 36 | 1 | 3 (2–3) | 1 | 0 |
| **L2 total** | 80 | **9** | 0.113 | 68 | 3 | 3 (2–3) | 1 | 0 |
| L3-mini | 140 | 48 | 0.343 | 1 | 91 | 1 (1–2) | 3 | 2 |
| L3-mid | 133 | 45 | 0.338 | 3 | 85 | 1 (1–3) | 3 | 2 |
| L3-full | 248 | 82 | 0.331 | 7 | 159 | 2 (1–3) | 2 | 1 |
| **L3 total** | 521 | **175** | 0.336 | 11 | 335 | 1 (1–3) | 3 | 2 |
| ladder all | 781 | **244** | 0.312 | 79 | 458 | 1 (1–3) | 3 | 2 |
| **FULL** | 64 | **23** | 0.359 | 1 | 40 | 2 (1–3) | 2 | 0 |

L3 and L1 have a usable non-deg share (~33%). L2 does not: 68/80 groups are all-correct (degenerate under advantage 0 / `drop_degenerate_groups`). FULL has 23 non-deg groups; failures there are mostly wrong finished trajectories, not truncations. k=4 is on the small side of Halo's 4–16 guidance but is already in the official shape.

---

## 5. Rival offline GRPO Mini config (read-only)

Public repo `github.com/tolani007/halo`, branch `work`, files `examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-secagent-lora.yaml` and the related `scripts/secagent/{generate_and_score_rollouts,security_audit,run_full_pipeline}.sh`. **Not copied into our repo.**

Halo 1.3.0 (our `base_commit` 12fac07e) already ships Offline GRPO (`OfflineGRPOTrainer`, `scripts/training/grpo/offline.py`). Mini has no rollout engine, but offline GRPO does not need one. Compatible in principle on one H200 at EP1.

| Topic | Rival | Ours / what we'd adapt |
|---|---|---|
| Data format | Standard offline GRPO row: `prompt`, `completions`, `rewards`; `drop_degenerate_groups: true`; `test_size: 0.05` | Convert S1 groups (item 3) into that JSONL. One row per prompt, k=4 completions, a scalar reward each. Do not use two rows for one prompt (that would be two groups). |
| Reward | Hybrid: 0.45 functional + 0.45 security (White Circle / static) + **0.10 conciseness gated on functional success**. Conciseness is 1.0 at ≤280 words, linear to 0 at 900, 0 if the functional term is 0, refusals, or unfinished code. | We would need an **interp** analogue: 0 unless finished-correct (frozen scorer, no second pass), then a length-shaping term (token cap 2,048 rather than their word cutoffs). Do not import their security/Baseten scorer. `reasoning_effort_field` is supported by the trainer if we keep it. |
| LoRA | `use_peft: true`, `lora_r: 16`, `lora_alpha: 32`, dropout 0, targets `.*language_model.layers.\d+.self_attn.(q_proj\|k_proj\|v_proj\|relative_position_bias\|o_proj).linear` (the post-5.24 inner `.linear`). Stage 2 is trained on a *merged* Stage-1 BF16 checkpoint with `kl_beta: 0.02`. | Same target-module suffix as `configs/interp-pivot-mini-lora.yaml` (comment: r16 attention LoRA). We could start from base Mini or from the S2 adapter (not a merged full checkpoint). If we want a live KL to S2, we'd merge or point `model_name_or_path` at a merged snapshot; otherwise `kl_beta: 0` against base. |
| Objective | `loss_type: dapo`, `advantage_method: quantile_norm`, `policy_gradient_formulation: prob_weighted`, `min_log_prob: -3.0`, `initial_min_log_prob: -0.6`, `use_chunked_grpo_logprobs: true` | These are all 1.3.0 knobs (the official GSM8K recipe uses dapo + initial_min_log_prob). Fine to reuse as a starting recipe; no code copy required. |
| Length / memory | `max_prompt_length: 1536`, `max_completion_length: 2560`, batch 1, accum 8, grad checkpoint reentrant, 1 GPU EP1. Pipeline script sizes rollout batch by GPU RAM (H200-class 141 GiB → rollout batch 8). | **1536 would truncate our L3 prompts** (E0 L3-full-20000 is 1,784 tokens). Raise `max_prompt_length` to at least ~2,048 and keep `max_completion_length` ≥ 2,048. S2 SFT peaked 84 GiB on H200 at pack 8,192; a 2,048+2,048 offline-GRPO row should fit on one H200, but must be preflighted. |
| Other | `pad_token: "<\|endoftext\|>"`, `moe_balancing: none`, lr 1.5e-5, 1 epoch, seed 42 | Same pad token as our SFT yaml. Official offline recipes often use 5e-6; theirs is 1.5e-5. |

Nothing here is launched.

---

## Files

- Amendment: `PIVOT_PREREG_AMENDMENT_E0_EFFORT_20261205T232135Z.md`
- Probe code: `modal/pivot_stage_eval.py` (`run_effort_probe`), `modal/modal_pivot_eval.py` (`remote_e0_effort`, timeout 238), `modal/run_pivot.sh`, `modal/pivot_real_effort_preflight.py`
- Local preflight: `effort_probe/run_local_preflight.py`, `effort_probe/LOCAL_PREFLIGHT.json`
- Item 2–3 numbers: `effort_probe/TRACES_AND_GROUPS.json`
- Probe samples + spend: `effort_probe/e0_effort/`

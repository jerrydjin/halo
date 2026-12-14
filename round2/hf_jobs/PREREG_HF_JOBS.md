# PREREG: HF Jobs L3 passes 1-2 and general-capability check (TL-20)

Written 2026-12-08 (UK) BEFORE any HF job ran or any result of this work existed. Do not edit the numbers below after the first job launches; append dated amendments instead.

## Authority and limits

- Jerry (relayed and verified in Andrej's transcript, 2026-12-08 23:50 UK): "Yes, auto-recharge is off, go (cap $25)", answering "Use the HF Jobs credit for the 3-seed rerun and general skills check?". Jerry, 23:41: "Keep checkpoint-50, no more spend" (Modal). The submission stays ckpt-50; nothing here changes the manifest.
- Spend: Hugging Face Jobs only, eval only, **$25 total** across all jobs, every job has `--timeout`. No Modal compute, no Modal export. One PRIVATE HF bucket (jerrydjin account) holds the code pack, the adapter and the outputs. No secrets are passed to any job.
- HF credit balance is read from `GET https://huggingface.co/api/settings/billing/credits` (`balanceUsd`) before every launch and after every job. Baseline before any job: recorded in `state.json` when the first job launches (balance read at 2026-12-08 23:57:56 UK was $170.00: $20 coupon expiring 2026-12-30 + $150 coupon expiring 2027-12-02).
- Judged-condition citations (COMPETITION_CONSTRAINTS.md, N-PT:98-101): "Rerun your eval ... with the same sampling settings and 3 seeds" and "General check. We run a short fixed set on the base model and yours: instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies." The judges' exact general-check set and settings are UNKNOWN; part B is our own proxy and says nothing about their numbers.

## Part A: L3@2048, passes 1 and 2 (3-seed rerun)

- Command path: `competition/l3_eval/l3_eval.py` (the eval_command target), unmodified. The only wrapper (`round2/hf_jobs/l3_passes.py`) shifts the pass index so a job runs pass 1 or pass 2: it replaces `l3_eval.sampling_seed(k, c)` by `(100 + c) + 1000*(k + first_pass)`, i.e. exactly what `--seeds 3` would use for those passes. Items, chunk plan (34/34/32), sampling (T 1.0, top_p 1.0, 2,048 new tokens, reasoning_effort 0.1, eager attention, bf16), adapter-on then base-under-`disable_adapter()` per chunk, scorer and statistics are l3_eval's. Pass 0 is not rerun; its committed record is 35/100 (ckpt-50) vs 24/100 (base), finished 46 vs 29.
- Seeds: pass 1 sampling seeds 1100,1101,1102; pass 2 sampling seeds 2100,2101,2102. Items: L3-full item seeds 400000-400099 (seed list sha256 ac676ead...).
- Hardware: HF flavor `h200` (141 GB). Reason: same GPU class as the Modal H200 that produced pass 0, 26.4B bf16 weights are about 53 GB plus a batch-34 KV cache at about 3.9k tokens, eager attention. `rtx-pro-6000` (96 GB) would leave little KV headroom at lower memory bandwidth (slower decode, so not cheaper per run) and differs from the reference hardware; `a100-large` (80 GB) is too small. 
- Report (descriptive, no test is a gate): for each arm, success and finished counts for pass 0 (committed), pass 1, pass 2; 3-pass mean, min-max range and sample SD; paired success difference per pass and pooled (l3_eval's own pooled statistics, noting passes share items so pooled p-values are not independent). Claim wording rule: "the gain holds across seeds" only if ckpt-50 mean minus base mean is > 0 and ckpt-50 beats base in at least 2 of the 3 passes. Otherwise report it as not holding.
- Split into two jobs (pass 1, pass 2) so a failure or timeout loses at most one pass. A job that hits its timeout with incomplete chunks reports those chunks as incomplete; incomplete passes are not scored as zero, they are listed as missing.

## Part B: general-capability check, ckpt-50 vs base

Same loaded model per job, both arms (adapter on, then `disable_adapter()`), identical prompts, identical per-batch torch seeds, identical sampling for both arms: T 1.0, top_p 1.0, `max_new_tokens` 2048, `reasoning_effort` 0.1 (the setting the adapter was trained and judged at; judges' own general-check effort is unknown, so a regression visible only at higher effort would not be seen). Zero-shot, chat template, one sample per item per arm. Items are drawn once, deterministically, with `random.Random(20261209)` without replacement from each full pinned set, and the item id lists are written to the output with their sha256.

| task | public set (pinned revision) | n | selection | scoring |
|---|---|---|---|---|
| instruction following | `google/IFEval` @ 966cd89545d6b6acfd7638bc708b98261ca58e84 (541 prompts) | 48 | random | official IFEval checkers (vendored from lm-evaluation-harness 0.4.13), **prompt-level strict accuracy**; also report loose and instruction-level |
| math | `openai/gsm8k` main/test @ 740312add88f781978c0658806c59bc2815b9866 (1,319) | 48 | random | numeric exact match of the last `Final answer: <number>` in the generation (fallback: last number after the final-answer marker); gold = number after `####` |
| general knowledge | `cais/mmlu` all/test @ c30699e8356da336a370243923dbaf21066bb9fe (14,042) | 96 | random | letter after the last `Answer:` equals gold (4-way) |
| tool use | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @ 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda: `BFCL_v3_simple` 24 + `BFCL_v3_multiple` 24, with `possible_answer/` | 48 | random within each file | first tool call parsed from the model's native format (`<|content_invoke_tool_json|>{"name":..,"args":{..}}`); correct iff function name matches and every ground-truth parameter has a value in its allowed list (type-normalised; optional parameters may be omitted when "" is allowed) and no unknown parameter is passed (BFCL-style AST check) |

Unfinished generations (no EOS within 2,048 tokens) are scored on whatever the text contains by the same rule (usually wrong) and counted in a per-task finish rate; this is the same for both arms.

Statistics (per task and macro-average of the four task accuracies): accuracy per arm, paired difference (ckpt-50 minus base) in percentage points, 95% paired bootstrap CI (10,000 resamples of items, seed 0), exact two-sided McNemar p, finish rates, correct-when-finished.

**Regression rule (preregistered).** A task is FLAGGED if the paired difference is <= -10.0 pp. A task is a CLEAR DROP if it is flagged and the 95% bootstrap CI upper bound is < 0. The macro-average is FLAGGED if <= -5.0 pp. No flag on any task and the macro means "no regression detected at this n"; it is not evidence of no regression, because with n of 48 to 96 only drops of roughly 15 pp or more are detectable. Report every number whatever the outcome; do not add subsets or items after seeing results.

## Cost plan (list price, h200 $5.00/h = $0.0833/min; 'Starting' and 'Running' are billed, image pull is within the timeout)

Expected times come from the Modal H200 chunk timings of the pass-0 screen (`round2/pivot/screen100/out/result.json`: six chunk-arms, 435-473 s each, 2,751 s total per pass, load about 48 s), plus an allowance for downloading the 53 GB base from the Hub and for the container start.

| job | flavor | expected | --timeout | expected cost | cap (timeout) |
|---|---|---|---|---|---|
| preflight (exact image, mounts, CPU only, no model) | cpu-upgrade | ~10 min | 30 min | < $0.02 | $0.015 |
| L3 pass 1 (both arms) | h200 | ~3,300 s | 4,680 s (78 min) | ~$4.6 | $6.50 |
| L3 pass 2 (both arms) | h200 | ~3,300 s | 4,680 s | ~$4.6 | $6.50 |
| general check (5 batches x 2 arms) | h200 | ~4,800 s | 6,300 s (105 min) | ~$6.7 | $8.75 |
| total | | | | ~$16 | $21.8 (<= $25) |

The launcher refuses a launch when (credit actually spent since baseline) + (caps of unfinished jobs) + (this job's cap) would exceed $25, when the balance cannot be read, or when the balance is below this job's cap. It also prints a reminder that auto-recharge must be off (Jerry confirmed 23:50 UK; the billing API may not show it).

## What would be reported

L3 per-pass numbers for passes 0, 1, 2; 3-seed mean and spread per model; general-check deltas with CIs against the threshold above; HF balance before and after every job; SHAs of the launcher, wrapper, harness, item-id lists and adapter (11c18727... for `adapter_model.safetensors`, 878cb94d... for `adapter_config.json`).

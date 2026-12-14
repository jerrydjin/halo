# Evidence add-on results (ckpt-50 vs base): bigger general check, and tokens per solved task on vLLM

Written 2026-12-10 02:5x UK. Approval: Jerry via Andrej, 2026-12-10 00:46 UK, "Evidence add-on + short retry (~$30)", "Do both: evidence add-on and the short 60-step retry, within the $110 cap". Plan: prereg section 9 of round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md. HF Jobs only, private bucket only.

## IMPORTANT: the confirm-seed block is no longer untouched
Seeds **420000-420299** (the preregistered 300-seed CONFIRM block for the efficiency shot) were used here for the ckpt-50 vs base tokens-per-solved measurement (job 6b19f7e027757469b970fbbf). No candidate checkpoint was evaluated on them, but ckpt-50 and base outcomes on these seeds are now known, so **they are no longer untouched for any future confirm**. A future confirm needs a new fresh seed block with its own overlap check.

## (a) Bigger general-capability check (TL-20 harness general_check.py, select-seed 20261210, one load per job, adapter then base under disable_adapter)
Planned n: IFEval 240, GSM8K 96, MMLU 192, tool use (BFCL) 96 = 624 items (2.6x TL-20's 240).
Jobs: A (ifeval+gsm8k) 6b19f70427757469b970f90f was cut by its 6,300 s timeout (adapter all 7 batches, base batches 0-5); ONE resume job A-r1 6b1a101d27757469b9713e9e completed the missing base batch 6 (5m46s). B (mmlu+tooluse) 6b19f70627757469b970f91a completed in one go (56m37s). All planned items are present for both arms (0 missing).

ckpt-50 minus base, paired, 95% bootstrap CI:

| task | n | ckpt-50 | base | diff | 95% CI | McNemar p | flag |
|---|---|---|---|---|---|---|---|
| IFEval | 240 | 0.8875 (213) | 0.9208 (221) | -3.33 pp | [-7.08, +0.42] | 0.134 | none |
| GSM8K | 96 | 0.9896 (95) | 0.9896 (95) | 0.00 pp | [0.00, 0.00] | 1.0 | none |
| MMLU | 192 | 0.8594 (165) | 0.8906 (171) | -3.12 pp | [-6.25, -0.52] | 0.070 | none |
| Tool use (BFCL) | 96 | 0.8333 (80) | 0.9271 (89) | -9.38 pp | [-15.62, -4.17] | 0.0039 | none |
| Macro (4 tasks) | | 0.8924 | 0.9320 | -3.96 pp | [-5.89, -2.16] | | not flagged |

TL-20 prereg threshold (round2/hf_jobs/PREREG_HF_JOBS.md): a task is FLAGGED if its paired difference is <= -10 pp; CLEAR DROP if flagged and the CI upper bound < 0; the macro is FLAGGED if <= -5 pp.
**Result: PASS on the preregistered rule.** No task is flagged (the closest is tool use at -9.38 pp), there is no clear drop, and the macro (-3.96 pp) is not flagged.
**Stated plainly:** the point estimates are negative on three of the four tasks, and the macro CI lies entirely below 0 (upper bound -2.16 pp), as do the MMLU CI (-0.52) and the tool-use CI (-4.17). So this larger check does not clear the preregistered regression threshold, but it does show a small general-capability cost of ckpt-50 relative to base, clearest on tool use. The earlier small TL-20 check (n = 48/48/96/48, macro +1.56 pp [-2.34, 5.47]) pointed the other way and was too small to see this.
Finish rates: IFEval 0.97 ckpt-50 / 0.95 base; GSM8K, MMLU, tool use about 1.0 both.

## (b) Tokens per solved task on vLLM (judges' serving-setup question)
Job 6b19f7e027757469b970fbbf (vLLM image, one h200, base then merged ckpt-50, one server at a time, same flags and concurrency). Workload: L3-full seeds 420000-420299 (300 items), 2,048 max tokens, T 1.0, effort 0.1, one sample per item, same request seed for both arms. Solved = finished and ok by the frozen scorer.

| | solved | finished | total generated tokens | mean tokens / item | tokens per solved task |
|---|---|---|---|---|---|
| base | 70/300 | 85 | 564,196 | 1,880.7 | 8,059.9 |
| ckpt-50 | 120/300 | 153 | 496,958 | 1,656.5 | 4,141.3 |

- Tokens per solved task ratio ckpt-50 / base = **0.514** (paired bootstrap 95% CI 0.407-0.635).
- Mean generated tokens per item ratio = **0.881** (95% CI 0.852-0.908).
- Success: ckpt-50 120 vs base 70 of 300, **+16.67 pp**, paired Newcombe 95% [10.85, 22.33].
- Throughput about the same (overall 3,973 vs 4,007 tok/s).
Efficiency reading, only what was measured: on this vLLM setup, on L3-full at 2,048 tokens, ckpt-50 solves more items and spends fewer generated tokens per solved task than base. It is "better and shorter", not the "same accuracy, fewer tokens" case, and it is one sample per item on one engine (vLLM nightly f8d35134, merged weights). Truncated items count at the 2,048 cap in both totals.

## Files
evidence/general/summary_A_ifeval_gsm8k_6b1a101d27757469b9713e9e.json, summary_B_mmlu_tooluse_6b19f70627757469b970f91a.json (+ scored_items_*), evidence/tokens_result_6b19f7e027757469b970fbbf.json.

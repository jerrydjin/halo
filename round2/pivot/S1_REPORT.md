# S1 sampling report (Sat 5 Dec 2026, 20:26–20:48 GMT)

**Outcome: stop rule met. 330 counted accepted traces (target 300) in 1,110 s of sampling; spend $1.84 of the $4.40 S1 cap. The in-container post-filter step crashed on a missing module AFTER the data was written (details below), so `result.json` was not written; the dataset and every count here were re-derived on the box with the frozen filter and match the in-container output byte for byte.**
Scope used: S1 only (base Mini, vLLM, T=0.7, top_p 1, max_tokens 2048, k=4; adaptive stop at 300 counted). SFT, evals, repeats: **not started**. Amendment: `PIVOT_PREREG_AMENDMENT_S1_20261205T202405Z.md` (commit 0175f506, before launch).

## Accepted traces (frozen filter: finished, non-empty answer, frozen scorer ok, NO second pass, shortest of 4 per item)
| group | accepted (counted) | detail |
|---|---|---|
| **L1** (L1-full) | **60** | 60/180 items = 33.3% yield; second-pass is the main loss: 255 of 336 correct-and-finished samples rejected |
| **L2** (L2-full + L2-mid) | **60** counted (77 raw; cap 60 by seed order); 29 + 31 rows | 38/40 and 39/40 items accepted |
| **L3** (full / mid / mini) | **186** = 89 + 48 + 49 | yields 35.9% / 36.1% / 35.0% |
| **Full task** (FULL targets) | **24 targets** (21 new + 3 from S0), **120 SFT rows** (one row per turn) | 24/64 targets; trajectories: success 48/256 (18.8%), wrong_circuit 178, truncated 18, distractor 12; second-pass rejects 3, not-all-finished 8 |
| **Total counted** | **330** (informative 246 + L2 60 + FULL 24) vs 300 | **426 SFT rows** (306 ladder rows + 120 FULL turn rows) |
Counted informative includes the 12 carried from S0 (declared in the prereg). Informative item yield **35.1%** (Wilson 31.6–38.7%); S0's point estimate was 33.3% (20.2–49.7%), so the probe's forecast held.
Sampling: 741 ladder items (2,962 samples, 5.20M tokens, 0 request errors, only the last item partial) + 240 FULL trajectories; probe records (160 + 16) merged as declared. Seeds: main pool 300200+, main_full 311000+; the S0 seeds were not re-sampled (they enter only as the 19 carried-in counted traces).

## Length (completion tokens of the selected trace)
| set | n | median | p90 | note |
|---|---|---|---|---|
| informative (L1+L3), the P4 metric | 246 | **1,434** | **1,890** | p10 992, mean 1,428, max 2,018. **No drift flag**: below the 1,700 threshold (S0: 1,560) |
| all ladder accepted incl. L2 | 306 | 1,305 | 1,861 | L2 median 366 |
| L1 | 60 | 1,446 | 1,953 | |
| L3 | 186 | 1,435 | 1,864 | by tier: full 1,291, mid 1,464, mini 1,563 (medians) |
Finish rates at T=0.7: L1 47.2%, L3-full 30.0%, L3-mid 25.9%, L3-mini 25.4%, L2 97–100%. Truncation (1,884 of the 2,802 informative samples, 67%) and second pass (453) are still the dominant rejections; wrong-circuit/features is 63.

## Checks (CPU, `s1_checks.py`, tests `test_s1_checks.py` 6/6)
**Leak check: no leak found.** Against 1,162 eval prompts (ladder items; ladder-rung prompts for every FROZEN 7700–7735 and HELDOUT 20000–20099 seed at every tier; first FULL-task prompt of every eval target):
* exact sha256 prompt collisions: **0** across 666 user messages. The 120 FULL first-turn prompts equal the eval first-turn text **by design** (target-independent template that names only y0/y1/y2); reported separately, not a leak.
* target hashes: exact-param collisions **0**, structural collisions **0** (FULL tier, 330 seeds); per-stratum tier targets (mid/mini/full as actually used in each prompt): **0 of 306**.
* n-gram (8-word shingles, boilerplate removed): median best-single-eval-prompt overlap 21.5%. **One prompt (pv-L2-mid-300521) scored 0.567 vs the 0.5 near-duplicate threshold** against L3-mid seed 20022. I inspected it: 3 of 8 ablation rows coincide (low-resolution mid-tier tables with all-zero neurons), 5 differ, the circuit params differ (exact hash differs) and the causal output differs (y0 vs y1). This is chance overlap, not a duplicate; I left the row in. (My first version of the rule, `S1_CHECKS_v1_initial.json`, flagged 3 such short L2-mid rows; I tightened boilerplate removal and added the per-tier target-hash check after looking at them, so the final rule was refined after seeing the data. The strict script verdict is therefore `pass: false` because of this one row; dropping it would cost 1 of 426 rows if Jerry wants zero flags.)
**Split integrity: pass.** 330 distinct row seeds, min 300001, all in the preregistered pools (probe 16, main 290, probe_full 3, main_full 21); intersection with FROZEN, HELDOUT, LADDER, R1-train, pilot and every project seed file: **0** (15 known sets checked, listed in `S1_CHECKS.json`). The integrity proof for the pools is `SEED_DISJOINT_PROOF.txt` (unchanged).

## Dataset
`/mnt/halo/pivot/sample/filtered/sft_pivot.jsonl` on volume `halo-runs`, 426 rows, 2,156,374 bytes, **sha256 `4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315`** (hash of the volume file after `modal volume get` equals the in-container file; re-running the frozen filter locally on the merged raw files reproduces it exactly). STOP_RULE_OK marker present.

## What went wrong (infra) and what it means
* After writing the filtered dataset and STOP_RULE_OK the stage called `pivot_filter.contamination_check`, which imports `pivot_seeds` → `interp_splits`; `scripts/` is not in the image, so it raised `ModuleNotFoundError`. No `result.json` was written and the function ended in error; vLLM was shut down by the `finally` block. Nothing else depended on it.
* Why the preflight missed it: its stage twin ran the **probe** code path (`name == "probe"`), which does not call `contamination_check`. Lesson for the preflight rule: run the twin for the same stage name and cover the final branch. The in-container contamination check is superseded by `s1_checks.py` (local, stronger). Not retried; no relaunch needed.
* Sampling stats come from the Modal log: last line `2800 requests, 696 items, 1091 s, 4487 tok/s` (steady-state about 4,400–4,500 tok/s vs 3,693 in S0).

## Spend (Modal billing, hour 20:00 GMT, provisional until the hour closes)
| app | what | cost |
|---|---|---|
| `ap-8mAFUwBqvvAv6t6l5fX9vb` | **S1 sampling (GPU)** | **$1.8411** (H200 $1.8080 = 1,279 s; CPU $0.0194; memory $0.0137) |
| `ap-STH9OhEYoU6u1UIS3vdnDA` | S1 CPU preflight (passed) | $0.0013 |
| `ap-ppJHTp87JXLXBS98RUvRvp`, `ap-2XL7l2oGRGxXEzsGPdxxXg` | train-stage CPU preflights (1st failed on a pickling bug of mine, 2nd passed) | ≈$0.0006 so far for one; the other not yet billed (each ≲$0.003) |
S1 total ≈ **$1.84 of $4.40 (41.8%)**; below the $2.43 expected because yield (35.1% vs 33.3%) and steady-state throughput (≈4,450 vs 3,693 tok/s) both beat the probe. Whole pivot to date ≈ **$2.29** (S0 $0.448 + S1 $1.842 + preflights). The app is **stopped, 0 tasks**; the local watchdog was never needed.

## S2 SFT price (NOT approved; train-stage CPU preflight PASSED, no training launched)
Real inputs (tokenized with Mini's chat template, `sft_token_stats.json`): 426 rows, **899,485 tokens/epoch** (mean 2,111/row; FULL 212k, L1 107k, L2 75k, L3 505k; longest row 3,890 ≤ max_length 8,192) × 3 epochs = **2.70M tokens**. Packing at 8,192, accum 8 → ≈59.6k tokens/step → **≈45 optimizer steps**. R1 measured 3.99e-4 s/token (47.6 s/step at 119.2k tokens/step) → ≈**23.8 s/step expected** (accum-8 step time still unmeasured; the fail-fast gate aborts after 3 steps if >36 s/step, >64 GiB, or loss rising).
| | seconds | cost |
|---|---|---|
| expected (45 steps × 23.8 s + 28 s fixed) | ≈1,105 | **$1.56** |
| gate-limit worst (every step at 36 s) | ≈1,650 | $2.33 |
| frozen cap as built (timeout 2,400 s, +100 s overhead) | 2,400 | $3.52 |
| **recommended cap** (timeout ≈1,800 s, deadline ≈1,780 s, +100 s) | 1,800 | **$2.69 → cap $2.70** |
The recommended cap needs the train literals edited (timeout/deadline, launcher table, test table) and a re-run of the train preflight (~$0.001); not done because S2 is not approved.
Train CPU preflight (same image `halo:hopper-1.3.0`, same spec minus GPU): Python 3.12.3 detected, numpy 2.4.6 / yaml / torch 2.11.0+cu130 / transformers 5.24.1 / peft 0.22.0 import, `pivot_stage_train` imports, config, health-gate yaml and competition dir present, volume mounted, deadline arg matches. Report: `s0_logs/preflight_train_report.json`. It did not run the training body (needs GPU/model), so first-step surprises (dataset tokenization, `train_with_gate.py` flags) remain GPU-run risks; the gate stops them after 3 steps (a few tenths of a dollar including model load, not measured).
**Recommendation: GO for S2 at a $2.70 cap** (expected $1.56), if Jerry approves, subject to: (1) edit train literals to the 1,800 s cap and re-preflight; (2) the one-row L2-mid flag above is judged chance (or drop it); (3) known risks: 67% of informative samples are rejected for truncation, so the SFT target is mostly "finish inside 2,048 tokens without re-verifying"; accepted lengths cluster at 1.0–1.9k, so the length gain may be modest (the real test is E0/E1 finish rate vs base); FULL turn rows are 28% of rows but only 6% of completion tokens, and the FULL success rate is 18.8%, so full-task gains are uncertain. Evals (E0 first) are not approved either.

## Files
`round2/pivot/s1_sample/` (sft_pivot.jsonl, YIELD_REPORT.json, accepted_index.json, STOP_RULE_OK, raw samples.jsonl, full.jsonl, vllm.log, S1_CHECKS.json, S1_CHECKS_v1_initial.json, sft_token_stats.json); `s0_logs/` (modal/preflight logs and reports); code: `s1_checks.py`, `s1_checks_v1_initial.py`, `test_s1_checks.py`, preflight fix in `modal/pivot_modal_lib.py` (stringify versions).

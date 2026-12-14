# Pivot preregistration amendment: offline GRPO (stage `grpo`) then E0 for its adapter (stage `e0g`)

Written 2026-12-05 23:57 UTC (UK, 23:57 GMT), **before any GPU launch of this experiment**. Committed before launch.
Authority: Jerry's card, verified by the parent agent: "Yes, offline GRPO then E0, cap $3.50". Base model thinkingmachines/Inkling-2-Mini rev fcd43a42, Halo base_commit 12fac07e.
Not approved and not done: E1, E2, push, Baseten, WC credits, any other spend.

## 1. What is run
1. `grpo` (Modal H200, `modal_pivot_grpo.py`): Halo 1.3.0 `scripts/training/grpo/offline.py` (OfflineGRPOTrainer), LoRA r16/alpha32 on the SFT attention `.linear` targets, over `round2/pivot/grpo/data/grpo_offline_dataset.jsonl`, run through `grpo/train_grpo_with_gate.py` (health gate + metrics recorder + deadline stop-and-save). Config: `configs/grpo-pivot-mini-lora.yaml`; gate: `configs/grpo_health_gate_pivot.yaml`.
2. `e0g` (Modal H200, `modal_pivot_eval.py::remote_e0g`), **only if the training health gate passed**: the same 30 L3-full items (seeds 20000-20029), greedy, reasoning effort 0.1, 2,048 new tokens, the E0 harness unchanged, adapter pass first then base pass in one model load.

## 2. Frozen design
**Data.** S1 pool (`merged_samples.jsonl`, base Mini, effort 0.1, k=4; 2 for one L3-mini item). Train seeds only (>= 300000). Groups kept = at least one accepted AND at least one rejected sample. Strata kept: L3-full/mid/mini and L1-full; L2 dropped; FULL (multi-turn) dropped (see GRPO_PLAN.md section 3). Hard assertions in `build_grpo_dataset.py`: no seed in E0 20000-20029, HELDOUT 20000-20099, FROZEN 7700-7735; no prompt equal to any ladder/E0/interp eval prompt. Result: 311 groups = L3 207 (full 91, mid 55, mini 61) + L1 104; 1,244 rows. dataset sha256 `161305c0...e8a` (pinned in the Modal file and checked in-container).
**Reward.** Accepted = finished by EOS within 2,048 tokens AND non-empty answer AND frozen ladder scorer ok (the predicate E0 counts as success). reward = 0 if not accepted (wrong, truncated, empty, error); 1 + 0.10 b if accepted, b = in-group min-max over accepted lengths (shortest 1, longest 0; 0.5 if a single accepted or a tie). Truncated = 0. Second-pass-correct samples that finished are accepted (the length bonus prefers shorter siblings); the strict S1-SFT rule (second pass excluded) would give L3 175 / L1 60 groups, kept in the report for comparison.
**Optimiser.** loss_type dapo, advantage quantile_norm, prob_weighted, kl_beta 0, min_log_prob -3.0, drop_degenerate_groups, chunked logprobs, bsz 1 x accum 8 (8 rows per optimizer step), lr 1e-4 cosine, warmup 3, max_steps 50, seed 42, max_prompt_length 2048, max_completion_length 2048, gradient checkpointing.

## 3. Preregistered gates
**Health gate (training).** PASS iff all of: (a) every logged loss finite; (b) mean seconds/step (first step excluded) <= 36; (c) peak allocated CUDA memory <= 120 GiB (the in-run gate also aborts at step 3 on (a)(b)(c)); (d) >= 20 optimizer steps completed; (e) trend: last-third mean loss < first-third mean loss, OR the positive-minus-negative mean token-logprob gap (logged `positive/logps_mean` - `negative/logps_mean`) is larger in the last third than in the first third. Offline GRPO has no live reward, so the "reward trend" is this gap. Evaluated by `grpo_callbacks.grpo_health_verdict` on the full-run metrics; the verdict is recorded before E0 starts. The early in-run gate does NOT test "loss falling" (an advantage-weighted loss is zero-mean noise at 3 steps; `max_loss_increase` is set to 1e6 on purpose).
**E0 GO.** adapter finished >= 16/30 AND adapter success (finished and scorer-ok) >= 8/30 AND >= the same-run base arm's success. Otherwise NO-GO. Reported alongside: Wilson 95% intervals, correct-when-finished, median and p90 finished length, both arms, paired finish table, plus the earlier greedy base E0 (finished 11/30, success 8/30, median 1,565).
If the base arm cannot complete in the timeout, GO is judged against the earlier base numbers and the report says so.

## 4. Budget and timeouts (rate $0.001414/s, overhead 100 s per launch, as in all earlier stages)
| stage | function timeout | deadline | worst case |
|---|---|---|---|
| grpo | 1040 s | 1028 s | (1040+100) x 0.001414 = $1.6120 |
| e0g | 1200 s | 1188 s | (1200+100) x 0.001414 = $1.8382 |
| sum | | | $3.4502 |
CPU preflights (two Modal CPU functions, 240-420 s each, 2 cpu / 8 GB at most) are reserved at $0.03. Reserved total $3.4802 <= $3.50. The launcher refuses any launch whose worst case plus `PIVOT_SPENT_USD` exceeds the cap; GRPO is launched with the E0 worst case counted as already spent.
Timeout reasoning. E0 timeout is sized for completion first: the adapter and base passes are each about 500 s (E0 actuals: load ~46 s, adapter chunk 497.7 s, total 544 s), so both passes plus load are about 1,050 s; 1,200 s covers them with a 12% margin, and the cap check came second (it fits). The E0 timeout is never reduced; if the sum did not fit, GRPO steps would be cut instead. GRPO: model load and tokenisation take the first ~3-4 minutes; the deadline callback stops training and saves an adapter 50 s before the stage deadline, so a time-boxed run still yields an adapter; max_steps 50 (expected ~12 s/step from S2's 24.6 s/step on 8x8,192-token packed rows vs 8x~3k-token rows here).

## 5. Stop rules
* Standing rule: one fix-and-retry only for an infra crash before any training step or any sampling, within the same cap; anything else stops and is reported.
* A gate abort (rc 2), a health FAIL, or fewer than 20 steps: no E0 is launched (the launcher requires the `GRPO_HEALTH_PASS` marker for `e0g`). Report and stop.
* Each stage has a detached watchdog that runs `modal app stop` at deadline + 12 s. No run is retried after training or sampling began.
* Exact spend is read from `modal billing report` and reported; it is not estimated.

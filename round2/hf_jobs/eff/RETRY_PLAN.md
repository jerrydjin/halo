# Retry plan (NOT launched, needs Jerry's approval): A2 recipe from ckpt-50 with a mild length penalty, 60 steps, checkpoints 20/40/60

Written 2026-12-09 23:55 UTC (= Europe/London), $0. Context: round2/hf_jobs/eff/NEGATIVE_RESULT_EFFICIENCY_SHOT.md. Nothing in this plan has been launched; the previous approval ended in a STOP ("no rescue spend"), so a retry is a new spend decision.

## 1. Can the existing sampled groups be reused? YES, with no re-tokenizing
- On-policy: all 57,600 rollouts were sampled from merged ckpt-50 (vLLM, T 1.0, effort 0.1). A retry starting from ckpt-50 consumes them on-policy at step 0. Offline GRPO has no importance ratio, so they go stale as the policy moves; that is exactly what the failed run showed after about 25-40 updates (logp -0.6 -> -0.8 -> -4). A short run (60 updates) stays near the start; A2 ran 40 updates the same way.
- Token validity (round2/hf_jobs/eff/token_check/TOKEN_CHECK_OUTPUT.txt): all 30,962 rendered completions end with 200006 (<|content_model_end_sampling|>) after 200010 (<|end_message|>), no EOS inside a body, none over 4,096; the render equals the sampled text + the template's end tokens (30,932/30,962 exact, the rest differ by trailing whitespace). The wrapper's no-eos close is a no-op on these rows. So the stored prompts and completions are valid targets as they are.
- What changes in a retry is only the numbers: the `rewards` column, which groups are kept, and their order. Nothing is re-tokenized and nothing is re-rendered. Per rollout the meta file keeps ok flags and n_tokens (eff_groups_meta.jsonl, in the private bucket groups/eff_main and on the box under /workspace/eff_work/main/groups/), and the rendered file (private bucket out/eff/eff-train_6b19aec7521aa6716e04cdc9/data/eff_groups.jsonl, 169 MB, downloaded to /workspace/eff_work/main/rendered/) is row-aligned with it (8,480 rows, 0 length mismatches, I checked). Rewriting rewards in that file is plain JSON work on the box on CPU (about a minute, $0).
- Selection for the A2 recipe: mixed groups only (A2 dropped all-correct groups). 2,812 mixed groups exist, 2,072 of them (73.7%) have at least 2 correct members, so the length order matters in most; the retry needs 60 x 8 = 480 groups; the first 480 mixed groups in seed order contain 351 such groups. Plenty of data (5.9x).
- Code needed (small, testable on the CPU dry run in plan-only mode before any spend): (1) eff_train_job.py: accept a pre-rendered groups file (skip the in-job render and the raw-sha check, check the new file's sha instead); (2) eff_eval.py: after each candidate arm run the collapse guard and stop the remaining arms when it trips (arm order ckpt50, c20, c40, c60); (3) config: gradient_accumulation_steps 8, max_steps 60, save_steps 20 (A2's yaml with those three diffs).

## 2. The length penalty (coefficient stated; one caveat)
Reward for a correct finished rollout r = 1 - 0.1 x L/4096 (lambda = 0.1: 0.90 to 1.0), wrong = 0, truncated = masked (unchanged). Caveat: the advantage is quantile_norm (rank based), so lambda only fixes the ORDER of rewards inside a group; 0.1 and 0.5 give the same advantages (2 of 2,812 mixed groups differ, by a tie). A penalty that is genuinely mild needs ties, e.g. bucket L into 512-token bins before applying it. The plan keeps lambda 0.1 as asked and flags the bins as an option. A2 itself (correctness only) gave a2_s40 mean tokens 1630 vs 1611 for ckpt-50: no shortening, so any length effect here comes from the order inside mixed groups with at least two correct members.

## 3. Measured rates (checked against A2)
- A2 used 8 groups per step (gradient_accumulation_steps 8): 10.84 s/step mean, peak 65.83 GiB, 40 steps, wall 513 s on Modal. The efficiency shot used 32 groups per step: 39.04 s/step, peak 65.91 GiB, 265 steps. So the retry at 8 groups is about 10.84 s/step (not 39 s).
- Eval (dev job 6b19d8da27757469b970b440): per generate call 473.7 s (34 items), 462.2 s (26 items), 463 s (20 items in the smoke): the time is flat, set by the 2,048-token decode, about 470 s per arm for any batch of up to 34 items. Your 23 s/item/arm holds only near 20 items; for 30 items it gives 690 s/arm. Both are costed below. Overhead outside generation: about 220 s (container start 63 s, model load 39 s, summary and sync).
- h200: $0.08333/min ($5.00/h). Job cap = (ceil(timeout/60) + 1) x $0.08333.

## 4. Stages, timeouts, caps
| stage | what | expected time | expected cost | timeout | cap |
|---|---|---|---|---|---|
| 0 | rebuild the retry groups from the saved data on the box (CPU) | minutes | $0 | n/a | $0 |
| 1 train | 60 steps x 8 groups, lr 5e-5, checkpoints 20/40/60. About 300 s boot and load + 60 x 10.84 s + 3 saves + final sync | 1,070 s | $1.49 | 1,800 s | $2.58 |
| 2 eval (one job, one load) | 30 seeds (20000-20029), arms ckpt-50, c20, c40, c60 in that order, stop after the first collapsed candidate | see below | see below | 3,600 s | $5.08 |
Free pre-check between 1 and 2: read the train log-probs on the box. Do not evaluate a checkpoint whose training window has mean token logp below -1.0 (A2 stayed at -0.55 to -0.67; the failed run was -0.83 at steps 36-40 and -1.67 at 56-60). Guards at n = 30: success >= 6/30, CWF >= 0.5 x ckpt-50's CWF in the same load, empty <= 10%, median finished length >= 300.

| case | eval arms generated | eval time (measured 470 s/arm) | eval cost | total with train | eval time (23 s/item = 690 s/arm) | eval cost | total with train |
|---|---|---|---|---|---|---|---|
| best: c20 trips | 2 | 1,160 s | $1.61 | $3.10 | 1,600 s | $2.22 | $3.71 |
| c40 trips | 3 | 1,630 s | $2.26 | $3.75 | 2,290 s | $3.18 | $4.67 |
| full: all pass | 4 | 2,100 s | $2.92 | $4.41 | 2,980 s | $4.14 | $5.63 |
Worst-case commitment (both caps): $7.67. After it the balance would be at least $90.58 against the $46.67 floor, and cumulative spend $66.08 of the $110 cap, leaving $43.9 of headroom. If a checkpoint passes, the preregistered confirm (3 jobs x 100 seeds, about $13.1 expected, $19.8 caps) is a separate decision and is not included here; the win rule (non-inferiority within 2 pp AND at least 15% fewer tokens on the 300 fresh seeds) stays unchanged.

## 5. Risks stated plainly
- The retry is about 60 updates, more than A2's 40. In the failed run the logp had already dropped to -0.83 by update 40 and -1.67 by update 60 at 32 groups per update. At 8 groups per update with mixed-only groups the drift may be slower (A2 showed none in 40), but it is not shown. c20 is likely safe, c40 borderline, c60 the real test.
- Hypothesis 1 of the negative-result note (all-correct groups) is untested, the retry removes that variable by construction (mixed only), so a pass would not say which factor mattered.
- dev30 is a subset of the already seen dev60; it is a collapse check, not evidence of improvement.

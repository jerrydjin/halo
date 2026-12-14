# Arm C (curriculum GRPO from ckpt-50): STOPPED at stage 1 by the preregistered log-prob gate. No dev60, no winner.

Written 2026-12-08 18:45 UK. Prereg: PREREG_ARM_C_CURRICULUM_20261208T1715Z.md (committed before any arm-C result).

## What ran
- Stage 1 (C1 = OR seeds 620002-620179, 60 seeds). Official-protocol rollout on merged ckpt-50 (vLLM, strength-gated merge): trunk success
  6/60 < 9/60, so the preregistered calibration switch to C0-easy (--rounds 6 --limit 36) fired once. Official records kept in armc/out/s1_official_calib/.
- C0-easy rollout: trunk 26/60; 372 complete groups (k = 4), 282 mixed (75.8% >= 30%), rows sha fccf7479...
- Train (fs_offline_grpo, grpo_r2 loss settings, init ckpt-50 sha 11c18727..., 30 steps, lr 1e-4 cosine, warmup 3): TRAINED_HEALTHY
  (loss and logp-gap trends ok). Adapter /mnt/halo/checkpoints/interp-armc-s1-lora/checkpoint-30, sha 5c9066af8647981d832ca9a647d85c2bf7aaa3669ea7df6e882c24347e1a78da.

## Gate (prereg 3.4: |new - off| > 0.02 AND |new - pi_s| > 0.02 nats/token, 2 fixed completions)
mean log-prob: new -0.7394, off (adapter disabled) -0.7377, init (ckpt-50) -0.7124.
|new - off| = 0.0016 (FAIL), |new - init| = 0.0270 (pass). Verdict FAIL_logprob_gate.
Read: on these completions the stage-1 adapter moved away from ckpt-50 by about as much as ckpt-50 differs from base, landing next to base.
Per prereg 3.5 a stage-1 failure stops arm C with no final candidate, so no merge, level-dev or dev60 was run.

## Caveat found while reading the logs (not a change to the verdict)
The trainer reports 141 update steps per epoch: each GRPO group expands to 4 completion rows (282 x 4 = 1,128 rows, accumulation 8).
So 30 steps covered about 60 of the 282 mixed groups (0.21 epoch), not "30 steps x 8 groups" as the prereg's step formula
(min(30, groups // 8)) assumed. Any rerun should size max_steps from completion rows, or state the fraction of groups used.

## Spend (H200 $0.001414/s, estimates)
official rollout ~$0.65, C0-easy rollout ~$1.04, train ~$0.57 (403 s since launch), CPU preflights ~$0.03. Total ~ $2.29.

# Update 2026-12-08 19:55 UK: stage-1 rerun under amendment A1 (PREREG_ARM_C_AMENDMENT_A1_20261208T1856Z.md, pushed 6c24be07 before launch)
Run ap-aqr1tZR56fjQ5Z0YJlaOPf (the first launch ap-6aGUPKMMEzr7byFdYq1rmR died at 44 s, before any step, because attempt 1's checkpoint-30 occupied the output dir; backed up as
checkpoints/interp-armc-s1-lora-attempt1 with sha verified, then the one infra retry). 141 steps = one epoch over all 282 groups, lr 1e-4 cosine, 1,228 s, same rows (sha fccf7479...).
**Verdict TRAINED_UNHEALTHY** under the UNCHANGED grpo_r2 health gate: "no loss-down and no logp-gap-up trend" (loss first third -0.0454 -> last third +0.0301; logp gap -0.0131 -> -0.1035;
grad_norm median 0.144, max 1.42, all finite). No adapter is released by train_body, so the A1 instrumentation gate did not run and the curriculum stops here per prereg 3.5 (no merge, level-dev or dev60).
Dynamics per 20-step block (mean positive minus negative logp): -0.036, +0.010, -0.111, -0.051, -0.064, -0.068, -0.158, +0.001 (batches differ, so this is noisy). Loss moved from -0.083 to +0.050 then back to -0.167 in the last, lr-0, steps.
Informational only (not a gate, $0): checkpoint-141 (sha fd50bf45b5b07bf0217754f31421410a5483d0780fb780540fdd676cd6233e63) has effective-delta relative change vs ckpt-50 of 1.54
(||dW|| 1.60 vs ckpt-50's 1.04): the adapter moved far, and the health trend says that movement was not along a consistent improving direction.
Reading: with the init, steps, gate files and coverage now all correct, a full epoch of 282 groups at lr 1e-4 on C0-easy rewards did not train healthily. This is a training outcome, not a loading bug.
Nothing here is a win, and a stage-1 result on the easy protocol would only have been progress (amendment 2c). Spend: ~$0.06 (failed launch) + ~$2.5 (rerun, 1,252 s x $0.001414 + start) .

# Update 2026-12-08 21:30 UK: A3 (EXPLORATORY / post-hoc, third gate change): level-dev of the A2 checkpoint-141 vs ckpt-50
Amendment A3 e26ffe76 + addendum dcd0abc3 (both before the evaluation they describe). Level-dev attempt 1 was INCOMPLETE (ckpt-50 phase deadline). Attempt 2 (ap-FqeQJhuqynOC2wl20Z8Jer, levdev T_FN 900)
DONE, both phases complete 30/30, official protocol (4 rounds, 24 calls, cap 2048), 30 recorded level-dev seeds 630001-630091, vLLM on merged weights (strength gate STRENGTH_MATCH r 0.916).
| arm | success | Wilson 95% | finish | buckets |
|---|---|---|---|---|
| ckpt-50 (cur) | 5/30 | 7.3-33.6% | 30/30 | wrong_circuit 23, success 5, distractor 2 |
| A2 ckpt-141 (new, lr 5e-5) | 14/30 | 30.2-63.9% | 30/30 | wrong_circuit 16, success 14 |
Paired exact McNemar (two-sided): new-only 11, cur-only 2, p = 0.0225.
Step-up rule (prereg 3.5, unchanged): success up yes; CWF 0.467 >= 0.083 yes; finish 30 >= 27 yes -> PASSES = "clearly beats ckpt-50" as defined in A3. Level-dev is 30 seeds, OR-only, and exploratory;
it is not a verdict. Next per A3: FULL dev60 (cdev60) launched. No manifest change from any exploratory result.

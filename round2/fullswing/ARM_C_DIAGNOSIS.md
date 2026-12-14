# Arm C stage-1 gate failure: diagnosis ($0, CPU + volume reads). Written 2026-12-08 19:05 UK.

Question: the stage-1 adapter (init ckpt-50) scored |new - off| 0.0016 and |new - ckpt50| 0.027 on the log-prob gate. Did it drift back to base
because of a training or loading bug?

**Answer: no. Init was right, LR/schedule were right, masking/advantages were fine, the gate loaded the right files. The adapter did not
revert to base in weight space: it moved further from base than ckpt-50 is. The "new ~ off" reading comes from the gate's 2-completion
signed mean. One real implementation bug exists, but it is a different one: the step count covered ~60 of 282 groups, not the prereg's 240.**

## Evidence
1. Init from ckpt-50 (not a fresh/zero LoRA)
   - fs_stdout.txt line 519: `[fs] init_adapter /mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50 mode=peft_model
     lora_B={'n_lora_B': 120, 'sha16': '280907f7f06ac373', 'abs_sum': 1267.076570034027} trainable_params=7716864` (live tensors before step 1 =
     ckpt-50's 1267.0766). Init sha check 11c18727... ok (train/result.json `init_sha.ok: true`).
   - Tensor comparison, checkpoint-30 (sha 5c9066af...) vs ckpt-50, same 240 keys, BF16:
     lora_A relative L2 change 3.6% (abs_sum 47523.3 -> 47533.8): A barely moved, as expected when training continues from a loaded A.
     A fresh LoRA would have a re-randomised A (~100% change) and B starting at 0.
     lora_B relative L2 change 78.5% (abs_sum 1267.08 -> 1521.28).
2. Not back to base in weight space (effective delta W = (alpha/r) B A, summed over the 120 modules)
   - ||dW ckpt-50|| = 1.040, ||dW s1|| = 1.275 (ratio 1.23), ||dW s1 - dW ckpt-50|| = 0.820.
   - Per-module cosine(dW s1, dW ckpt-50): median 0.787, min 0.582. Base = dW 0, so s1 is further from base than ckpt-50, in a related direction.
3. LR / schedule: cosine, warmup 3, peak 1e-4 as configured (grpo_metrics.json: step 1 0, step 2 3.3e-5, step 4 1e-4, step 30 3.4e-7).
   (An earlier remark of mine about lr 0 after step 16 came from misaligned log parsing; it is wrong.)
4. Gradients: grad_norm median 0.156 (min 0.054, max 2.855), finite all 30 steps. No vanishing gradient.
5. Masking / advantage zeroing: 1,103 of 1,128 completions (97.8%) have reward != group mean (all 282 groups mixed). The trainer saw 49,841
   unmasked completion tokens in 30 x 8 = 240 rows (~208 tokens/row), in line with completion lengths (median 458 chars). min_log_prob -3
   clamp never binds (negative/logps_unclamped_min -0.58 to -0.89). Nothing wiped out the signal.
6. Gate files: `new` = adapter 'default' loaded from interp-armc-s1-lora/checkpoint-30, `off` = `disable_adapter()`, `init` = ckpt-50 loaded
   as adapter 'init' (modal_armc_train.logprob_gate). Correct.
7. What the gate measured: 2 completions only (first and last row, highest-reward completion each; both are ckpt-50's own samples).
   | completion | reward | tokens | init - off | new - off | new - init |
   |---|---|---|---|---|---|
   | armc-s1-620002-r0 | 1 | 100 | +0.0202 | -0.0037 | -0.0239 |
   | armc-s1-620179-r5 | 2/3 | 202 | +0.0305 | +0.0004 | -0.0301 |
   ckpt-50 rates its own samples ~0.025 nats/token above base; the new adapter rates them ~0.027 below ckpt-50, so it lands at base's level
   on these 2 sequences by coincidence of magnitude. Two scalars cannot tell "reverted to base" from "moved elsewhere".
8. Coverage bug (real): the trainer logs `Num update steps per epoch = 141` and ends at `epoch 0.2128`. Each group row expands to 4
   completion rows (282 x 4 = 1,128; accumulation 8 -> 141 steps/epoch). modal_armc_train.max_steps_for = min(30, groups // 8) assumes
   8 groups per step, so 30 steps = 240 completion rows = ~60 groups (shuffled), not the prereg's "at most 30 steps x 8 groups" = 240 groups.
   Training signal was correspondingly small: logp gap (positive - negative) first third -0.017, last third +0.005.

## Ranked causes of the gate failure
1. Gate measurement (2 completions, signed means; both completions are the init policy's own samples). Explains the reading fully. Strong.
2. Under-coverage (60 of 282 groups, 0.21 epoch; bug vs the prereg). Limits how far the policy moved on these states. Real, moderate.
3. Init/loading bug: ruled out (items 1, 2, 6). 4. LR/schedule: ruled out (3). 5. Masking/advantage zeroing: ruled out (4, 5).

## Consequence
The premise "drifted back to base, so a loading bug" does not hold. It also did not "genuinely unlearn": it moved away from base.
Fixing the coverage bug (steps from completion rows: 141 steps = all 282 groups once, ~20 min at 8.3 s/step, needs T_FN above 1300 s, est
~$2.2) is a legitimate amended rerun. Whether to also change the log-prob gate (e.g. score more completions, or add a weight-space check) is a
gate change after a result, so it is left to Jerry. Nothing relaunched yet.

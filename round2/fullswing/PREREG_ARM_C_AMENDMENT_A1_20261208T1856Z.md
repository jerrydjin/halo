> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# Prereg amendment A1 to PREREG_ARM_C_CURRICULUM_20261208T1715Z.md. Committed BEFORE the stage-1 rerun is launched.

Written 2026-12-08 18:56 UK. Authorised by Jerry (via the parent agent), 2026-12-08 ~18:52 UK: rerun with the coverage fix, change the log-prob gate (disclosed here), add Andrej's wording.

## 1. What happened (record, not spin)
The stage-1 run (ap-3hBMcoWtNxtMKgX2gWtPV9, adapter interp-armc-s1-lora/checkpoint-30 sha 5c9066af8647981d832ca9a647d85c2bf7aaa3669ea7df6e882c24347e1a78da)
trained healthy but **failed the preregistered log-prob gate** (prereg 3.4: |new - off| > 0.02 and |new - ckpt-50| > 0.02 on 2 fixed completions):
|new - off| = 0.0016, |new - ckpt-50| = 0.027, verdict FAIL_logprob_gate, so arm C stopped (ARM_C_RESULT.md). ARM_C_DIAGNOSIS.md (committed 43a99027, before this amendment) found:
- "Init from ckpt-50 ... lora_B abs_sum 1267.0766 before step 1"; checkpoint-30 vs ckpt-50: "lora_A relative L2 change 3.6%, lora_B 78.5%"; effective delta
  norm 1.040 -> 1.275, relative change vs ckpt-50 0.789. No init, LR, masking or loading bug; the adapter did not revert to base.
- "Two scalars cannot tell 'reverted to base' from 'moved elsewhere'": both gate completions were ckpt-50's own samples, ckpt-50 rates them ~0.025 above base,
  the new adapter ~0.027 below ckpt-50, and a signed 2-completion mean cancelled to base's level.
- A real coverage bug: "Num update steps per epoch = 141 ... epoch 0.2128". Each group row is 4 completion rows, accumulation 8; the formula min(30, groups // 8) assumed 8 groups per step,
  so 30 steps covered ~60 of 282 groups, not the prereg's 240.

## 2. Changes (everything else in the prereg and its 5 sections is unchanged)
**2a. Steps (coverage fix).** max_steps = save_steps = ceil(groups x 4 / 8) = one epoch over every mixed group (stage 1: 282 groups -> 141 steps). The ">= 30 steps" cap is replaced by
a cap of 160 steps. Same stage-1 rows (sha256 fccf74798a144f66473efa89947833fc215c461fc01c992b8a1198f321c92d8f, 282 groups from the C0-easy rollout): no new sampling.
LR 1e-4, cosine, warmup 3, loss settings and init ckpt-50 (sha 11c18727...) as before (the schedule now spans 141 steps). The same applies to stages 2 and 3.
Time/cost: train T_FN 2000 s, cap (2000 + 100) x $0.001414 = $2.97 (replaces the prereg's $2.00 train cap); expected ~$2.0-2.2 (141 steps x 8.3 s measured). <= $15 per run holds.

**2b. The log-prob gate is CHANGED after the first stage-1 run failed it.** It is an instrumentation check ("did the adapter actually change and apply"), not an outcome gate; the
two-completion version was underpowered (diagnosis above). New gate, fixed now, before any rerun result; the adapter passes iff BOTH:
 (a) mean over the fixed held-out completions of |logP_new - logP_ckpt50| per token > 0.02 (mean of per-completion absolute differences; not a signed mean);
 (b) effective-delta relative change vs ckpt-50 >= 5%: ||dW_new - dW_ckpt50||_F / ||dW_ckpt50||_F >= 0.05 over all 120 LoRA modules, dW = (alpha/r) B A (scale 2.0), computed from the adapter files (pure numpy).
Held-out set (chosen now): armc/data/heldout_gate.jsonl, sha256 9a237fa0fba54e193a518709e73ef4abd84bc766503ac2cf4b198506cd446c86, 64 completions = ckpt-50's own sampled turns at states r = 0 and r = 2 for the first 32
seeds (sorted) of arm (b)'s dagsample (610013-610072, official 4-round/24-call protocol; seeds outside arm C's train pool 620000-620599, level-dev 630000-630299, dev60 20000-20099, screen 510000-510099,
frozen 7700-7735), built deterministically by armc/build_heldout.py with the training rows' chat template and reasoning effort. Caveat: the first user prompt of these states is the official 4/24 prompt, while the
stage-1 training states used the C0-easy 6/36 prompt. |new - off| and the signed means are reported, not gated. For the record, the first stage-1 adapter would pass (b) (0.789); (a) was not computed on this set (no GPU spent).
Because the gate was changed after seeing a failure, a PASS here is read as "the adapter changed and applied" only. It is never evidence of improvement.

**2c. What counts as a result (Andrej).** A stage-1 win on the easy protocol (C0-easy 6 rounds / 36 calls) counts only as progress, never as a judged-relevant result. The only judged-relevant
outcome is a later stage (or the final candidate) that beats base AND ckpt-50 on the real FULL dev60 (official eval_interp, 4 rounds, 24 calls, cap 2048) under prereg section 4's gates.

## 3. Unchanged, restated
Pick / win rule (prereg 4): success > 4 and > 3; success >= 8; finish >= 48; malformed <= 1; comps right >= 25; CWF >= 0.026786; success >= 3; missing seeds = failures. L3@2048 non-regression (>= 18/60)
and the fresh-seed screen (510000-510099, McNemar alpha 0.05, Bonferroni 0.025 if arm (b) also won; it did not) only for a winner. Level-dev step-up rule (prereg 3.5), strength gate (r in [0.8, 1.2]), the collapse
guards, seeds, hard stop (end of 10 Dec UK), credits ceiling $194, <= $15 per run. Arm (b)'s STOP verdict stands. Procedure after training: merge, hfscore + vscore + strength, levdev, step-up, per prereg.

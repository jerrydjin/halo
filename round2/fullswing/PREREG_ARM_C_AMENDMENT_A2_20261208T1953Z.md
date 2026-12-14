> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# Prereg amendment A2 to PREREG_ARM_C_CURRICULUM_20261208T1715Z.md (after A1). Committed BEFORE the run it describes is launched.

Written 2026-12-08 19:53 UK. Authorised via the parent agent, 2026-12-08 ~19:51 UK, under Jerry's standing Modal budget rule (<= $15 per run; abort if workspace credits used + cap > $194).

## 1. Disclosure: this is a NEW EXPERIMENT started after the arm C stage-1 failures
Arm C stage 1 has now failed twice, and A2 is a further attempt chosen after seeing both results, so it is a forking path and is reported as such:
- Run 1 (30 steps, lr 1e-4, ap-3hBMcoWtNxtMKgX2gWtPV9): healthy, failed the original 2-completion log-prob gate; diagnosis ARM_C_DIAGNOSIS.md (no init/LR/masking bug; coverage bug; underpowered gate).
- Run 2 (A1: 141 steps = one epoch of the 282 groups, lr 1e-4, ap-aqr1tZR56fjQ5Z0YJlaOPf, 6629bec3): **TRAINED_UNHEALTHY** under the unchanged grpo_r2 health gate ("no loss-down and no logp-gap-up
  trend": loss first third -0.0454 -> last third +0.0301; logp gap -0.0131 -> -0.1035). Informational: checkpoint-141 moved 154% in effective delta vs ckpt-50 (||dW|| 1.60 vs 1.04). Reading: lr 1e-4 for 141 steps
  over-moved the adapter without a consistent improving direction. A2 tests that hypothesis; it is a hypothesis, not a finding.

## 2. The change (one knob, plus a diagnostic checkpoint)
- **Learning rate 5e-5** (exactly half of 1e-4, which was the value in runs 1 and 2 and in grpo_r2), cosine schedule, warmup 3 steps, unchanged. Applies to stage 1 and to any later stage.
- Everything else as A1: init ckpt-50 (adapter sha 11c18727...), the same 282 groups (rows sha256 fccf74798a144f66473efa89947833fc215c461fc01c992b8a1198f321c92d8f, C0-easy rollout, no new sampling),
  max_steps = ceil(282 x 4 / 8) = 141 (full coverage), same loss settings, T_FN 2000 s, cap $2.97.
- **Midpoint checkpoint:** save_steps = ceil(141 / 2) = 71, so checkpoint-71 and checkpoint-141 are saved (the trainer also saves the last step). checkpoint-71 is DIAGNOSTIC ONLY: it is not a candidate, is not merged
  and is not evaluated unless a later amendment says so. The released adapter must be the last-step checkpoint-141 (a code guard returns TRAINED_WRONG_CKPT otherwise).
- Output directory: checkpoints/interp-armc-s1-lora is emptied first (run 2's checkpoint-141, sha fd50bf45b5b07bf0217754f31421410a5483d0780fb780540fdd676cd6233e63, is backed up as
  checkpoints/interp-armc-s1-lora-attempt2 with its sha verified).

## 3. Unchanged
The grpo_r2 health gate (a TRAINED_UNHEALTHY verdict stops arm C and closes the FULL arms). Instrumentation gate A1 (mean |dlogp vs ckpt-50| > 0.02 on the fixed 64 held-out completions, sha 9a237fa0...,
AND effective-delta relative change >= 5%) with its reading: a pass means only "the adapter changed and applied". The amendment-A1 wording: a stage-1 win on the easy protocol counts only as progress; the only judged-relevant
result is a later stage or final candidate beating base AND ckpt-50 on the real FULL dev60 (official eval_interp, 4 rounds, 24 calls, cap 2048). All outcome gates (prereg 4: success > 4 and > 3, success >= 8, finish >= 48,
malformed <= 1, comps right >= 25, CWF >= 0.026786, success >= 3, missing = failure), the level-dev step-up rule, strength gate, L3@2048 non-regression, fresh-seed screen (Bonferroni 0.025 not needed: arm (b) did not win), seeds,
hard stop (end of 10 Dec UK), credits ceiling $194 and <= $15 per run. If A2 is unhealthy or fails A1, the FULL arms close out negative (NEGATIVE_RESULT_FULLSWING.md) and no further variant is run without a new instruction.
Reporting at dev60: Wilson 95% CIs for success rates and paired exact McNemar against base and ckpt-50 (the summarizer already reports McNemar).

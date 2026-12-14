> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# Prereg amendment A3 to the arm C prereg (after A1, A2): EXPLORATORY / post-hoc. THIRD gate change. Committed BEFORE the evaluation it describes.

Written 2026-12-08 20:24 UK. Jerry's call via the parent agent, 20:23 UK ("never block on reversible work", "attack the premise").

## 0. Status, stated up front
- **EXPLORATORY / post-hoc.** Chosen after seeing the arm C stage-1 results (run 1 failed the log-prob gate; runs 2 and 3 were TRAINED_UNHEALTHY).
- **No exploratory result from this amendment can change the manifest on its own.** The manifest stays on L3@2048 unless Jerry decides otherwise after a
  confirmatory fresh-seed screen (section 3).
- Third gate change: (1) A1 changed the log-prob gate after the first run failed it; (2) A2 was a new low-LR experiment after run 2 was unhealthy;
  (3) this A3 overrides the A2 statement "a TRAINED_UNHEALTHY verdict stops arm C" and the health-gate outcome for the A2 adapter.

## 1. Evidence quoted (why the health-trend gate is set aside, not overridden blindly)
From NEGATIVE_RESULT_FULLSWING.md closeout: "per-step loss of C-2 (lr 1e-4) and C-3 (lr 5e-5) correlates 1.0000 (mean |diff| 0.0012, max 0.0048). The logged loss is therefore set by which
batch the step sees ... so grpo_r2's 'loss-down / logp-gap-up trend' heuristic cannot detect learning on a one-epoch offline run, and the same heuristic read as a failure at both learning rates."
Weight-space (informational): effective-delta relative change vs ckpt-50 = 0.750 at step 71 and 0.786 at step 141 (lr 5e-5), vs 1.54 at lr 1e-4.

## 2. What is evaluated
- Adapter: the A2 run's LAST-STEP checkpoint-141 (ap-ddUkzDKKHWIlIEV4qz2XJY), /mnt/halo/checkpoints/interp-armc-s1-lora/checkpoint-141,
  adapter sha256 d36ecc10530ea03d77caac455a4a6fdfd345bbf9e7805d9582c96eb2eb55daff. The midpoint checkpoint-71 (sha ee9e46b0...) is NOT evaluated.
- The A1 instrumentation gate is computed for this adapter as well (held-out 64 log-probs + weight-space >= 5%) and reported; it is not the decision here.
- **Held-out set: the preregistered stage-1 LEVEL-DEV set**, the 30 recorded level-dev seeds 630001-630091 (armc/out/seeds_used.json), not used for training; never used in any arm C evaluation so far;
  disjoint from dev60 20000-20099, screen 510000-510099, arm (b) 610013-610072 and the frozen seeds. Protocol: OFFICIAL (4 rounds, 24 calls, cap 2048), trunk only, vLLM on merged weights
  (vLLM only after the strength gate; if it fails, HF + PEFT or stop). ckpt-141 vs ckpt-50 (pi_1), one trunk episode per seed, same seeds both arms.
- Cost by caps: merge + strength gate <= $0.60; level-dev <= $0.80 (together <= $1.40, ~$1.10 expected).

## 3. Decision rule (fixed now)
- **"Clearly beats ckpt-50" on level-dev = the preregistered step-up rule (prereg 3.5), unchanged:** success(new) > success(ckpt-50) AND CWF(new) >= 0.5 x CWF(ckpt-50) AND finish(new) >= finish(ckpt-50) - 3.
  Reported with Wilson 95% CIs and paired exact McNemar (two-sided). With 30 seeds this is underpowered; it is a screen, not a verdict.
- Passes -> run FULL dev60 (cdev60, official eval_interp, HF + PEFT, cap 2048, dev60 = 20000-20029 + 20060-20089, <= $4.25) vs base and ckpt-50, with the UNCHANGED winner rule
  (prereg 4: success > 4 and > 3; success >= 8; finish >= 48; malformed <= 1; comps right >= 25; CWF >= 0.026786; success >= 3; missing = failure) and Wilson CIs + paired McNemar.
- Fails -> record it and **stop arm C for good**.
- dev60 win -> no manifest change by itself. A confirmatory screen on FRESH, NEVER-USED seeds is preregistered in a separate document before it is run (its seeds, size, test, alpha and pass rule),
  and goes back to Jerry.
- Every win, collapse and screen gate stays unchanged. Hard stop end of 10 Dec UK; <= $15 per run; abort if workspace credits used + cap > $194; L3 A2 has priority.

## 4. Addendum 2026-12-08 21:12 UK, after level-dev attempt 1 and BEFORE attempt 2
Attempt 1 (ap-dSGZht2VRfMsZavwxpmAyD) ended INCOMPLETE: the first phase (ckpt-50, `cur`) got half of the 297 s spend guard = 150.7 s and hit its deadline in the final round
(round 4) for 24 of 30 seeds (deadline_skipped 24; complete 6, all wrong_circuit). The `new` phase (A2 ckpt-141) had the full remaining time and completed 30/30 (11 success).
step_up.py counts incomplete as not-success, so its "step_up: true" (new 11 vs cur 0) is an ARTEFACT and is NOT used. On the 6 seeds where ckpt-50 completed: new 2 success, cur 0.
Fix (infrastructure, disclosed): levdev T_FN 450 -> 900 s and cap $0.78 -> $1.42 (guard 297 -> 749.6 s, so each phase gets ~375 s). No change to protocol, seeds, scoring or the decision rule.
Attempt 2 reruns BOTH phases on the same 30 recorded seeds (paired); it is the one allowed infra retry (attempt 1 produced no valid comparison because the baseline was truncated by the deadline).
Attempt-1 records kept in armc/out/s1/levdev_attempt1_incomplete/.

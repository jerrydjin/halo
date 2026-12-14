> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# FULL arms (b) on-policy relabel + C curriculum: STATE (update at every milestone)

Last update: 2026-12-08 20:59 UK. ALL FULL ARMS CLOSED OUT NEGATIVE (NEGATIVE_RESULT_FULLSWING.md, closeout section). ALL FULL ARMS DONE, NEGATIVE: NEGATIVE_RESULT_FULLSWING.md. FULL work stopped. Hard stop for FULL work: end of 2026-12-10 UK (if no clear win, write a negative result in round2/fullswing/ and stop).
Budget (Jerry 16:27 UK, via parent): each run <= $15. Before every launch, credits used (`modal billing summary` Dec + Nov) + cap must be <= $194.
Arm (b) <= $8 total. Arm (b) has priority over C. Leave room for L3 A2 (<= $15). Credits used at 18:24: $115.88 + $32.75 = $148.63.
Worktree /workspace/halo-fsw2 (branch fsw2). Claude sessions launch from /workspace/fullswing-cloud (origin = halo-private).
Poll: /tmp/cc_poll.sh (compares `git ls-remote halo-private refs/heads/claude/*` with /tmp/cc_known.txt). All modal runs use `modal run --detach`.

## Arm (b) DAgger-1: done
- Prereg PREREG_FULLSWING_DAGGER_20261208T1430Z.md + amendments 1 (seeds 610013-610072, gate 0.02), 2 (CWF floor 0.026786, success
  floor 3), 3 (accumulation 8, max_steps 8 = one epoch). All committed before the relevant result.
- dagsample ap-VAXRhfnwZxpWhgc1XI4pKk: ckpt-50 3/60, ~$1.19. Data data/dagger/ 337 rows sha ec93ab1d..., leak check pass.
- Leak-report checker (cloud 8c289c2e, reviewed) + accumulation literal 16 -> 8 in the train preflight (amendment 3). Preflight PASS.
- TRAIN ap-1BYGoDNGPHAGA6spm4xRTq: 8 steps, loss 0.868 -> 0.625, 247.5 s, ~$0.41. Adapter
  /mnt/halo/checkpoints/interp-fullswing-dagger-lora/checkpoint-8, sha 9150fb22dfe57e6dceb276ae35809b87bcda5d90295cf31b85cf5ef654af607b.
  Log-prob gate PASS: |new-off| 0.0795, |new-ckpt50| 0.0555 (> 0.02). runs/daggertrain_1796753692/.
- dagdev60 preflight (--require-adapter --expect-sha) PASS.
## Arm (b): VERDICT STOP
- DAGDEV60 ap-NNWmBoMzY9rbbR6OYVaYkc: dagger 3/60 (base 4, ckpt-50 3), finish 57, malformed 0, comps 27, CWF 0.0526. Items 1, 2 fail; 3a-3e hold.
  DAGGER_DEV60_VERDICT.md/.json, runs/dagdev60_1796754264/. Arm (b) spend ~ $3.5.

## Arm C curriculum: done
- ARM_C_SCOPE.md, PREREG_ARM_C_CURRICULUM_20261208T1715Z.md (before any result), CLOUD_SPEC_ARM_C.md. Glue (cloud 067ac761) reviewed.
- Container fix: REPO path guard in modal_armc_rollout/eval (module sits at /root). Rollout + train preflights PASS.
- Stage 1 seeds recorded (OR 620002-620179 x60; levdev 630001-630091 x30).
- s1 official rollout ap-sXAJP7TR1cdb5ZhqBVSCty: trunk 6/60 < 9/60 -> prereg C0-easy switch. ~$0.65. Kept in armc/out/s1_official_calib/.
- s1 C0-easy rollout ap-vReUVkVTgf8XoIyaIlJHhG (rounds 6, limit 36): trunk 26/60, 282/372 groups mixed (75.8%), 30 steps; ~$1.04.
  Rows armc/data/s1/armc_groups.jsonl sha fccf74798a144f66473efa89947833fc215c461fc01c992b8a1198f321c92d8f (282).
## Arm C: RERUN of stage 1 under amendment A1 (Jerry 18:52 UK)
- Diagnosis ARM_C_DIAGNOSIS.md: no init/LR/masking bug; real coverage bug (30 steps = ~60 of 282 groups); 2-completion gate underpowered.
- PREREG_ARM_C_AMENDMENT_A1_20261208T1856Z.md (pushed 6c24be07 BEFORE launch): steps = ceil(groups*4/8) = 141; gate = held-out 64 (armc/data/heldout_gate.jsonl sha 9a237fa0...)
  mean |dlogp vs ckpt-50| > 0.02 AND weight-space rel change >= 5%; easy-protocol stage win = progress only; all win/collapse/screen gates unchanged.
- Train preflight PASS (max_steps 141, T_FN 2000, cap $2.97). RERUN ap-6aGUPKMMEzr7byFdYq1rmR launched 19:03 UK (detached). Credits used 152.15 before launch.
- Next: pull fullswing/armc/s1/train/result.json (adapter checkpoint-141, sha), merge -> hfscore + vscore -> strength -> levdev -> step_up.py --stage 1, then stage 2/cdev60 per prereg.
- Old first-attempt outputs kept in armc/out/s1/train (committed) and ARM_C_RESULT.md; the volume's s1/train/result.json is overwritten by the rerun.
- RERUN RESULT 19:50 UK (ap-aqr1tZR56fjQ5Z0YJlaOPf, 141 steps): TRAINED_UNHEALTHY under the unchanged health gate (loss up, logp gap down); no adapter released; A1 gate not run;
  curriculum stops per prereg. checkpoint-141 informational weight change vs ckpt-50 = 1.54. Details: ARM_C_RESULT.md update, outputs armc/out/s1/train2/. Arm C spend ~ $4.4 total. Waiting on Jerry for any further variant.
- A2 (PREREG_ARM_C_AMENDMENT_A2_*.md, pushed 08ee8546 before launch): lr 5e-5, same 282 groups, 141 steps, midpoint ckpt-71 diagnostic only. Run 2's adapter backed up (interp-armc-s1-lora-attempt2, sha fd50bf45...).
  A2 TRAIN ap-ddUkzDKKHWIlIEV4qz2XJY launched 20:00 UK (cap $2.97, credits used 157.94 before). Healthy + A1 pass -> merge, hfscore+vscore+strength, levdev, step_up (run_stage.py --stage 1) ... cdev60. Unhealthy/A1 fail -> close out FULL arms in NEGATIVE_RESULT_FULLSWING.md.
- A2 RESULT 20:20 UK: TRAINED_UNHEALTHY (same trend verdict as run 2); health loss is batch-determined (corr 1.0 with the lr-1e-4 run). No adapter, no merge/dev60. Stopped. Outputs armc/out/s1/train3/. Any further variant needs a new instruction (third post-hoc gate change).
- A3 (EXPLORATORY/post-hoc, third gate change) pushed e26ffe76 BEFORE evaluation: level-dev (30 seeds 630001-630091, official protocol) of A2 ckpt-141 (sha d36ecc10...) vs ckpt-50; "clearly beats" = prereg step-up rule.
  Merge DONE (release 2ffaa3b5...), strength STRENGTH_MATCH (r 0.916). LEVEL-DEV ap-dSGZht2VRfMsZavwxpmAyD launched 20:57 UK. Next: pull, step_up.py --stage 1. Pass -> cdev60 (prereg screen for confirmatory fresh seeds first). Fail -> stop arm C for good.
- LEVEL-DEV attempt 1 INCOMPLETE (ckpt-50 phase deadline, 24/30 skipped). Addendum dcd0abc3 raised levdev limit (T_FN 900, cap $1.42). Attempt 2 ap-FqeQJhuqynOC2wl20Z8Jer launched 21:16 UK detached.
- A3 RESULT 21:50 UK: level-dev (attempt 2) ckpt-141 14/30 vs ckpt-50 5/30 (step-up passes, exploratory). FULL dev60 curric 5/60 vs base 4, ckpt-50 3: strict beat yes, minimum >= 8 no -> STOP. Arm C closed for good. NEGATIVE_RESULT_FULLSWING.md updated.

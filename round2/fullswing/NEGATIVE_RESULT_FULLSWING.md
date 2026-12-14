> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# FULL swing (ft-inkling, official eval_interp FULL @ cap 2048): NEGATIVE RESULT. No arm beat base or ckpt-50. Manifest stays on L3@2048.

Written 2026-12-08 18:55 UK, closeout updated 20:30 UK, before the hard stop (end of 10 Dec UK). All three arms were preregistered before their results.

| arm | what | prereg | outcome |
|---|---|---|---|
| (a) scripted-expert SFT | Halo SFT from ckpt-50 on scripted-expert traces | PREREG_FULLSWING_SFT_20261208T1155Z.md | block 20000-20029: 0/30 (base 1, ckpt-50 1); comps right 2 vs 16. Eval stopped early: block 2 could not reach the minimum. DEV60_VERDICT.md |
| (b) DAgger-1 on-policy relabel | ckpt-50 sampled on 610013-610072; guarded expert labels the next action at each of the model's own states; Halo SFT 8 steps lr 5e-5 | PREREG_FULLSWING_DAGGER_20261208T1430Z.md + amendments 1-3 | dev60 3/60 (base 4/60, ckpt-50 3/60); finish 57, malformed 0, comps right 27, CWF 0.0526. Guards 3a-3e hold; 1 (strict beat) and 2 (>= 8) fail. STOP. DAGGER_DEV60_VERDICT.md |
| C curriculum GRPO | OR -> OR+AND -> all, from ckpt-50 | PREREG_ARM_C_CURRICULUM_20261208T1715Z.md | stage 1 trained healthy but failed the log-prob gate (|new - off| 0.0016 < 0.02): stopped, no dev60. ARM_C_RESULT.md |

## What the evidence says
- Arm (a) failed off-policy: the SFT model made 4-5 calls vs the expert's 12-13 and stopped probing.
- Arm (b) fixed that collapse (finish 57/60, calls median 11, malformed 0, CWF above the floor) but did not move success: 3/60, identical to ckpt-50
  (paired McNemar vs ckpt-50: 3 vs 3 discordant). Comps right fell 31 -> 27 and probing fell 15/19 -> 10/14 runs.
  The relabelled data taught the expert's turn format without the expert's component-identification skill.
- Arm C: on OR seeds, ckpt-50's official trunk success was 6/60 (C0-easy 26/60), and GRPO with 282 mixed groups produced an adapter that sits
  next to base on the gate completions. Caveat: 30 steps covered about 60 of the 282 groups (each group = 4 completion rows).
- Across arms, success on FULL dev60 stays at 3-4/60 for every policy tried. fn right given comps right is the bottleneck (3-4 of 27-31).

## Spend (estimates, H200 $0.001414/s)
arm (b) ~ $3.5 (dagsample 1.19, train 0.43, dagdev60 ~1.83, preflights ~0.07; cap was $8). Arm C ~ $2.3. Arm (a): see SPEND_LEDGER.md.
Workspace credits used at 18:52 UK: $118.62 (Dec) + $32.75 (Nov) = $151.37 (ceiling $194).

## Not done (needs Jerry)
No L3 guard or fresh-seed screen ran: they run only for a winner. competition/submission.yaml is unchanged.


## Closeout 2026-12-08 20:30 UK: arm C amendments A1 and A2 (both after the stage-1 failure; reported as forking paths)
| run | change | outcome |
|---|---|---|
| C-1 (30 steps, lr 1e-4) | original prereg | healthy, failed the original 2-completion log-prob gate (diagnosis: gate underpowered; real bug = 30 steps covered ~60 of 282 groups) |
| C-2 = A1 (141 steps, lr 1e-4) | full epoch, held-out 64 + weight-space gate | TRAINED_UNHEALTHY (grpo_r2 health gate, unchanged) |
| C-3 = A2 (141 steps, lr 5e-5, midpoint ckpt 71) | half LR (PREREG_ARM_C_AMENDMENT_A2_*, 08ee8546, before launch) | TRAINED_UNHEALTHY, same reason: loss first third -0.0453 -> last third +0.0300; logp gap -0.0094 -> -0.0836; 1,177 s |
Per the amendments and the unchanged health gate, no adapter was released after C-2 or C-3, the A1 instrumentation gate never ran, and arm C produced no merge, level-dev or dev60. FULL arms (a), (b), C: no winner.

Finding about the health gate (not used to override it): per-step loss of C-2 (lr 1e-4) and C-3 (lr 5e-5) correlates 1.0000 (mean |diff| 0.0012, max 0.0048). The logged loss is therefore set by which
batch the step sees (a fixed shuffled epoch of stored samples), not by what the policy learned, so grpo_r2's "loss-down / logp-gap-up trend" heuristic cannot detect learning on a one-epoch offline run, and the same
heuristic read as a failure at both learning rates. Informational weight-space numbers (not gates, no GPU): effective-delta relative change vs ckpt-50 = 0.750 at step 71 and 0.786 at step 141 (lr 5e-5), against 1.54 at step 141 with lr 1e-4;
the half-LR run stayed near ckpt-50's neighbourhood, the full-LR run overshot it. Whether the half-LR adapter is actually better than ckpt-50 is UNTESTED: it was never evaluated, and nothing here supports a claim that it is.
Replacing the health criterion with an outcome-linked one (e.g. held-out reward-weighted log-prob, or a level-dev check of checkpoint-141 at 1.10 USD) would be a third post-hoc gate change; it is left to Jerry and no further variant was run.

## FULL arms closeout
- (a) scripted-expert SFT: 0/30 on block 1 (base 1, ckpt-50 1), off-policy collapse (4-5 calls vs 12-13).
- (b) DAgger-1: dev60 3/60 vs base 4/60, ckpt-50 3/60; guards pass, strict beat and >= 8 fail. Wilson 95% CI for 3/60 = 1.7-13.7%, base 4/60 = 2.6-15.9%; paired McNemar p = 1.0 against both.
- C curriculum GRPO: stopped at stage 1 three times (gate underpowered / health gate x2), no dev60.
- Across every arm FULL dev60 success stays at 3-4/60 and fn right given comps right (3-4 of 27-31) is the bottleneck. Manifest stays on L3@2048. competition/submission.yaml untouched.
- Spend (estimates): arm (b) ~$3.5; arm C ~$6.4 (rollouts 1.69, three trains ~$0.6 + $1.9 + $1.9, preflights ~$0.2, failed launch ~$0.1). Credits used at 20:25 UK are below $162 of the $194 ceiling.

## Closeout update 2026-12-08 21:55 UK: A3 (EXPLORATORY / post-hoc, third gate change) — held-out level-dev and FULL dev60 of the A2 checkpoint-141
Amendment A3 e26ffe76 + addendum dcd0abc3, both committed before the evaluations. No exploratory result can change the manifest on its own.

Level-dev (30 recorded seeds 630001-630091, official protocol, vLLM merged, strength STRENGTH_MATCH r 0.916; attempt 2 after attempt 1's ckpt-50 phase hit its deadline):
| arm | success | Wilson 95% | finish |
|---|---|---|---|
| ckpt-50 | 5/30 | 7.3-33.6% | 30 |
| A2 ckpt-141 (lr 5e-5) | 14/30 | 30.2-63.9% | 30 |
Paired McNemar two-sided p = 0.0225 (new-only 11, ckpt-50-only 2). Step-up rule passes.

FULL dev60 (official eval_interp, HF + PEFT, cap 2048, 20000-20029 + 20060-20089; ap-GJMV4Hf1Kne3sGLdNy0cAN):
| arm | success | Wilson 95% | finish | malformed | comps right | CWF |
|---|---|---|---|---|---|---|
| base | 4/60 | 2.6-15.9% | 54 | 0 | 31 | 0.074 |
| ckpt-50 | 3/60 | 1.7-13.7% | 56 | 1 | 31 | 0.054 |
| A2 ckpt-141 (curric) | 5/60 | 3.6-18.1% | 57 | 0 | 33 | 0.088 |
Paired McNemar two-sided: curric vs base 2 / 1, p = 1.0; curric vs ckpt-50 4 / 2, p = 0.69. Success by gate: OR 5/20 (base 4/20, ckpt-50 3/20); AND 0/20; AND_NOT 0/20.
Verdict (unchanged prereg rule): strict beat yes (5 > 4, 5 > 3), minimum success >= 8 NO; guards 3a-3e hold. **STOP arm C: no L3 guard, no screen.** Per A3 section 3: record it and stop arm C for good.

Reading: the level-dev gain (14 vs 5 on 30 OR seeds) did not carry to dev60 (5 vs 3-4 of 60). Level-dev is OR-only and n = 30; dev60 mixes three gates and the AND / AND_NOT gates stay at 0 for every arm.
Arm C is closed. FULL arms (a), (b), C: no winner. Manifest stays on L3@2048.
Spend A3 (estimates): merge + scores + strength ~$0.2, level-dev attempts ~$0.4 + $0.43, cdev60 ~$1.4 (923 s). Arm C total ~ $8.8.

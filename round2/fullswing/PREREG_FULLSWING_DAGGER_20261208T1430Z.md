> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# Prereg: FULL swing arm (b), one round of on-policy expert relabelling (DAgger-1) from ckpt-50. Committed before any arm-(b) result.

Written 2026-12-08 14:30 UK. Last FULL shot. Hard stop end of 2026-12-10 UK: if there is no clear win by then, I write it up as a negative
result in round2/fullswing/ and stop. The manifest stays on L3@2048 (COMPETITION_CONSTRAINTS.md, "Decision: the submission targets L3
single-turn at 2,048 (Jerry, 2026-12-08 11:24 UK)"). If this arm wins on dev AND passes its guards, the L3-vs-FULL choice goes back to Jerry.

## 0. Constraints (round2/COMPETITION_CONSTRAINTS.md)
- How training must be done: "**Post-training (`ft-*`):** post-train a model with Halo so it gets measurably better at something useful.
  ... Your training data must not overlap your eval" (R:117). So: SFT through this repo's Halo `scripts/training/sft.py` (via fsw_sft.py,
  init adapter ckpt-50, exactly as arm (a)), and the leak check below.
- Serving: FULL eval through official `eval_interp` with HF transformers + PEFT (`--backend hf`), no vLLM (vLLM 0.35 refuses the
  Halo-keyed adapter). New adapter must pass the HF on/off log-prob gate (section 3) before any eval.

## 1. Why this arm (arm (a) diagnosis, DEV60_VERDICT.md)
Arm (a) SFT on expert-only trajectories: 0/30 on 20000-20029; the model made 4-5 calls (median) vs the expert's 12-13; components-right
fell 16 -> 2. Hypothesis: off-policy transfer. Fix: label the model's OWN states with the expert's next action.

## 2. Data (CPU, $0 except sampling)
- **Sampling seeds**: from 610000 upward, the first 60 seeds whose target does not collide (interp_splits.exact_h or struct_h) with any of:
  frozen 7700-7735, FULL dev 20000-20099 (includes dev60 20000-20029 + 20060-20089 and L3 dev 20000-20059), L3 screens 400000-400319,
  FULL screen/spare 500000-510099, arm (a) train 600000-600242. Leak report committed with the data.
- **Sampler**: ckpt-50 (sha 11c18727...), official eval_interp protocol at --cap 2048 (rounds 4, limit 24, T 1.0, top_p 1.0, effort 0.1,
  HF + PEFT), via the seed-range-only launcher eval_interp_anyseed.py. One sample per seed (k = 1). Records kept as is.
- **States**: for each episode, the prefix before each of the model's assistant turns r = 0..R-1 (history exactly as eval_interp renders it).
- **Expert relabel**: solver_r1.SolverR1(4, 24) behind the same GuardedTarget/GuardedEnv guard as arm (a) (only the seed readable; any other
  read raises LeakError). Its observations are rebuilt ONLY from the results messages in that prefix. The budget is counted from the model's
  prefix: calls left = 24 - calls used in the prefix, rounds left = 4 - r. The prefix's tool calls are replayed on a fresh real InterpEnv and
  every replayed results message must equal the recorded one (assert). If the model's prefix has no per-input reads, the expert's probe
  set comes from its own style RNG (as at its round 0).
- **Keep rule**: from the state, the expert plays on to the end on the real env within the calls/rounds left. The state is kept iff that
  continuation ends in an official-scorer success. Otherwise it is dropped ("expert can't finish within the remaining budget").
  Row = model prefix + the expert's NEXT action only (thinking + calls, or its claim). r1_leak_check.check_row on every expert row.
- **Own claims**: where ckpt-50's final CLAIM has comps_ok (official scorer), keep row = prefix + ckpt-50's own claim turn, and add no
  expert row for that same state (one target per prompt). Note: this keeps some claims whose function is wrong (the brief asks for it, to
  protect the component skill). Reported: how many kept own-claim rows have fn_ok.
- **Upweight**: rows whose target makes >= 1 per-input read_activations call (inputs = list) are duplicated (weight 2).
- Reported: states seen, kept, dropped by reason, rows by type, probing-row share, expert continuation success rate.

## 3. Training (Halo sft.py from ckpt-50)
Same config as arm (a) except: dataset = the arm-(b) rows, learning_rate 5.0e-05 (arm (a): 1.0e-04), one epoch, max_steps <= 12
(arm (a): 23), output_dir interp-fullswing-dagger-lora. Same LoRA (r16/alpha 32, same attention regex), same calibrated health gate
(amendment 2 of arm (a)). After training: HF on/off log-prob gate on 2 fixed completions; adapter_effect_ok = |mean new - mean off| > 0.02
(nats/token, same check as arm (a)). If it fails, no eval and the arm stops.

## 4. Dev pick on FULL dev60 (20000-20029 + 20060-20089), arm (b) only; baselines already measured
| arm | success | finish | malformed | components right | fn right given comps right | probing (read / any) |
|---|---|---|---|---|---|---|
| base | 4 | 54 | 0 | 31 | 4/31 | 14 / 19 |
| ckpt-50 | 3 | 56 | 1 | 31 | 3/31 | 15 / 19 |
(re-scored with eval_metrics: e6371479 records for 20000-20029, ap-CAAeyapSabniSdssEk3Jmj records for 20060-20089, committed under runs/.)
Dev winner iff ALL:
1. strict beat: success > 4 and > 3;   2. minimum: success >= 8/60 (as arm (a));
3. collapse guard: finish >= 54 - 6 = 48, malformed <= 1, components right >= 31 - 6 = 25.
Seeds not completed (guard trip / timeout) count as not success, not finished, components wrong.
Early stop: the launcher runs block 20000-20029 first, then 20060-20089, and skips the second block iff a win is already mathematically
impossible (success after block 1 + 30 < 8). With 30 seeds left this cannot trigger, so in practice both blocks run; stated for completeness.
Mechanism metric (reported, not gating): probing rate (episodes with >= 1 per-input read_activations; with any per-input call), calls used,
fn right given comps right, buckets.

## 5. Only for a dev winner
4. L3@2048 non-regression: L3-full dev60 (20000-20059), forced-stop E0 harness, success >= ckpt-50's 23/60 - 5 = 18.
5. Fresh-seed FULL screen: 510000-510099, base vs arm (b), one-sided exact McNemar alpha 0.05, as arm (a).
Steps 4-5 are not in the $8 below. On a dev win I stop and report, and they run only after the parent confirms budget.

## 6. Budget (checked by cap, not expected cost)
Remote ledger at writing: $25.832179 + $0.372214 pending = $26.204393. Limits: arm (b) total <= $8; each run <= $10; cumulative + cap must stay
<= $38 (keep >= $12 of $50 unspent for L3 and final checks). Before every launch I re-read the remote ledger and abort if the cap could break
either limit.
| run | T_FN | worst (T_FN + 100) x $0.001414 |
|---|---|---|
| sample ckpt-50, 60 seeds | 1,500 s | $2.26 |
| train (<= 12 steps) | 900 s | $1.41 |
| dev60 eval, arm (b) only | 3,000 s | $4.38 |
| CPU preflights | | ~$0.05 |
| **total** | | **$8.10 by cap, so the eval cap is cut to fit**: eval T_FN = 2,900 s ($4.24), total $7.96 |
One infra retry per run only if it crashes before any step or sampling, inside the same cap and the $8.
L3 round 2 has priority: separate worktree, Modal only, never blocks its compute or checkout.

## Amendment 1 (2026-12-08 14:45 UK, before any arm-(b) result or spend)
- Sampling seeds: eval_interp_anyseed takes one contiguous block, so the sample is the first CONTIGUOUS run of 60 collision-free seeds
  from 610000 upward. CPU check against all section-2 ranges (10,799 exact / 10,740 struct reserved hashes): in 610000-610119 only
  610012 collides, so the block is **610013-610072**. The data builder re-runs the check and refuses any colliding seed.
- Log-prob gate (section 3): stated precisely, adapter_effect_ok = |mean new - mean off| > 0.02 AND |mean new - mean ckpt-50| > 0.02 (nats/token).
  Stricter than arm (a)'s 1e-3, because a small LR plus few steps could leave the adapter near ckpt-50.

## Amendment 2 (2026-12-08 16:35 UK, before any arm-(b) result; dagsample, train and dagdev60 not yet launched)
Reason: L3 round 2 (grpo_r2) finished 60/60 with CWF 0.033 vs ckpt-50's 0.677, and a finish/malformed-only collapse guard missed it.
Added to the section 4 collapse guard (both must hold, in addition to items 1-3):
- 3d CWF floor: CWF(arm b) = success / finished on dev60 >= 0.5 x CWF(ckpt-50, dev60). ckpt-50's dev60 CWF from the committed baseline
  records (re-scored with eval_metrics; e6371479 for 20000-20029 + runs/dev30new_1796732469 for 20060-20089) = 3 / 56 = 0.053571, so
  the floor is **0.026786**. Undefined (0 finished) fails. (For reference, base: 4 / 54 = 0.074074.)
- 3e success floor: success(arm b) >= ckpt-50's dev60 success = **3**. (Already implied by items 1-2; stated so it cannot be dropped.)
Budget note (fact, not a rule change): the remote ledger now reads $31.207441 + $0.372214 still pending = $31.579655, leaving $6.420345
under the $38 ceiling, which is less than this arm's remaining caps ($2.27 + $1.42 + $4.25 = $7.94). Each launch is checked by cap against
the ledger at launch time. If dagdev60's $4.25 cap does not fit then, it is NOT launched and I report (no silent T_FN cut).

## Amendment 3 (2026-12-08 17:05 UK, before training; the only arm-(b) output so far is the sample + data, no adapter or eval)
The CPU train preflight packs the 337 written rows (330 train after the 2% split) into 59 packed rows, so one epoch at gradient_accumulation 16
is only 4 optimizer steps at lr 5e-5. That risks failing the 0.02 log-prob gate on a near-zero update. Change: gradient_accumulation_steps
16 -> 8 (one epoch ~ 7-8 steps), max_steps = the preflight's steps_per_epoch_est (<= 12), save_steps = max_steps. Still one epoch, lr 5e-5,
and fewer steps and a lower LR than arm (a) (23 steps, 1e-4). Nothing else changes.

> Historical. The 'hard stop end of 10 Dec' was an internal work stop for FULL arms (closed out negative). Competition deadline: 14 Dec 07:59 UK.

# Prereg: FULL arm C, curriculum GRPO (OR -> OR+AND -> all gates) from ckpt-50. Committed before any arm-C result or spend.

Written 2026-12-08 17:15 UK. Scope and costs: round2/fullswing/ARM_C_SCOPE.md. Hard stop for FULL work: end of 2026-12-10 UK.
Budget (Jerry 2026-12-08 16:27 UK, verified by the parent: "check actually how many credits i have left, feel free to use like 90% of that"):
each run <= $15. Before every launch: credits used (`modal billing summary`, this month + last month, whole workspace) + the launch's cap must be <= $194.
At writing: $109.14 (Dec) + $32.75 (Nov) = $141.89. Arm (b) has priority on any shared step and keeps its <= $8. Room is left for L3 A2 (<= $15).
Arm C plan total, by cap: <= $20 to a dev60 verdict (+ $3.24 L3 guard + $9.34 screen, only for a winner). Every run is logged in SPEND_LEDGER.md.

## 0. Constraints (round2/COMPETITION_CONSTRAINTS.md)
"post-train a model with Halo ... Your training data must not overlap your eval" (R:117). So training uses Halo's own offline GRPO
(scripts/training/grpo/offline.py via round2/pivot/forced_stop_train/fs_offline_grpo.py, init adapter ckpt-50), and the seed leak check below.
The judged eval stays HF + PEFT. vLLM is used only for SAMPLING, on merged weights that passed a strength gate (VLLM_EXPORT_GATE.md, r in [0.8, 1.2], CI contains 1).

## 1. Levels (official generator; gate = GATES[seed % 3], AND = 0, OR = 1, AND_NOT = 2; ARM_C_SCOPE.md section 1)
C1 = OR seeds; C2 = OR + AND seeds; C3 = all seeds. Protocol is official throughout (4 rounds, 24 calls, cap 2048, T 1.0, effort 0.1).
Calibration = stage-1 sampling itself. If ckpt-50's trunk success on C1 is < 15% (< 9/60), C1 switches ONCE to --rounds 6 --limit 36
(C0-easy). No other switch.

## 2. Seeds (fresh, leak-checked against: frozen 7700-7735, 20000-20099, 400000-400319, 500000-510099, 600000-600242, 610013-610072)
- train pool 620000-620599 (6 collisions: 620067, 620132, 620236, 620286, 620435, 620582, all excluded). Per stage: the first 60 unused
  non-colliding seeds of the stage's gate set, in order. No seed is reused across stages.
- level-dev pool 630000-630299 (8 collisions excluded: 630010, 630100, 630103, 630117, 630122, 630196, 630203, 630267). Per stage: the first
  30 non-colliding seeds of that level, unused.
- FULL dev60 (pick) = 20000-20029 + 20060-20089, as arms a/b. Screen = 510000-510099, as before.

## 3. Per-stage procedure (s = 1, 2, 3; policy pi_s, pi_1 = ckpt-50)
1. Weights for vLLM: pi_1 = the existing merged ckpt-50 (gate #3 STRENGTH_MATCH). For s >= 2: convert + merge pi_s (convert_adapter.py,
   merge_adapter.py), then the same strength gate (1,024 tokens, fixed prompt). If it fails, sample that stage with HF + PEFT instead (costlier),
   or stop if that does not fit the budget.
2. Rollouts: per stage seed, one trunk episode with pi_s (official loop, vLLM). At each trunk state r (prefix before assistant turn r): k = 4
   sampled next turns, each rolled out to the end with pi_s. A GRPO group = (state prefix, 4 next turns, 4 rewards).
3. Reward (scorer.py checks, exact): R = (comps_ok + fn_ok + reproduced) / 3. No distractor term. No claim / truncated / malformed = 0.
   Groups whose 4 rewards are all equal are dropped (no signal). Report the mixed-group fraction before training. If < 30%, stop the stage.
4. Train: fs_offline_grpo from pi_s (init adapter), round-1 GRPO loss settings, rows = mixed groups, at most 30 steps x 8 groups,
   same health gate as grpo_r2. HF on/off log-prob gate on the new adapter (|new - off| > 0.02 and |new - pi_s| > 0.02 nats/token).
5. Level-dev (step-up rule, NOT the pick): 30 level-dev seeds, pi_{s+1} vs pi_s, vLLM on merged weights, one trunk episode per seed.
   Step up iff success(pi_{s+1}) > success(pi_s) AND CWF(pi_{s+1}) >= 0.5 x CWF(pi_s) AND finish(pi_{s+1}) >= finish(pi_s) - 3.
   Otherwise stop the curriculum, and the final candidate = the last adapter that passed a step-up (or none, if stage 1 fails: arm C stops, no dev60).

## 4. Pick on FULL dev60 (official eval_interp, HF + PEFT, cap 2048), final candidate only
Baselines (committed records, re-scored): base 4/60 success, 54 finished, 0 malformed, 31 comps right; ckpt-50 3/60, 56, 1, 31; ckpt-50 CWF 3/56.
Winner iff ALL: 1 success > 4 and > 3; 2 success >= 8; 3a finish >= 48; 3b malformed <= 1; 3c comps right >= 25; 3d CWF >= 0.026786
(= 0.5 x 3/56; 0 finished fails); 3e success >= 3. Missing seeds (guard trip) count as failures. Same summarizer logic as
summarize_dagger_dev60.py (arm name "curric").
Only for a winner: 4. L3@2048 non-regression, L3-full dev60 success >= ckpt-50's 23/60 - 5 = 18 (forced-stop E0 harness).
5. Fresh-seed FULL screen 510000-510099, base vs winner, one-sided exact McNemar alpha 0.05. If arm (b) also wins, both are screened
(m = 2, Bonferroni alpha 0.025 each). The manifest choice (L3 vs FULL) goes back to Jerry; nothing in competition/submission.yaml changes here.
Mechanism metrics (reported): success by gate type, probing rate, calls used, fn right given comps right.

## 5. Caps (H200 $0.001414/s; each checked against the credit ceiling at launch)
per stage: merge + gate <= $0.60; rollouts <= $2.00; train <= $2.00; level-dev <= $0.80. dev60 <= $4.25. Total by cap for 3 stages + dev60
<= $20.45. CPU preflight for every new entrypoint. One infra retry per run, only before any step or sampling.

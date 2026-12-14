# PREREG — L3 arm A2: on-policy GRPO from ckpt-50 with arm A's failure cause fixed
Written 2026-12-08 ~16:35 UK, BEFORE any A2 sample, training or eval. Decision basis: Jerry via parent, 16:25 UK Dec 8 ("New arm, same workstream ... Start now"), Andrej's 16:25 budget plan. Champion: ckpt-50 (`/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50`). Judged condition unchanged: L3 single-turn @ 2,048 new tokens, HF+PEFT (round2/COMPETITION_CONSTRAINTS.md).

## 1. Why arm A failed (evidence, FORCED_STOP_ROUND_LOG 13.s/13.q)
- On-policy ckpt-50 samples at max_tokens 2,048: **1,935/4,000 = 48% truncated**. Arm A's round-1 reward gave truncated rollouts reward 0 and kept them in the group, so ~half of every group's negative advantage went to "did not finish", plus a +<=10% shorter-is-better bonus.
- Result on dev60: grpo_r2 **finished 60/60 but succeeded 2/60** (ckpt-50: 34/60 finished, 23/60 success, CWF 0.677). The policy learned "stop early" rather than "be correct".

## 2. What changes vs arm A (and only this)
| | arm A (grpo_r2) | arm A2 (grpo_a2) | why |
|---|---|---|---|
| truncated rollouts | reward 0, in group stats, trained on | **MASKED**: dropped from the group before reward/advantage; no loss on them | removes the "finish at any cost" gradient |
| group validity | >=1 accepted and >=1 rejected among all k | among the **non-truncated** members: >=2 members, >=1 correct and >=1 wrong; otherwise skipped (a group with <2 non-truncated members is skipped) | advantage only over finished members |
| reward | finished-correct + 0.10 x in-group brevity | **correctness only**: 1 if the frozen scorer marks the (finished) answer correct, else 0; no finish term, no brevity term | removes the length pressure |
| training rollout cap | max_tokens 2,048 | **max_tokens 4,096** (judged eval stays 2,048) | fewer truncations, so fewer masked samples |
| optimiser | lr 1e-4 cosine, 50 steps x 8 rows | **lr 5e-5** cosine (warmup 3), **40 steps** x 8 rows, checkpoints at **step 20 and step 40** | smaller step from the champion |
| loss / advantage | dapo, quantile_norm, prob_weighted, kl 0, min_log_prob -3 | unchanged | |
| max_completion_length | 2,048 | 4,096 | matches the rollout cap |
| seeds | 330000.. (first 1000 of the r2 pool) | **fresh from 340000 upward** (see 3) | disjoint |
| sampler | merged ckpt-50 in vLLM (gate #3 STRENGTH_MATCH, VLLM_EXPORT_GATE.md) | same path, same merged weights, T 1.0, top_p 1.0, effort 0.1 | reuse the gated path |
Everything else (strata L3-full/mid/mini + L1-full, frozen scorer pivot_filter.classify, pre-rendered rows by the stock renderer, health gate) is as arm A.

## 3. Seeds (train)
From 340000 upward (arm A used 330000-331802; FULL arms use 500000-510099, 600000+, 610000+; screens 400000-400319; dev/heldout 20000-20099; frozen 7700-7735). Same rejection rules as fresh_seeds_r2.py (project seed sets, pivot pools, round-1 GRPO set, S1 SFT, eval exact/struct target hashes, prompt leak check) PLUS: rejected if its integer or its FULL-tier exact target hash equals any arm-A sampled seed's. Leak report committed with the seed list.

## 4. Size and the usable-group check (before training)
N = 600 seeds x k = 4 (H200, cap $3.25). Report BEFORE training: masked (truncated @4,096) fraction of rollouts, and the fraction of groups usable (>=2 non-truncated, mixed correctness). Training needs >= 160 usable groups (40 steps x 8 rows = 320 rows => <= 2 passes). If fewer: options in order, chosen and recorded in an amendment here BEFORE training: (a) sample more fresh seeds (next prefix of the same pool) within the arm budget; (b) k=8 on a fresh prefix. No change to reward or masking.

## 5. Pick rule (two candidates: step-20 and step-40)
dev60 = L3-full seeds 20000-20059, one model load with arms ckpt50, a2_s20, a2_s40, 2,048 cap, effort 0.1, T 1.0, same sampling seed (same harness as dev60r2). A candidate PASSES iff all hold:
1. success > ckpt-50's success in the same load (strict). (Reference: 23/60 in dev60r2; the same-load value is used.)
2. CWF >= ckpt-50's CWF in the same load.
3. Amended collapse guard: CWF >= 0.5 x ckpt-50's same-load CWF (ref 0.5 x 0.677 = 0.339), AND success >= 12/60 (floor), AND empty/no-answer <= 10%, AND median finished length >= 300.
Two candidates: if both pass, the PICK is the one with higher success; tie -> higher CWF; tie -> step-20 (less drift). If one passes, it is the pick. If none, STOP.
**Confirmation:** dev60 has been looked at twice, so a pick is CONFIRMED only by a fresh-seed screen: 100 fresh L3 seeds never used (from the preregistered 400120-400319 block; first 100), arms base vs ckpt-50 vs pick, paired McNemar exactly as SCREEN100 (screen_gate.py analysis), judged once. Without the screen the result is a dev result only.

## 6. Budget (<= $10 for this arm; remote-ledger cumulative may never exceed $50)
Caps: CPU preflights ~$0.05; sample $3.25; train $1.84 (T 1200 s); dev60 3 arms $4.44 (dev3 shape). Sum of caps ~ $9.58. Ledger at writing $31.207441; FULL arm b may spend up to $8 in parallel. Before each launch: re-read the remote ledger and abort if cumulative + cap > $50. The screen (~$5) does not fit in this arm's $10 after dev60 -> if a pick exists, STOP after dev60 and report (Jerry is being asked to raise the cap).
One infra retry per step only if it crashes before any step/sample. Results written to the volume (`/mnt/halo/pivot/r2_a2sample/`, `/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora/`, `/mnt/halo/pivot/fs_eval/dev60a2/`).

## Amendment 1 (16:50 UK, before any A2 sample/result): budget rule
Jerry 16:27 UK (verified): "check actually how many credits i have left, feel free to use like 90% of that". Replaces the $50 ledger ceiling for section 6: per run <= $15; before every launch, workspace credits used (`modal billing summary`, this + last month) + launch cap must be <= $194 (16:28 baseline $141.76). Arm cap stays <= $10 except the screen, which may take up to $15 per run. **The fresh-seed screen (section 5) is now RUN as soon as it is due** (a pick exists after dev60), not skipped. Screen = 100 fresh seeds 400120-400219, arms base, ckpt-50, pick in one load; paired McNemar pick vs ckpt-50 (and pick vs base) with screen_gate.py as SCREEN100. Nothing else changes.

## Amendment 2 (17:45 UK, after the sample, BEFORE any training): usable-group count below the floor -> sample the next prefix
Sample 1 (ap-sMYH32IExqU97QqAKpDjx4, $1.727611): 600 seeds x 4 = 2,400 rollouts @4,096, 0 errors. **Masked (truncated @4,096): 254/2,400 = 10.6%** (L1-full 7.5%, L3-full 13.5%, L3-mid 11.3%, L3-mini 8.6%). Groups: skipped (<2 non-truncated) 18 (3.0%), all-wrong 17 (2.8%), all-right 459 (76.5%), **usable (mixed among non-truncated) 106 (17.7%)**. 106 < the section-4 floor of 160.
Fix, per section 4 option (a), no change to reward or masking: sample the NEXT 600 seeds of the same leak-checked pool (`out/a2_seed_pool.json` items 600-1199, seeds up to 341200), k=4, same sampler/params, into a separate volume dir (`/mnt/halo/pivot/r2_a2sample2/`), cap $3.26. Expected ~ +106 usable -> ~212 total (>= 160). Groups from both samples are built together with the same builder. If the total is still < 160, train on what exists only if >= 120 (<= 2.7 passes at 320 rows); otherwise stop and report.
Observation (not a rule input): among NON-truncated rollouts at 4,096 most groups are all-correct; ckpt-50's L3 failures at the 2,048 judged cap are mainly length, not wrong answers. A correctness-only reward over finished rollouts therefore carries limited signal for the 2,048 metric; recorded here before any A2 training result.

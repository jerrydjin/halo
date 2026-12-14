# PREREG (amendment B): efficiency RETRY from ckpt-50, binned length reward, internal log-prob guard, 30 fresh dev seeds

Written 2026-12-09 23:5x Europe/London (= UTC), BEFORE any retry job and before the retry code is packed or any retry group file is uploaded. Nothing in this file has been launched.
Cites: round2/hf_jobs/eff/NEGATIVE_RESULT_EFFICIENCY_SHOT.md (the shot collapsed: dev60 ckpt-50 23/60 vs c160 0/60 and c265 0/60, both tripped the CWF and success-floor guards, STOP, submission stays ckpt-50),
round2/hf_jobs/eff/RETRY_PLAN.md (costing), round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md (original prereg; its sections 6 and 7 are referenced below).
Status: a retry is a NEW spend decision. The earlier approval ("Training shot + evidence, cap 110") ended in a STOP with "no rescue spend"; it does not cover this. The launcher refuses retry presets unless
--autorecharge-off-confirmed cites a new approval (text containing the word retry). Platform rules unchanged: HF Jobs only, no Modal, private bucket jerrydjin/halo-tl20-eval only, no public fork or HF repo writes, balance read before and after every job, every job has a timeout.

## B1. What this changes relative to the shot (everything else is the A2 recipe)
| item | shot (collapsed) | retry |
|---|---|---|
| groups | 8,480 rows: 2,812 mixed + 5,668 all-correct | MIXED ONLY: the first 480 mixed groups in ascending seed order (seeds 342012-344549, 480 distinct) |
| reward | r = c (1 - 0.5 L / 4096), continuous | r = c (1 - 0.1 min(floor(L/512), 8) / 8), 512-token bins (B2) |
| per step / steps | 32 groups x 265 | 8 groups x 60 (gradient_accumulation_steps 8, per_device_train_batch_size 1) |
| learning rate | 5e-5 cosine, warmup 3 | 5e-5 cosine, warmup 3 (A2's, unchanged); the cosine runs over 60 steps |
| checkpoints | every 40 | 20, 40, 60 (save_steps 20; save_total_limit 5) |
| in-run guard | none (health gate watched loss and the pos-neg gap trend) | stop + save + clean exit when the rolling mean token log-prob falls below -0.8 (B4) |
| between train and eval | none | pre-filter: skip a checkpoint whose training-window log-prob is below -1.0 (B5) |
| eval | 60 seeds (20000-20059, already seen), 3 arms | 30 FRESH seeds 430000-430029, arms ckpt-50, c20, c40, c60, early stop at the first guard trip (B6) |
Unchanged: init adapter ckpt-50, merged-ckpt-50 on-policy rollouts (T 1.0, effort 0.1, max 4,096 tokens), loss dapo, advantage quantile_norm, prob_weighted, kl_beta 0, min_log_prob -3, LoRA r16/alpha 32 attention-only,
max_prompt_length 2048, max_completion_length 4096, masking of rollouts not finished by EOS within 4,096 tokens. Config: round2/hf_jobs/eff/configs/eff-retry-a2.yaml; key diff vs the A2 config is exactly
max_steps 40 -> 60, save_total_limit 3 -> 5, output_dir and init_adapter path (printed in RETRY_DRYRUN_OUTPUT.txt).

## B2. Reward (exact) and what the binning does
For a rollout that finished by EOS within 4,096 tokens, with L sampled tokens and c = 1 if the frozen scorer calls it correct, else 0:
    r = c * (1 - 0.1 * min(floor(L / 512), 8) / 8)         (equivalently c * (1 - 0.1 * 512 * min(floor(L/512), 8) / 4096))
Values: L < 512: 1.0000; 512-1023: 0.9875; 1024-1535: 0.9750; ... 3584-4095: 0.9125; L = 4096: 0.9000. Wrong finished rollouts get 0. Unfinished rollouts are masked, as before.
Advantages are quantile_norm (norm.ppf((rankdata_average(r) - 0.5)/n)), which depends only on the ORDER of rewards in a group. So the penalty can only (a) order correct above wrong (unchanged) and (b) order correct rollouts
by length bin; two correct rollouts in the same 512-token bin tie and get identical advantages; the length term only separates correct rollouts whose lengths differ by at least one bin boundary.
Binning effect, computed with the real quantile_norm (RETRY_GROUPS_REPORT.json):
- the 480 retry groups: 351 have at least 2 correct members; binning merged at least one pair of correct members (ranking differs from the continuous-length ranking) in 154 groups (44 of them lose the whole length term because all their correct members share one bin);
  307 groups keep a length ordering that differs from correctness-only (A2); 173 groups have advantages identical to A2 (129 have only one correct member, 44 have all correct in one bin). Correct-correct pairs strictly ordered: 764 under the continuous reward, 561 after binning.
- all 2,812 mixed groups: 2,072 with >= 2 correct, ranking changed by binning in 875, length signal kept in 1,794, identical to A2 in 1,018; ordered pairs 4,430 -> 3,370.

## B3. Groups and train job
eff_retry.py build (CPU, from the saved shot data; source shas verified: rendered rows c5f968f88fe4e739ddea6e77aa1230e02bf05c49fb24e1bf10770a647e849420, meta 41db8e8dbe8d5a5a77cb805fcb985fe5b3bf083c1a7825d635ea04d8fdfce67a) writes
eff_retry_groups.jsonl (sha256 4bf4836ac43e8766bfd79ba50a3a623f74bb7dd2844061cb55ceb60f27a6469d, 480 rows, 1,783 completions, 1,038 correct; strata L3-full 250, L3-mid 113, L3-mini 90, L1-full 27) plus eff_retry_expect.json.
Prompts and completions are untouched (every completion ends with the EOS string, checked); only the rewards column changes. The train job (--prerendered) refuses on any sha or row mismatch, skips the render step, and copies the file in.
Train job: timeout 1,800 s, cap 2.58 dollars (h200, 5.00 per hour). Expected: about 300 s boot and load + 60 x 10.84 s (A2's measured step time at 8 groups) + saves + sync, about 1,070 s.

## B4. In-run log-prob guard
Per logged optimiser step the value is the mean of the finite positive/logps_mean and negative/logps_mean (Halo's logged mean token log-prob of positive- and negative-advantage tokens). Window = 5 logged steps (rolling mean of the last 5 values).
When the rolling mean is below -0.8 (checked from the 5th logged step on), the callback sets should_training_stop and should_save, writes LOGP_GUARD_HIT, and the job exits cleanly (verdict LOGP_GUARD_STOP, exit code 0, checkpoint saved at that step, never an eval arm).
Evidence (RETRY_DRYRUN_OUTPUT.txt): synthetic sequences trip or not as intended; a real transformers Trainer (tiny GPT-2, CPU) stops, saves checkpoint-17 and exits cleanly; replay on the failed 265-step run trips at step 40 (rolling -0.805), on A2's 40 logged steps (per-step range -0.69 to -0.49) it never trips.
Limits: the callback is hooked through grpo_callbacks.install exactly like the existing Deadline stop+save callback; its behaviour inside Halo 1.3.0's own trainer is checked only on GPU (Halo's trainer does not import on the box). If the guard trips, the verdict is a stop signal: no continuation, no rescue run.

## B5. Pre-filter between train and eval
After training, for each scheduled checkpoint that exists (20, 40, 60) take the mean of the last 5 logged per-step values up to and including its step; if it is below -1.0 the checkpoint is SKIPPED (not evaluated). Window 5, floor -1.0. The train job writes retry_prefilter.json
and the same logic runs from the CLI (eff_retry.py prefilter) on the box before the eval is launched. If no scheduled checkpoint survives, no eval is launched and the retry ends as a negative result. Replay on the failed run's logs at steps 20/40/60: window means -0.54, -0.805, -1.63 (c60 skipped).
The guard-stop checkpoint, if any, is not an arm.

## B6. Eval (one job, one load) and stop rules
Seeds: 430000-430029 (30 items, L3-full at 2,048 new tokens, effort 0.1, T 1.0, one chunk of 30, sampling seed 100 + chunk + 1000 x 5 = 5100 for chunk 0). Disjoint from everything used so far:
retry_dev_seed_check.py (out/eff_retry_dev_seed_check.json, pass true): 0 hits in 19,944 seed integers found in 418 repo json files, 0 in every known block (screen 400000-400099, a2 fresh 400120-400319, ship300 360000-360299, dev 20000-20099, dev60 20060+, train >= 300000 below 360000, FULL arms 500000-510099, 600000+, frozen 7700-7735),
0 against the confirm block 420000-420299, the efficiency pool 342000-357007 (retry training seeds 342012-344549), dev60 20000-20059, and 0 exact-target hash collisions with any of them.
Arms: one HF+PEFT load, ckpt-50 first (the PEFT default adapter, the reference), then the pre-filtered candidates in the order c20, c40, c60. The loop is arm-major; after each candidate arm the collapse guards are evaluated against ckpt-50 (original prereg section 6 at n = 30):
CWF rate >= 0.5 x ckpt-50's AND success >= ceil(0.2 x 30) = 6 are the STOP guards; empty/unparsed <= 10 percent (<= 3) and median finished length >= 300 are reported guard checks. The first candidate that trips a STOP guard ends the eval at once (later arms are never generated; their records stay absent).
records.json and log.json are rewritten after every batch (per arm here, since 30 items fit one batch of at most 34). Eval timeout 3,600 s, cap 5.08 dollars; expected 220 s load/overhead + about 470 s per arm (flat for a batch of up to 34), worst 690 s per arm.
Dev pick (collapse check, not a win): if no guard tripped, pick the passing arm with the lowest mean tokens among arms with success >= ckpt-50 success - 1 (slack 1 of 30; half of the shot's slack of 3 of 60, rounded down). Otherwise STOP.

## B7. What a result means, and what is not authorised
- A dev pick at n = 30 on fresh seeds is a collapse check plus a rough accuracy and length read. It is NOT a win. ckpt-50 remains the submission. Any claim of a better checkpoint needs the preregistered confirm (300 fresh seeds 420000-420299, paired Newcombe one-sided 95 percent lower bound > -2.0 pp and at least 15 percent fewer mean tokens; original section 7), which is a separate spend decision not made here.
- Stop rules: the in-run guard, the pre-filter leaving nothing, or an eval guard trip each end the retry. No rescue spend, no second retry and no re-run of an infra failure without a new approval. The one infra retry of the shot was used.
- Spend (h200 5.00 per hour; cap = (ceil(timeout/60)+1) x 0.08333): train 2.58, eval 5.08, both open together at most 7.67. Balance now 98.25 (spent 58.42 of the 110 cap incl. open caps); worst case after both caps: 90.58, well above the 46.67 floor; the launcher counts open caps against the floor and the cap and
  refuses otherwise (dry-run proof in RETRY_DRYRUN_OUTPUT.txt). Expected total about 3.1-5.6 dollars (RETRY_PLAN.md).
- Untested and stated: why the shot collapsed is not established (hypothesis: all-correct groups with rank-only length advantages plus many offline updates at 32 groups per step). The retry removes both variables at once, so a pass cannot say which mattered; a failure would not refute the hypothesis either. 60 updates is more than A2's 40 and the failed run's logp was already -0.805 (rolling) at update 40.

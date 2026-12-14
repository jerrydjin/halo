# PREREG: efficiency shot from ckpt-50 ("as accurate and shorter" on L3@2048), HF Jobs

Written 2026-12-09 16:35 UTC (= 16:35 Europe/London), BEFORE any sample, training run or evaluation of this shot. Branch submission-skeleton.
Decision basis: Jerry, via the parent, 2026-12-09 ~16:27 UK, answering an approval card himself: "Training shot + evidence, cap $110" (the parent verified it).
Scope: HF Jobs only, nothing on Modal. $110 cumulative from a balance of $156.67. Stop as soon as the HF balance could fall below $46.67, counting every open job's cap as spent.
Judged condition, unchanged (round2/COMPETITION_CONSTRAINTS.md, lines 57 and 94–128): L3-full, single turn, 2,048 new tokens, HF transformers + PEFT (`competition/l3_eval`), effort 0.1, T 1.0, top_p 1.0.
Deadline: 14 Dec 07:59 UK (COMPETITION_CONSTRAINTS.md line 47). **The submission stays ckpt-50 unless the win rule in section 7 passes.**

## 1. Start point and hypothesis
- Init: ckpt-50, the PEFT adapter at `hf://buckets/jerrydjin/halo-tl20-eval/adapter/ckpt50`.
  - adapter_model.safetensors sha256 11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598
  - adapter_config.json sha256 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0
  - Same bytes as /mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50 (competition/ckpt50/pins.json).
- Hypothesis: ckpt-50's L3 failures at the 2,048 cap are mostly length. In A2, 48% of on-policy samples were truncated at 2,048, and at 4,096 most finished groups were all correct (PREREG_GRPO_A2.md, amendment 2). So a reward that prefers shorter correct answers should cut generated tokens without losing accuracy.

## 2. Pipeline: one round of on-policy sampling, then offline GRPO (the A2 recipe with a new reward)
1. **Sample** (HF Jobs, vLLM image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05`, the image A2 used).
   - Inside the job: convert ckpt-50 to the release module names (grpo_r2/convert_adapter.py), then merge it into the pinned Inkling-2-Mini (rev fcd43a42…) with grpo_r2/merge_adapter.py, the same merged-weights path as gate #3 STRENGTH_MATCH.
   - Serve the merged weights with vLLM. Sampling: k = 4, T 1.0, top_p 1.0, effort 0.1, max_tokens 4,096. This is r2_sample_stage.run_sample, unchanged from A2.
2. **Build groups** (box CPU, $0): `round2/hf_jobs/eff/build_eff_groups.py`.
   - Frozen scorer: pivot_filter.classify. Pre-rendering: stock renderer plus equivalence check, as A2.
   - Reward and selection as in section 3.
3. **Train** (HF Jobs, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`): Halo 1.3.0 `scripts/training/grpo/offline.py` through forced_stop_train/fs_offline_grpo.py with `init_adapter` = ckpt-50, the A2 wrapper unchanged.
   - Checkpoints are mirrored to the private bucket.
   - Resume: Halo's `resume_from_checkpoint: true` from the newest checkpoint mirrored back from the bucket.

## 3. Reward (exact)
For prompt (seed) s and its k = 4 rollouts i:
- **Mask.** A rollout that does not finish by EOS within 4,096 tokens (finish_reason != "stop") is dropped before reward and advantage. It gets no loss. This is A2's masking, unchanged.
- **Correctness.** c_i = 1 if pivot_filter.classify marks the finished rollout finished and ok, else 0. This is A2's scorer.
- **Length.** L_i = completion tokens as vLLM counts them.
- **Reward:** **r_i = c_i · (1 − 0.5 · L_i / 4096)**.
  - A wrong rollout gets 0. A correct one gets a value in (0.5, 1).
  - So any correct rollout outranks any wrong rollout, and among correct rollouts the shorter one wins.
- **Group kept** iff it has at least 2 non-masked members and max(r) − min(r) > 1e-9. All-wrong groups and groups with identical rewards are dropped.
  - Category *mixed*: at least 1 correct and at least 1 wrong.
  - Category *all_correct*: every member correct, lengths differ.
- **Selection.** Keep every mixed group. Add all_correct groups in ascending seed order, up to 2 × n_mixed, so mixed groups make up at least 1/3 of the rows. Rows are then ordered by seed, and the first 32 × S rows are used (section 4).
- **Advantage and loss, unchanged from ckpt-50/A2:** quantile_norm (within-group ranks), dapo, prob_weighted, kl_beta 0, min_log_prob −3, drop_degenerate_groups.
  - Under the rank-based advantage only the order of rewards matters. The 0.5 coefficient fixes the order (wrong < correct-long < correct-short) and nothing else.
- Strata, as A2: L3-full, L3-mid, L3-mini, L1-full (fresh_seeds_r2 schedule).

## 4. Optimiser, step count and the arithmetic (h200)
- lr **5e-5** cosine, warmup 3; LoRA r16/α32 on the ckpt-50 adapter; per_device_batch 1.
- **gradient_accumulation_steps 32** (32 groups per optimiser step; A2 used 8). This gives fewer, less noisy updates per dollar.
- max_prompt_length 2,048, max_completion_length 4,096. save_steps 40. Everything else as configs/fs-grpo-a2-from-ckpt50.yaml.
- **Flavor h200** ($5.00/h = $0.0833/min). Reasons:
  - (a) Memory. Measured peak 65.83 GiB at 4,096 completion tokens (A2 train, forced_stop_train/out/grpo_a2/result.json) and 60.15 GiB at 2,048 (ckpt-50). a100-large has 80 GB, about 14 GB of headroom, and the vLLM merged server at max-model-len 8,192 with 128 sequences was sized on H200 (141 GB).
  - (b) Throughput. Every measured number we have is on H200. Decoding is memory-bandwidth bound (H200 4.8 TB/s vs A100 2.0 TB/s), so a100-large at half the price is expected to be no cheaper per token and about 2× slower in wall time, with deadline risk.
- **Measured inputs** (all Modal H200, same GPU model):
  - ckpt-50: 9.6 s/step at 8 groups, completion ≤ 2,048 (pins.json, GRPO_E0_REPORT).
  - A2: 10.84 s/step at 8 groups, ≤ 4,096, lr 5e-5 (result.json).
  - A2 sampling: 600 seeds × 4 at 4,096 took 1,224 s including 143 s of boot. That is (1,224 − 143)/600 = 1.80 s per seed (grpo_a2/out/sample/result.json).
  - A2 yield: 249 mixed groups from 1,200 seeds = 0.2075 per seed (PREREG_GRPO_A2.md amendment 2, STATE).
- **Per optimiser step at 32 groups:**
  - Training: 4 × 10.84 = 43.4 s → 43.4 × $5/3600 = **$0.0602**.
  - Rows per seed: 3 × 0.2075 = 0.6225 (mixed plus up to 2× all_correct). So 32 / 0.6225 = 51.4 seeds per step.
  - Sampling: 51.4 × 1.80 s = 92.5 s → **$0.1285**.
  - Total: **$0.1887 per step**.
- **Fixed costs:**
  - 4 sample jobs × about 600 s (model download about 20 GB, merge, vLLM boot) = $3.33.
  - The train job's load, tokenisation and 7 checkpoint saves, about 300 s = $0.42.
  - Total about $3.75.
- **S = 280 steps** (8,960 rows, a single pass). (60 − 3.75)/0.1887 = 298, and 280 leaves margin.
  - Sampling: 14,400 seeds (4 chunks × 3,600; seed files below), 57,600 rollouts, 14,400 × 1.80 = 25,920 s = **$36.0**.
  - Training: 280 × 43.4 = 12,152 s = **$16.9**.
  - Fixed: **$3.75**.
  - **Training stage total about $56.7.**
- **Yield rule (set now):** if the 14,400 seeds give fewer than 8,960 rows, S = floor(rows/32). If S < 200, STOP before training and report. The 576 reserve seeds are not used.

## 5. Seeds
- **Train pool**: `round2/hf_jobs/eff/out/eff_seed_pool.json`, 15,000 items, seeds 342000–356999 range (exact min/max in eff_leak_report.json), pool sha256 9c7efc802366255b906e75027831cd27cf6924d81b5f84b1ae3ab5c97f620e73.
  - Built by fresh_seeds_eff.py: the A2/r2 scan and rejection rules, plus A2-pool integers and FULL exact/structural target hashes of the confirm block. Leak check pass (0/0/0).
  - Chunks 0–3: items 0–14399, sha256 a46574127da4…, 6cdba73c4ce5…, 3c49fbbb4904…, 9614ecf3b8ff…
  - Smoke: items 14976–14999.
- **Confirm block (the win rule): L3-full seeds 420000–420299 (n = 300).** `confirm_seed_check.py` → out/eff_confirm_seed_check.json **pass**:
  - No integer hit across 414 repo seed files (19,944 seed integers).
  - No overlap with screen 400000–400099, A2 screen 400120–400319, ship300 360000–360299, dev/heldout 20000–20099, FULL 20060+, train 300000–359999, FULL arms 500000–510099, 600000+, or frozen 7700–7735.
  - No FULL exact-target-hash hit against eval sets, other pools or the train pool. No duplicate targets inside the block.
  - Not used for anything before the confirm run.
- **Dev guard set**: L3-full 20000–20059 (dev60, already seen). It is used only for the collapse guards and the checkpoint pick, never for the win rule.

## 6. Guards, health check, stop rules
- **Training health gate** (`eff/configs/eff_health_gate.yaml`, sft_health_gate semantics, checked after 3 logged steps):
  - s/step ≤ 80 (1.8× the 43.4 estimate)
  - peak ≤ 120 GiB
  - loss finite
  - Abort → rc 2 → STOP.
- After training, fs_stage's grpo_health_verdict must say TRAINED_HEALTHY, else STOP.
- **Collapse guards** (A2's amended guard, carried over), evaluated per checkpoint against ckpt-50 in the same load:
  - CWF ≥ 0.5 × ckpt-50's CWF
  - success ≥ 20% of n (12/60 on dev60; 4/20 on the smoke dev20)
  - empty/no-answer ≤ 10%
  - median finished length ≥ 300
  - **If any evaluated checkpoint trips the CWF or success-floor guard (smoke or training): STOP and report, no confirm, no spending to rescue it** (Jerry's rule).
- **Dev pick** (dev60, one HF+PEFT load at 2,048; arms ckpt-50, checkpoint-160, checkpoint-280). The pick is the passing checkpoint with the lowest mean_tokens_all, provided its success ≥ ckpt-50's same-load success − 3/60. If no checkpoint qualifies: STOP (no confirm).
- **Infra:** one retry, only for a job that crashes before its first training step (or before its first sample, for sample jobs). Resume uses the bucket checkpoints.
- **Spend stop:** a job launches only if (spent so far + all open caps + its cap) ≤ $110 and the live balance − open caps − its cap ≥ $46.67. Every job has a timeout. The balance is read before and after every job.

## 7. Win rule (confirm, 300 fresh seeds 420000–420299, judged once)
- One HF+PEFT load of base Inkling-2-Mini with two adapters (ckpt-50 = "default", pick = "pick"). l3_eval sampling: 2,048 cap, effort 0.1, T 1.0, chunks of ≤ 34, per-chunk sampling seed 100 + chunk + 1000 × job_index.
  - For each chunk, both arms use the same seed.
  - Run as 3 jobs of 100 seeds (420000–099, 420100–199, 420200–299).
  - Frozen ladder scorer, via analyze_screen.analyze (pick = "adapter", ckpt-50 = "base").
- **Success: non-inferiority.** Paired difference d = success(pick) − success(ckpt-50) over the 300 items.
  - Test: **one-sided 95% lower bound of the Newcombe hybrid-score interval for paired proportions (Newcombe 1998, method 10)**, i.e. the lower end of the 90% two-sided interval.
  - Pass iff the lower bound **> −2.0 pp**.
  - The implementation (eff_common.paired_newcombe) is checked against analyze_screen's 95% interval.
- **Tokens:** mean generated tokens over all 300 items (truncated ones count as 2,048), (mean_ckpt50 − mean_pick)/mean_ckpt50 **≥ 15%**. A paired bootstrap 95% CI is reported but is not part of the rule.
- **WIN** iff both pass. Only then may the submission switch to the pick, in a separate, explicitly approved change. Otherwise the submission stays ckpt-50 and the result is reported as is.

## 8. Cost estimate (TL-20 measured rates: an L3 pass of 100 items × 2 arms took about 2,830 s on h200, i.e. 14.15 s per item-arm)
| stage | jobs | expected | cap (timeout) |
|---|---|---|---|
| smoke: sample 24 seeds; train 2+2 steps (resume test); dev20 eval of the smoke ckpt vs ckpt-50 | 3 × h200 | $3.3 | $2.2 + $2.2 + $2.6 = $7.0 (1,500/1,500/1,800 s) |
| training: 4 sample chunks | 4 × h200 | $36.0 + $3.3 | 4 × $12.6 (9,000 s) |
| training: train 280 steps | 1 × h200 | $16.9 + $0.4 | $20.9 (15,000 s) |
| dev guard and pick (60 × 3 arms) | 1 × h200 | $4.0 | $5.9 (4,200 s) |
| confirm 300 × 2 arms | 3 × h200 | 3 × $4.4 = $13.1 | 3 × $6.6 (4,680 s) |
| evidence add-on (section 9) | 3 × h200 | $16.5 | $23.6 |
| contingency (one infra retry; slower steps) | | $16.8 | |
| **total** | | **$110** (expected spend about $93) | |

## 9. Evidence add-on (about $25)
- **(a) Bigger general check** on the submission candidate (the pick if section 7 says WIN, else ckpt-50) vs base. general_check.py (TL-20 harness), `--select-seed 20261210`, `--n ifeval=240,gsm8k=96,mmlu=192,tooluse=96` (624 items, 2.6× TL-20's 240), as 2 jobs (ifeval+gsm8k; mmlu+tooluse).
  - Rate: TL-20 took 3,837 s per 240 items × 2 arms (16.0 s per item).
  - 624 × 16.0 = 9,980 s → **$13.9**. Caps: 2 × $8.8 (6,300 s).
  - Reported as in TL-20: deltas with 95% CIs. No new pass/fail rule.
- **(b) Tokens per solved task on vLLM.** The judges say: "If you claim fewer tokens, fewer tool calls, or lower latency, we measure them on the same serving setup for the base model and yours" (official_sources/notion_ft_post_training/post_training_426c3dbe.md:103). The official sources name no engine.
  - Our eval_command serves through HF+PEFT (COMPETITION_CONSTRAINTS.md line 128). The Inkling 2 page says saved adapters serve on vLLM (official_sources/upstream_agent-docs_models_inkling2.md:32, 99, 111–119, image `halo:vllm-0.1.dev25249`).
  - So we measure on vLLM as well: the same pinned vLLM image as the sampler, merged weights (the strength-matched path), base and candidate one after the other on one h200.
  - Workload: L3-full 420000–420299 at max_tokens 2,048, T 1.0, effort 0.1, one sample each.
  - Metrics: total generated tokens / items solved, mean tokens, and wall-clock tok/s.
  - About 300 × 2 × 1.6k tokens at about 5,000 tok/s = 200 s, plus about 900 s of download, merge and boot for 2 models → **$1.6**, cap $5.9 (4,200 s).
  - The halo:vllm-0.1.dev25249 image is built locally by `make build-vllm-inkling2`. If it is not pullable on HF Jobs, the A2 vLLM nightly is used and that is stated.
- Evidence total about $15.5 expected, caps $23.6.

## 10. Blockers and risks recorded before running
- **Modal-only pieces replaced:**
  - The volume becomes the private bucket: code under code/<sha>/, the adapter under adapter/ckpt50, outputs under out/eff_*.
  - The merged ckpt-50 lived on the Modal volume, so it is rebuilt inside each sample job: download, convert, merge, about 5 min.
  - The staging code (interp/, hcr/, ladder/, round2/r2_second_pass.py from /workspace/halo-staging) is packed into the private bucket (code/<sha>/staging).
  - No reference model is needed (kl_beta 0).
- **vLLM in HF Jobs:** a separate job image (the vLLM nightly). Its Python sits under /opt/uv, so the entry script symlinks it (as Modal's SYMLINK_PY did).
- **HF Jobs limits:** default timeout 30 min, `--timeout` up to 1 day (hub-docs jobs-configuration.md). A job runs once unless `--attempts`; we never pass it. The TL-20 guard capped timeouts at 7,200 s; this shot's guard allows up to 15,000 s.
- **Retrain clause** (post_training_426c3dbe.md:104): the judges retrain the top 5 from recipe and seed. This recipe needs a vLLM sampling stage, so the writeup would have to ship both stages.
- **Selection bias:** dev60 has been seen several times, which is why the win rule uses only the fresh confirm block.

## Amendment A1 (2026-12-09 16:55 UTC, before any job of this shot): clarifications, no rule change
- Erratum, section 5: the pool's seeds run from 342000 to **357007**, not up to 356999. The pool sha256 is unchanged.
- Rendering: the stock renderer (Halo `render_offline_grpo_row`) does not import on the box, whose CPU torch differs from the image's. So the pipeline is:
  - The box builds and freezes the **raw** rows: `eff_groups_raw.jsonl` + meta, with sha256 and row/step counts in `eff_groups_raw_expect.json`.
  - The train job checks those hashes, renders inside the Halo image with the same `build_a2_groups.stock_render` and equivalence check, and records the rendered sha256 in `render.json`.
  - If equivalence fails, the job STOPs.
- **Smoke pass criteria** (section 8). All must hold:
  - (a) The sample job ends DONE with 0 errors.
  - (b) The train job reaches checkpoint-2, then a second run resumes to checkpoint-4 (`resumed: true`). Loss is finite, s/step ≤ 80, peak ≤ 120 GiB. The trend and min-steps parts of the health verdict are not applied to 2+2 steps.
  - (c) The smoke eval (dev20 = L3-full 20000–20019, arms ckpt-50 vs smoke checkpoint-4, one load) passes the CWF guard (≥ 0.5 × ckpt-50) and the success floor (≥ 4/20).
  - **If (c) trips: STOP and report** (Jerry's rule). If (a) or (b) fails before the first sample or step: one infra retry. Otherwise STOP.
- Smoke groups: build_eff_groups.py with `--rows-per-step 4 --steps 4 --min-steps 1` on the 24 smoke seeds.
- Code: round2/hf_jobs/eff/ (eff_common, build_eff_groups, eff_sample_job, eff_train_job, eff_eval, eff_job_entry.sh, eff_launch, eff_pack, eff_dryrun, tests).

## Amendment A2 (2026-12-09 19:4x UTC, before the train job): yield rule applied, S = 265
The four sample jobs finished (57,600 rollouts, 11.2% masked). Groups: 2,834 mixed, 10,620 all-correct, 477 all-wrong, 469 skipped (<2 non-masked). Mixed yield 0.1968 per seed (A2: 0.2075), so the 14,400 seeds give 8,502 rows, fewer than 8,960. By the Yield rule in section 5, S = floor(8502/32) = 265 (>= 200, so no stop). rows used 8,480 (2,812 mixed + 5,668 all-correct), raw sha256 faaa6c5a70effbc41647787f774cca3df3fede6cc39289c3953ea4ffe6f67d29, meta sha256 41db8e8dbe8d5a5a77cb805fcb985fe5b3bf083c1a7825d635ea04d8fdfce67a (record: round2/hf_jobs/eff/main_groups_record/). Cosine schedule runs over 265 steps. Dev-pick arms become ckpt-50, checkpoint-160 and the final checkpoint-265 (in place of checkpoint-280). Expected train cost 265 x 43.4 s = about $16, cap $20.9 unchanged. Nothing else changes.

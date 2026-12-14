# Offline GRPO + E0 for Inkling-2-Mini: plan, design and preflights

Prepared 2026-12-05/06 (UK time = UTC). Base model thinkingmachines/Inkling-2-Mini rev fcd43a42, Halo base_commit 12fac07e, branch `submission-skeleton`, local only.
Approval: Jerry's card (verified by the parent): "Yes, offline GRPO then E0, cap $3.50". Preregistration amendment: `PIVOT_PREREG_AMENDMENT_GRPO_20261205T235700Z.md` (committed before any GPU launch). Files: `round2/pivot/grpo/`, `configs/grpo-pivot-mini-lora.yaml`, `modal/modal_pivot_grpo.py`, `modal/pivot_stage_grpo.py`, `modal/run_pivot.sh` stages `grpo` and `e0g`.

## 1. Dataset (`grpo/data/grpo_offline_dataset.jsonl`, sha256 161305c0...e8a)
Source: S1 pool `merged_samples.jsonl` (base Mini, effort 0.1, k=4; one L3-mini item has k=2). One row per prompt = one group (`prompt`, `completions[k]`, `rewards[k]`, `reasoning_effort: minimal`). Train split only.
| level / stratum | groups in pool | kept (>=1 accepted AND >=1 rejected) | rows |
|---|---|---|---|
| L3-full | 248 | 91 | 364 |
| L3-mid | 133 | 55 | 220 |
| L3-mini | 140 | 61 | 243 |
| **L3 total** | 521 | **207** | 827 |
| L1-full | 180 | **104** | 416 |
| L2 (full+mid) | 80 | 0 (dropped: 68 of 80 are all-correct) | 0 |
| FULL | 64 targets | 0 (dropped, section 3) | 0 |
| **total** | | **311 groups** | **1,244 rows** (575 accepted, 652 truncated, 17 finished-but-wrong; mean reward 0.485) |
Under the strict S1-SFT acceptance rule (second-pass-correct counted as rejected) the same filter gives L3 175 (full 82, mid 45, mini 48) and L1 60, as in the precheck; the adopted reward counts second-pass-correct as accepted (section 2), which is why the counts are 207 / 104.
Assertions that run in `build_grpo_dataset.py` (it exits non-zero otherwise) and again in `test_grpo_prep.py`: every seed >= 300000; none in E0 20000-20029, HELDOUT 20000-20099, FROZEN 7700-7735; no prompt hash equals any ladder/E0/interp eval prompt; groups k in 2..4; each kept group has rewards min 0 and max >= 1. Prompt tokens: median 622, max 1,800 (< `max_prompt_length` 2,048, so nothing is left-truncated). Rendered completions are <= 2,050 tokens; the 652 truncated ones are cut at 2,048 (the template's closing tags fall after the cut: 0 of 652 keep them, so truncated samples are never taught an EOS).

## 2. Reward (`grpo/grpo_reward.py`, frozen)
accepted = finished by EOS (finish_reason stop) within the 2,048-token cap AND non-empty answer channel AND frozen ladder scorer ok. This is exactly the success predicate E0 counts.
`reward = 0` if not accepted (wrong, truncated at the cap, empty answer, error); `reward = 1 + 0.10 * b` if accepted, where b is the in-group length bonus over the accepted samples of the same item: `b = (Lmax - L) / (Lmax - Lmin)` (shortest accepted = 1, longest = 0), and `b = 0.5` if the group has one accepted sample or all accepted lengths tie. So accepted rewards are in [1.00, 1.10] (the bonus is at most ~10% of the reward), and a rejected sample can never outrank an accepted one.
Example group (k=4): lengths 900, 1,500, 2,048 (truncated), 1,200 (finished, wrong). accepted = [T, T, F, F] -> rewards **[1.10, 1.00, 0.0, 0.0]**. Halo's `quantile_norm` (rank-based) turns that into advantages **[+1.150, +0.319, -0.674, -0.674]**: the shortest correct answer is pushed up most, the longer correct one up less, both failures down. Single-accepted group [1.05, 0, 0, 0] -> [+1.150, -0.319, -0.319, -0.319].
Truncated samples score 0 (they are in the group as negatives). Because the advantage method is rank-based, only the ORDER of rewards matters: accepted-by-length, then all zero-reward samples tied.
**Second-pass-correct samples** (`ladder/second_pass.py`: the evidence table is walked once and at least 4 rows are walked again) that finished and are scorer-correct ARE accepted. Justification: (i) the E0 GO gate counts exactly finished-and-scorer-ok, so the reward equals the quantity we are judged on; (ii) the in-group bonus already ranks a shorter sibling above a re-walking one, so redundancy is still penalised without discarding verified successes (255 of 720 L1 samples and 97 of 992 L3-full samples are second-pass-correct); (iii) the S1 SFT filter had to exclude them because an SFT target must be the single best trace, whereas GRPO compares siblings; (iv) zeroing them would push down correct finished traces. Cost of this choice: if second-pass-correct were rejected the dataset would be 235 groups; numbers for that rule are in the dataset report.

## 3. FULL (multi-turn): dropped, and why
Halo offline GRPO takes `prompt` + `completions` that are rendered as `prompt` then `prompt+completion` with a prefix invariant; advantages are per completion and the loss runs over **every token after the prompt**. There is no role masking in the offline collator. For a FULL target the 4 trajectories share only turn 0; from turn 1 the histories diverge (different tool results), so later turns are singleton groups with advantage 0 (nothing to learn) or, if a whole trajectory is packed as one multi-message completion, the loss would also train on the **tool-result (user-role) tokens the policy never generated**, and the 2,048-token completion cap (the cap of E0) would cut the trajectory. The only valid option would be turn-0-only credit, whose reward (trajectory success) is a weak signal for the first move. FULL also has only 23 non-degenerate groups (mostly wrong finished trajectories, not truncations) and E0 does not measure it. Decision: drop FULL; E2 (FULL task) is not approved anyway.

## 4. Config (`configs/grpo-pivot-mini-lora.yaml`; our own, with a builds_on credit)
Halo 1.3.0 `scripts/training/grpo/offline.py` (OfflineGRPOTrainer; Mini has no rollout engine, so offline is the available mode). LoRA r16 / alpha 32 / dropout 0, `lora_target_modules` identical to the SFT config (asserted equal in the tests). `loss_type dapo`, `advantage_method quantile_norm`, `policy_gradient_formulation prob_weighted`, `kl_beta 0` (kl_beta>0 with PEFT runs a second adapter-disabled forward every step, ~2x cost; the `min_log_prob -3.0` floor on negative-advantage tokens, the small LoRA and the 50-step run bound drift), `drop_degenerate_groups true`, `use_chunked_grpo_logprobs true`. `max_prompt_length 2048` (>= 2,048 as asked; longest prompt 1,800), `max_completion_length 2048` (= E0 cap). Batch 1 x accumulation 8 = 8 rows per optimizer step (bsz 1 avoids padding on Mini's relative-position/conv path), gradient checkpointing (reentrant, as the Mini 1-GPU recipe), lr 1e-4 cosine with 3 warm-up steps (LoRA RL tolerates a high LR; S2 SFT used 1e-4), `max_steps 50` = 400 rows = 32% of one epoch, seed 42, `reasoning_effort_field reasoning_effort` (every row renders effort 0.1 as S1 sampled it), eval off, adapter saved every 10 steps and at the deadline.
builds_on credit: tolani007/halo, branch `work`, its offline GRPO Mini config (`offline-grpo-inkling2-mini-secagent-lora.yaml`, read via public GitHub only) informed which Halo knobs matter on Mini (min_log_prob clamp, chunked logprobs, per-device batch 1). No code, data or reward was copied; their reward (conciseness gated on correctness, `max_prompt_length` 1536 which would truncate our 1,784-token L3 prompts) differs. The manifest field `builds_on` in `competition/submission.yaml` is still `[]` and needs Jerry's confirmation (AGENTS.md: ask, do not guess); this plan does not edit it.

## 5. Gates (preregistered; full text in the amendment)
Health: loss finite; mean s/step <= 36; peak memory <= 120 GiB (gate yaml, H200 has ~140 GiB); >= 20 steps; trend (last-third mean loss < first-third mean loss, OR positive-minus-negative logprob gap larger in the last third). The in-run gate checks finiteness/time/memory after 3 steps and aborts (rc 2, `modal app stop`) on failure; the trend is judged post hoc. E0 GO: adapter finished >= 16/30 AND success >= 8/30 AND >= same-run base success.

## 6. Preflights ($0 local + $0.0019 Modal CPU)
| check | result |
|---|---|
| Real Halo offline-GRPO trainer, 2 steps, tiny Inkling2Loop with the real Mini vocab/tokenizer/chat template, OUR dataset rows and config, real HealthGate + recorder callbacks, PEFT adapter saved and reloaded (CPU, `grpo/run_tiny_offline_grpo.py`; Halo's `offline.py` main minus its GPU-only model load, which maps to an accelerator) | PASS: rc 0, 2 logged steps, `drop_degenerate_groups: kept 4/4`, tokenized columns `prompt_input_ids, completion_input_ids, group_id, group_size, advantage`, prompt 339 tokens, completion 2,048 tokens, adapter checkpoint-2 saved and reloaded |
| Same, 3 steps, gate must PASS | PASS: `health_gate PASS n_steps=3` |
| Same, injected failing gate must abort | PASS: rc 2, `health_gate FAIL`, no adapter |
| Stage body twin (`pivot_stage_grpo.stage_twin`): missing data, wrong sha, wrong row count, healthy run, unhealthy run (peak 130 GiB), gate abort rc 2, crash | PASS 7/7 |
| Unit tests `grpo/test_grpo_prep.py` (reward, dataset invariants, config invariants, health verdict) | 5 passed |
| Launcher tests `modal/test_launcher.sh` incl. new grpo/e0g cases (guards, cap arithmetic, deadline table = literals) | all ok, TABLE_MATCH True |
| Modal CPU preflight `grpo` on the exact image/volume/spec (hopper-1.3.0, `halo-runs`, retries 0, startup 600; cpu 2, 8 GB, 420 s): imports (halo, offline trainer, peft 0.22, trl 1.14.2, transformers 5.24.1), 9 mounted paths, dataset sha and 311 rows, Mini weights cached on the volume, import closure, stage twin, real tiny trainer at 256 tokens | PASS (`preflight_grpo.log`) |
| Modal CPU preflight `e0g` (eval image): args, closure, stage twin, real scorer, effort render 0.1, e0g twin (ckpt plumbing, empty-checkpoint error path) | PASS (`preflight_e0g.log`) |
| Memory gate for H200 | gate yaml `max_peak_mem_gib: 120`; S2 peaked at 84 GiB on 8 x 8,192-token packed rows; rows here are <= 4,100 tokens with checkpointing and chunked logprobs, so the expected peak is below that (not measurable on CPU) |
Not testable on CPU, so it is the first-contact risk of the GPU run: the real 52.8 GB Mini load and kernels, true step time, true peak memory.

## 7. Price (rate $0.001414/s, +100 s overhead per launch; S2 actuals: 42 steps, train_runtime 1,032 s = 24.6 s/it at 84 GiB, $1.595 for the whole function; E0 actuals: load ~46 s, adapter chunk 497.7 s, total 544 s, $0.7756)
| | expected | worst case (timeout + 100 s) |
|---|---|---|
| grpo | startup+load+tokenisation ~170 s + 50 steps x ~11 s (8-14 s) + save ~20 s = ~740 s -> ~$1.2 | (1040+100) x 0.001414 = **$1.6120** |
| e0g | load ~46 s + adapter pass ~500 s + base pass ~500 s = ~1,050 s -> ~$1.63 | (1200+100) x 0.001414 = **$1.8382** |
| CPU preflights | $0.0019 (actual) | reserved $0.03 |
| total | ~$2.9 | $3.4502 + $0.03 = **$3.4802 <= $3.50** |
Step-time estimate: an optimizer step here is 8 rows x ~2,790 tokens (mean prompt 951 + mean completion 1,837) = 22.3k tokens versus 8 x 8,192 = 65.5k packed tokens at 24.6 s in S2, so ~8-9 s scaled, ~11 s allowing for unpacked bsz-1 overheads; the parent's ~34 s/step figure would still pass the 36 s gate and give ~20 steps in the window (the minimum). With group size 4 the dataset has 1,244 rows; the run uses 400.
Timeout reasoning (LESSON from the effort probe): E0 timeout was sized for completion first. Both passes need ~1,050 s; 1,200 s covers them with 12% margin; then the cap check: 1,612 + 1,838 = 3,450 <= 3,500, so it fits and no step cut is needed. The E0 timeout is never shrunk to fit; if it had not fit, GRPO steps would have been reduced. Margin is thin ($0.05): any further added cost (a retry, a re-preflight at scale) does not fit, which is why the standing rule allows one retry only for a crash before training and why a failed gate stops everything.

## 8. Risks
1. First GPU contact: the GRPO path has never run on real Mini (the rival's config exists but is not evidence). A crash before the first step uses the one retry (about $0.15-0.3 of the margin; the cap check still holds only if the crash is early).
2. Effect size: 50 steps x 8 rows is small; E0 may show no change (GO needs finished 11/30 -> >= 16/30). This is an honest negative if so.
3. kl_beta 0 + lr 1e-4: drift is bounded only by the clamp and the short run; the health gate catches non-finite loss, not a quiet regression of correctness. E0 reports correct-when-finished.
4. Reward design: counting second-pass-correct as accepted could leave some redundancy; length bonus is rank-only; all-zero groups (the majority of the pool) carry no signal and were dropped, so the data is a biased 33% slice.
5. Training rows are base-Mini samples (on-policy at step 0 only; offline thereafter), so later steps are off-policy with no importance correction (prob_weighted formulation).
6. Budget margin is $0.05; Modal billing can differ from the rate x seconds estimate (S0 showed ~90 s of unbilled-looking tail, covered by the 100 s overhead).
7. Single greedy pass of 30 items: finished 16/30 vs 11/30 is within noise at n=30 (Wilson intervals are reported); GO is a screen, not a result.

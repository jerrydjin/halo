# Efficiency shot from ckpt-50 ("as accurate and shorter" on L3@2048): NEGATIVE RESULT. Both trained checkpoints collapsed. The submission stays ckpt-50.

Written 2026-12-09 23:50 UTC (= Europe/London). Everything below was measured on 2026-12-09 on HF Jobs (h200); this write-up and the token check ran on the box at $0.
Sources: round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md, round2/hf_jobs/eff/STATE.md and eff_state.json, round2/hf_jobs/eff/token_check/TOKEN_CHECK_OUTPUT.txt.

## 1. What was preregistered (before any job)
`Goal`: one training shot from ckpt-50 that keeps L3@2048 accuracy and uses at least 15% fewer tokens.
- Prereg commit 47cc1f06 (pushed before any GPU job). Amendment A1 (fde80687): pool erratum, rendering inside the train job, smoke pass rules. Amendment A2 (cfe1955f, before the train job): the yield rule gave S = 265 steps instead of 280.
- Recipe: A2 pipeline with a new reward r = c x (1 - 0.5 L/4096) for correct finished rollouts (c = correct, L = tokens); rollouts not finished by EOS within 4,096 tokens are masked. lr 5e-5 cosine, warmup 3, LoRA r16/a32, dapo, quantile_norm advantage, prob_weighted, kl_beta 0, min_log_prob -3, gradient_accumulation 32 (A2: 8), 265 steps, saves every 40.
- Data: 14,400 fresh seeds (342000-357007), 4 samples each from merged ckpt-50 (vLLM, T 1.0, effort 0.1, 4,096 max tokens). Groups kept: all mixed groups plus all-correct groups up to 2x the mixed count (2,812 mixed + 5,668 all-correct = 8,480 rows).
- Win rule (never reached): 300 fresh confirm seeds 420000-420299, paired Newcombe one-sided 95% lower bound > -2.0 pp AND mean tokens at least 15% lower. Guards: CWF >= 0.5 x ckpt-50, success >= 20% of n, empty <= 10%, median finished length >= 300. Any trip: STOP, no confirm, no rescue spend (Jerry's rule).
- Seeds: dev60 (20000-20059), confirm (420000-420299), the training pool and the four chunks overlap each other in 0 seeds; confirm has 0 hits against all earlier repo seed blocks (round2/hf_jobs/eff/out/eff_confirm_seed_check.json). dev60 is "already seen" by design (guards and pick only).

## 2. What ran
| step | job | result | cost (balance delta) |
|---|---|---|---|
| smoke sample (24 seeds) | 6b198861521aa6716e0494eb | 96 requests, 0 errors | $0.42 |
| smoke train | 6b198c1d27757469b97018ef | crashed before step 1: ModuleNotFoundError sft_health_gate (path shim missing). Fixed in 44a53218 | $0.17 |
| smoke train (the one infra retry) | 6b198cf227757469b97019e0 | 2+2 steps, resume OK, healthy | $0.42 |
| smoke eval (dev20) | 6b198e27521aa6716e049b23 | smoke ckpt-4 vs ckpt-50: success 7 vs 6, CWF 0.636 vs 0.667, all guards pass | $1.67 |
| sample c0..c3 (3,600 seeds each) | 6b1992de521aa6716e04a0b0, 6b1992e027757469b97020a6, 6b1992e3521aa6716e04a0bf, 6b1992e627757469b97020ae | 57,600 rollouts, 0 errors, 11.2% masked | $36.83 |
| train (265 steps) | 6b19aec7521aa6716e04cdc9 | completed, rc 0 | $14.75 |
| dev pick (60 seeds, 3 arms, one load) | 6b19d8da27757469b970b440 | both trained checkpoints COLLAPSED | $4.17 |
Total spend $58.42 of the $110 cap (balance $156.67 -> $98.25; floor $46.67 never close). Confirm ($13.1 planned) and evidence ($16.5 planned) were not run. Nothing ran on Modal.

## 3. Training health (it passed the preregistered gate, and that gate was too weak)
- Prereg gate (80 s/step, 120 GiB): TRAINED_HEALTHY. Mean 39.04 s/step, peak 65.91 GiB, all 265 steps finite, loss 0.0377 (first third) -> 0.0062 (last third), grad_norm mean 0.064 (min 0.010, max 0.81), lr 0 -> 5e-5 at step 4 then cosine (checkpoint trainer_state).
- The stock Halo verdict says TRAINED_UNHEALTHY only because of its A2-sized gate "s/step 39.04 > 36.0" (8 groups/step); not a failure.
- Offline GRPO logs no reward or length of the policy, so the gate could not see the collapse. What it did log: mean token log-prob of the training completions (both positive- and negative-advantage ones). It fell hard:

| steps | positive logp | negative logp |
|---|---|---|
| 1-5 | -0.52 | -0.48 |
| 21-25 | -0.58 | -0.55 |
| 36-40 | -0.83 | -0.78 |
| 51-55 | -1.28 | -1.20 |
| 61-65 | -2.46 | -2.26 |
| 71-75 | -4.33 | -2.94 |
| 96-100 | -3.30 | -2.76 |
| 241-265 | -2.81 | -2.59 |
For comparison the A2 run (40 steps, 8 groups/step, mixed groups only) stayed at -0.55 to -0.67 throughout (round2/pivot/forced_stop_train/out/grpo_a2/grpo_metrics.json). So the policy stopped assigning probability to its own ckpt-50 samples from about step 25-40 on. The health check had no absolute log-prob guard; its "logp_gap_up" trend (gap -0.309 -> -0.214) passed. Checkpoints 40, 80, 120, 200 and 240 were saved but never evaluated.

## 4. Dev pick (dev60 = L3-full 20000-20059, one HF+PEFT load, 2,048 tokens, effort 0.1, T 1.0)
| arm | success | finished | CWF | median finished len | truncated at 2048 | mean tokens |
|---|---|---|---|---|---|---|
| ckpt-50 (reference) | 23/60 | 34 | 0.677 | 1197 | 26 | 1610.6 |
| checkpoint-160 | 0/60 | 1 | 0.0 | 558 | 59 | 2023.2 |
| checkpoint-265 (final) | 0/60 | 0 | n/a | n/a | 60 | 2048.0 |
Guards: c160 fails cwf and success_floor (needs >= 12/60); c265 fails cwf, success_floor and median_finished_len. dev_pick: stop = true, pick = null. Per the prereg: STOP, no confirm, no evidence add-on, no rescue spend. The shot made output LONGER, the opposite of the goal.

## 5. Sample of the degenerate output (checkpoint-265, first dev item; prompt and ids omitted, two excerpts, the start and a slice of the tail of a 5,100-character completion; elided parts marked with ...)
Start: "We need answer based on only Evidence: causal neurons.Evidence: y output1 only causal components. L.2 zero on firing.  not all inputs. only zero and  drops, components likely causal likely f? Not only function but zero drops ..."
Tail slice: "... all?,4(5OR),??7: all maybe?5 =...8 OR1; = OR not NOT/,-6 and all f and: zero f1; 2 only not6 and only65 ? only if "( no maybe4 and zero,1; no maybe OR all  ( a?7(f ( no maybe.\n.OR:?2 ..."
It never closes the thinking block or emits an answer, so it hits the 2,048 cap. ckpt-50 on the same item ends with "<|end_message|><|message_model|><|content_text|>CLAIM ... <|end_message|><|content_model_end_sampling|>". Adapter weights are not corrupt: 0 NaN tensors, relative change from ckpt-50 0.115 (c160) and 0.116 (c265), max abs weight 0.026.

## 6. The end-of-message token question (answered at $0, CPU)
Question: do the training targets end with the model's real end-of-turn/EOS, and does the Halo wrapper add or strip it? ANSWER: yes, every target ends with it, the wrapper does neither, and this is NOT the cause.
- Tokenizer (round2/pivot/tok): eos_token = <|content_model_end_sampling|> id 200006; <|end_message|> id 200010; pad = <|endoftext|> id 199999 (pad != eos, so the loss mask cannot drop the EOS label). The judged path's finished ckpt-50 outputs end with the ids [... 200010, 200006].
- Sampler (vLLM stops on 200006 and does not return it): 5,353 of 5,353 finished EFF rollouts checked (c0, first 6,001) end with id 200010 and 0 contain 200006; A2's sampler: 4,280 of 4,280 end with 200010, 0 contain 200006. So the stored raw text has no EOS in either run.
- The stock chat template adds it at render time. Rendering the raw assistant message with the tokenizer's chat template reproduces the stored rendered completion exactly and ends "...<|end_message|><|content_model_end_sampling|>", ids [..., 21, 200010, 200006].
- Training targets, token level (tokenizer on the rendered train data, no truncation applied): EFF 30,962 of 30,962 completions end with 200006 (0 elsewhere inside a body; 0 longer than 4,096; 5 exactly 4,096); A2: 394 of 394 end with 200006. 30,932 of 30,962 rendered completions equal the sampled text + EOS exactly; the other 30 differ only by trailing whitespace stripped at the end of the reasoning text.
- The wrapper (round2/pivot/forced_stop_train/fs_common.py no_eos_close_completions, installed by fs_offline_grpo.py) replaces Halo's _close_completions. Halo's stock version appends eos 200006 only when a completion LACKS a terminator (halo/data/pipeline/prompt_completion.py:48-59, lacks_terminator in turn_markers.py:166). Since every row already ends in 200006, the stock version would have appended nothing: the two behave identically here, and neither strips anything. It only truncates at 4,096 (no row was longer).
- A2 (which also used the wrapper and also the sampled-then-rendered path) therefore trained on identical target structure and passed (a2_s40 25/60 vs ckpt-50 23/60). Note: ckpt-50 was NOT produced by A2; it is the earlier offline-GRPO checkpoint-50 (the champion). A2 started from it.
- Truncated-rollout masking and EOS: the mask rule is "finish_reason != stop", i.e. exactly "did not emit EOS within 4,096 tokens". So every kept rollout has an EOS (re-added by the template) and every rollout without one is dropped. No training target is a cut-off one, hence nothing ever penalises rambling past the cap: survivors only. That is a design property (see hypotheses), not an EOS bug.
Script outputs: round2/hf_jobs/eff/token_check/TOKEN_CHECK_OUTPUT.txt (scripts alongside).

## 7. Hypotheses (UNTESTED; ranked by how well the evidence fits)
1. All-correct groups drive the drift. 5,668 of 8,480 rows (66.8%) came from groups where every rollout was correct, so the only signal was the length ordering, and quantile_norm turns any ordering into full-size advantages (the 0.5 coefficient only fixes the order). A2 dropped all-right groups entirely (build_a2_groups.py, "if cat != usable: continue") and stayed healthy. Negative-advantage long-but-correct completions get pushed down token by token (floor -3), which fits the logp collapse and the babble.
2. Too many updates / too much data without refresh. Offline, no KL, no on-policy refresh: 265 updates at lr 5e-5 versus A2's 40. Logp drift starts around step 25-40.
3. Survivor-only data: truncated rollouts are masked, so there is no negative example for failing to stop.
4. NOT supported: a missing or stripped end-of-message token (section 6).
Not tested: checkpoints 40/80/120 (saved in the private bucket), a smaller step count, an all-correct-groups ablation.

## 8. Decision
The submission stays ckpt-50 (competition/submission.yaml unchanged). No public fork change, no HF publish, outputs only in the private bucket (jerrydjin/halo-tl20-eval, out/eff/). Remaining stages (confirm, evidence add-on) not run. A short retry is costed in round2/hf_jobs/eff/RETRY_PLAN.md (nothing launched; needs Jerry's approval).

## 9. Short retry (prereg amendment B, round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md): NEGATIVE on efficiency. No collapse, but no token reduction either. The submission stays ckpt-50.
Run 2026-12-10 00:47-01:35 UK on HF Jobs (approved by Jerry via Andrej 00:46 UK, together with the evidence add-on). Recipe: A2 (mixed groups only, 8 per step, lr 5e-5 cosine warmup 3), 480 groups, 60 steps, binned length reward r = c (1 - 0.1 min(floor(L/512), 8) / 8), in-run log-prob guard (rolling 5 steps, floor -0.8), pre-filter (last 5 steps, floor -1.0).
- Train 6b19f6ae27757469b970f865: all 60 steps, 10.6 s/step, per-step token log-prob about -0.5 to -0.7, guard never hit. The job status ERROR is only exit code 5 of the health heuristic ("no loss-down and no logp-gap-up trend"), not a crash. Pre-filter window means: c20 -0.564, c40 -0.553, c60 -0.587, all pass.
- Dev eval 6b19fa1127757469b971028f: 30 fresh seeds 430000-430029, one load, arms ckpt-50, c20, c40, c60, early stop (never triggered).

| arm | success | finished | CWF | mean tokens | paired success diff vs ckpt-50 (95% CI) |
|---|---|---|---|---|---|
| ckpt-50 | 11/30 | 18 | 0.611 | 1,543.7 | |
| c20 | 10/30 | 13 | 0.769 | 1,692.1 | -3.3 pp [-19.8, +13.4] |
| c40 | 14/30 | 18 | 0.778 | 1,595.1 | +10.0 pp [-8.8, +27.7] |
| c60 | 11/30 | 15 | 0.733 | 1,759.1 | 0.0 pp [-17.7, +17.7] |

- No collapse guard tripped for any checkpoint: the mixed-only, 8-per-step, binned-reward recipe trained without the collapse of the shot.
- But every candidate used MORE mean tokens than ckpt-50: c40 +3.3%, c20 +9.6%, c60 +14.0%. The dev pick is c40 only because it is the shortest of the passing candidates; it is not shorter than ckpt-50.
- Accuracy differences are within noise at n = 30. No 300-seed confirm was run (not covered by the approval, and there is no efficiency gain to confirm).
- Reading: removing all-correct groups and cutting the update count avoided the collapse, but the mild binned length penalty did not shorten outputs. Why is not established.

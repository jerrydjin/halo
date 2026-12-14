# Offline GRPO then E0 for Inkling-2-Mini: results

UK times are GMT (UTC+0). Run 2026-12-06 00:10–00:37 GMT. Base model thinkingmachines/Inkling-2-Mini rev fcd43a42, Halo base_commit 12fac07e, branch `submission-skeleton`, local only (no push).
Approval: Jerry's card "Yes, offline GRPO then E0, cap $3.50". Prereg: `PIVOT_PREREG_AMENDMENT_GRPO_20261205T235700Z.md`, committed as `97443e82` **before** the GPU launch. Plan: `GRPO_PLAN.md` (`b9df7c01`), also before launch.
Nothing else was launched: no E1/E2, no retry, no push, no Baseten, no WC credits.

**Verdict against the prereg: NO-GO.** Health passed (50 steps, 9.6 s/step, peak 60.15 GiB, loss finite and falling). E0: adapter finished **15/30** (need ≥16), success **10/30** (need ≥8 and ≥ same-run base 8/30). Finished was one short of the screen. Combined Modal spend **$2.129337** of the **$3.50** cap.

## 1. Dataset, reward, config (frozen before launch)

311 non-degenerate groups from the S1 pool (train seeds only, ≥300000; zero overlap with E0 20000–20029, HELDOUT 20000–20099, FROZEN 7700–7735, and ladder/interp eval prompts). L3 207 (full 91, mid 55, mini 61) + L1 104; L2 and FULL dropped (FULL: trajectories share only turn 0, later turns are singleton groups or would train on tool-result tokens; see GRPO_PLAN.md §3). 1,244 rows. Dataset sha256 `161305c08fec7fdedef945b8325e22ef525259da325294afd9e56625d6935e8a`, checked in-container.

Reward (frozen): accepted = finished by EOS within 2,048 tokens AND non-empty answer AND frozen ladder scorer ok (the E0 success predicate). `r = 0` if not accepted (including truncated); `r = 1 + 0.10·b` if accepted, b = in-group min-max over accepted lengths (shortest 1, longest 0; 0.5 if a single accepted or a tie). Example group lengths 900, 1,500, 2,048 (truncated), 1,200 (wrong) → rewards **[1.10, 1.00, 0, 0]** → `quantile_norm` advantages **[+1.150, +0.319, −0.674, −0.674]**. Second-pass-correct finished samples are accepted (length bonus still prefers a shorter sibling); justification in the amendment and GRPO_PLAN.md §2.

Config: Halo 1.3.0 `scripts/training/grpo/offline.py`, LoRA r16/α32 on the same attention `.linear` targets as SFT, `loss_type dapo`, `advantage_method quantile_norm`, `kl_beta 0`, `min_log_prob -3.0`, `drop_degenerate_groups`, chunked logprobs, `max_prompt_length` 2048, `max_completion_length` 2048, bsz 1 × accum 8, lr 1e-4 cosine, warmup 3, **max_steps 50**, seed 42, effort field `minimal` (=0.1). builds_on credit (plan only, manifest unchanged): tolani007/halo branch `work`, public read of its Mini offline-GRPO knobs; no code copied.

## 2. Preflights (before GPU)

Local CPU: 2-step real Halo OfflineGRPOTrainer on a tiny Inkling2Loop with the Mini tokenizer/chat template, our rows and config, adapter saved and reloaded; 3-step health-gate PASS; injected failing gate aborts rc 2; stage-body twin 7/7; `test_grpo_prep.py` 5 passed; launcher tests including new `grpo`/`e0g` guards and cap arithmetic, TABLE_MATCH. Modal CPU (exact image `hopper-1.3.0`, volume `halo-runs`, same KW, no GPU): `grpo` preflight PASS (dataset sha and 311 rows, import closure, stage twin, tiny trainer 1 step / 256 tokens, 36.1 s) as `ap-TXtD1j8k27rBjHt9QCnNjt`; `e0g` preflight PASS (args, scorer, effort 0.1 render, e0g twin) as `ap-3n0oXf2IgESLxesQ4smRTG`. Logs in `grpo/preflight/`.

## 3. Training (H200, `ap-SxnXAV5D34gaskEeFlxUGR`)

Launched 00:10:50 GMT, stopped 00:21 GMT. `verdict: TRAINED_HEALTHY`, rc 0, adapter `/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50`. 311/311 groups kept by `drop_degenerate_groups`. `train_runtime` 514.5 s, `train_loss` 0.06653, 743,160 unmasked completion tokens, epoch 0.3215, wall since launch 613.2 s. No deadline stop.

| window | mean loss | mean +logps | mean −logps | +/− gap | mean s/step |
|---|---|---|---|---|---|
| steps 1–10 | 0.1611 | −0.2209 | −0.2262 | +0.0071 | 12.19 (step 1 was 35.58) |
| steps 11–20 | 0.0244 | −0.2395 | −0.2377 | −0.0018 | 9.50 |
| steps 21–30 | −0.0243 | −0.2468 | −0.2115 | −0.0353 | 9.41 |
| steps 31–40 | 0.0633 | −0.2434 | −0.2496 | +0.0058 | 9.76 |
| steps 41–50 | 0.1082 | −0.2560 | −0.2529 | −0.0043 | 9.74 |

Loss is noisy (an advantage-weighted objective) but the prereg trend holds: first-third mean **0.10826** → last-third mean **0.06374** (down). The last decade rose again (0.108) and is not a clean monotone drop. The positive-minus-negative token-logprob gap did **not** widen (first-third +0.00422, last-third +0.00383); both sides drifted only slightly more negative together, and five steps had no positive-advantage rows at all. So the health "reward trend" is carried by loss-down, not by the logp gap moving apart.

**Health (prereg) — PASS.** Loss finite on all 50 logged steps; mean s/step (first excluded) **9.6** ≤ 36 (min 8.72, max is the first step 35.58, still under 36); peak allocated memory **60.15 GiB** ≤ 120; 50 ≥ 20 steps; trend ok (loss down). The in-run gate already printed `health_gate PASS` after step 3 (`s_per_step=9.79 peak_mem_gib=60.15`). Cosine LR ran as configured (1e-4 after warmup 3; the live `[grpo]` lines rounded small values to 0.0).

## 4. E0 (`e0g`, `ap-IegVHVNT1SSY6R7lfk3UeQ`)

Launched 00:22:43 GMT only after `TRAINED_HEALTHY` and the `GRPO_HEALTH_PASS` marker; stopped 00:37 GMT. Same 30 L3-full items (seeds 20000–20029), greedy, effort 0.1, 2,048 new tokens, E0 harness, adapter (checkpoint-50) first then base in one load. Load 46.8 s, adapter pass 437.4 s (15 finished in-chunk), base pass 413.4 s (11 finished), total since launch **899.8 s**. Timeout was 1,200 s, sized for completion first (LESSON): **no time-cuts** — every unfinished sample hit the 2,048-token cap (adapter 15, base 19).

| arm | finished | Wilson 95% | success (finished ∧ scorer-ok) | Wilson 95% | correct-when-finished | Wilson 95% | median finished len | p90 finished len |
|---|---|---|---|---|---|---|---|---|
| **GRPO adapter** | **15/30 (50.0%)** | **[0.332, 0.668]** | **10/30 (33.3%)** | **[0.192, 0.512]** | **10/15 (66.7%)** | **[0.417, 0.848]** | **980** | **1357** |
| same-run base | 11/30 (36.7%) | [0.219, 0.545] | 8/30 (26.7%) | [0.142, 0.444] | 8/11 (72.7%) | [0.434, 0.903] | 1565 | 2029 |
| earlier E0 base (S2 rerun) | 11/30 | — | 8/30 | — | — | — | 1565 | — |

Paired finish: both 9, adapter-only 6, base-only 2, neither 13 (finish gain +13.3 pp; Newcombe 95% [−11.2, +35.8] pp, includes 0). Paired success: both 5, adapter-only 5, base-only 3, neither 17 (success gain +6.7 pp). Finished adapter traces are clearly shorter (median 980 vs 1,565; p90 1,357 vs 2,029), which is the direction the length bonus trains. Correct-when-finished is slightly worse on the adapter (10/15 vs 8/11). The same-run base **matches the earlier greedy E0 base exactly** (11/30 finished, 8/30 success, median 1,565). Per-item scores: `grpo/e0g/E0G_SCORED.json`.

**E0 GO (prereg) — NO-GO.** Need adapter finished ≥16/30 **and** success ≥8/30 **and** success ≥ same-run base. Got 15, 10, and 10≥8. The finished screen misses by one item. n=30 intervals are wide; this is a screen, not a powered comparison.

## 5. Spend (Modal billing, not an estimate)

`modal billing report --for today -r h --show-resources --json`, fetched 00:40 GMT. The leela-clean-rerun apps on the same account are not ours and are excluded. Raw items in `grpo/e0g/SPEND.json`.

| app | role | H200 | CPU | memory | egress | total |
|---|---|---|---|---|---|---|
| ap-TXtD1j8k27rBjHt9QCnNjt | GRPO CPU preflight | — | 0.000770 | 0.000521 | — | **$0.001291** |
| ap-3n0oXf2IgESLxesQ4smRTG | E0 CPU preflight | — | 0.000408 | 0.000170 | — | **$0.000578** |
| ap-SxnXAV5D34gaskEeFlxUGR | GRPO H200 | 0.856472 | 0.008281 | 0.003481 | — | **$0.868234** |
| ap-IegVHVNT1SSY6R7lfk3UeQ | E0 H200 | 1.243747 | 0.012164 | 0.003324 | 0.000000 | **$1.259235** |
| **combined** | | | | | | **$2.129337** |

Cap $3.50; under by $1.370663. Expected in the plan was ~$2.9 (GRPO ~$1.2, E0 ~$1.63); both GPU jobs finished inside their timeouts (GRPO 613 s of 1,040, E0 900 s of 1,200), so actuals came in below the expected and well below the worst-case $3.4802.

## 6. Commits (local only, no push)

| hash | what |
|---|---|
| `97443e82` | prep: dataset, reward, config, gates, Modal stages, launcher guards, prereg amendment (before any launch) |
| `b9df7c01` | `GRPO_PLAN.md` and CPU preflight logs (before launch) |
| this report's commit | training metrics, E0 records/scores, spend, `GRPO_E0_REPORT.md` |

Artifacts: `grpo/run/{result,grpo_metrics,grpo_stdout,modal_grpo.log}`, `grpo/e0g/{result,records,E0G_SCORED,SPEND,modal_e0g.log,modal_billing_today.json}`, adapter on the `halo-runs` volume at `checkpoints/interp-pivot-grpo-lora/checkpoint-50`.

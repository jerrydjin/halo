# ckpt-50 writeup facts

Numbers only. Each figure’s source file and commit are in `FACTS.json`. Times in the sources are GMT/UTC; the user zone is Europe/London (UTC+0 on 2026-12-06). This is an alternative candidate to the round-1 lock (`c064aa9ce5ccb911ace95c5b6c60ce6a0a4fb513`). `competition/LOCK.md` is unchanged.

## builds_on

tolani007/halo branch `work` (https://github.com/tolani007/halo/tree/work): public read of Mini offline-GRPO knobs (offline GRPO, LoRA r16/α32). No code was copied. Source: `round2/pivot/GRPO_E0_REPORT.md` @ `9fde8c23ddfe1fbe87a30b7a07218e8523252126`.

## n=100 screen (base vs ckpt-50)

Source: `round2/pivot/screen100/out/SCREEN100_SCORED.json` and `round2/pivot/SCREEN100_REPORT.md` @ `6238e931857e6920086209c5370b7e601d0f9d33`.

| arm | finished | Wilson 95% | success | Wilson 95% | correct-when-finished | median / p90 finished tokens |
|---|---|---|---|---|---|---|
| adapter | 46/100 | [0.366, 0.557] | 35/100 | [0.264, 0.447] | 35/46 (0.7609) [0.621, 0.861] | 1221 / 1763.5 |
| same-run base | 29/100 | [0.21, 0.385] | 24/100 | [0.167, 0.332] | 24/29 (0.8276) [0.655, 0.924] | 1564 / 1954.6 |

- Finish: +17.0 pp. McNemar exact two-sided p = 0.002316 (report rounds to 0.0023). Paired Newcombe 95% [6.84, 26.6] pp (report writes 26.60). Table: both 23, adapter-only 23, base-only 6, neither 48.
- Success: +11.0 pp. McNemar exact two-sided p = 0.043285 (report rounds to 0.0433). Paired Newcombe 95% [1.38, 20.39] pp. Unpaired Newcombe [−1.64, 23.18] includes 0. Table: both 17, adapter-only 18, base-only 7, neither 58.
- Conditions: L3-full, 2048 new tokens, effort 0.1, T=1.0, 1 sample/seed/arm, frozen scorer, no stop_frac, seeds 400000–400099. 0 time-cuts. Spend $3.942478 of $5.08 (provisional).

Reproduced CPU-side, byte-for-byte, by `python3 competition/ckpt50/reproduce_screen.py`.

## E0 n=30 (greedy, same adapter)

Source: `round2/pivot/grpo/e0g/E0G_SCORED.json` and `round2/pivot/GRPO_E0_REPORT.md` @ `9fde8c23ddfe1fbe87a30b7a07218e8523252126`. Prereg: `PIVOT_PREREG_AMENDMENT_GRPO_20261205T235700Z.md` @ `97443e821036b76286849fe772d48ff9db1a0b9f`.

| arm | finished | Wilson 95% | success | Wilson 95% | median / p90 finished tokens |
|---|---|---|---|---|---|
| adapter | 15/30 | [0.332, 0.668] | 10/30 | [0.192, 0.512] | 980 / 1356.6 (report writes 1357) |
| same-run base | 11/30 | [0.219, 0.545] | 8/30 | [0.142, 0.444] | 1565 / 2029 |

- Finish +13.33 pp (McNemar p = 0.289062). Report quotes Newcombe 95% [−11.2, +35.8] pp; that is the unpaired interval (JSON: [−11.19, 35.75]). Paired Newcombe is [−4.29, 29.5]. Both include 0.
- Success +6.67 pp (McNemar p = 0.726562).
- Verdict: **NO-GO** (needed finished ≥16/30; got 15). Success 10 met the ≥8 and ≥ same-run base bars. Same-run base matches the earlier S2-rerun greedy base (11/30, 8/30, median 1565).
- Train: TRAINED_HEALTHY, 50 steps, train_loss 0.06653, train_runtime 514.5 s, peak 60.15 GiB, mean 9.6 s/step, wall 613.2 s, app `ap-SxnXAV5D34gaskEeFlxUGR`. Combined GRPO+E0 spend $2.129337 of $3.50.

## SFT negatives

- S2 first attempt: failed before any optimizer step; no adapter. `round2/pivot/S2_REPORT.md` @ `034c3671d594d3dde53c23965d368103e64165e3`.
- S2 rerun E0 (greedy, seeds 20000–20029): adapter 10/30 finished (Wilson 0.192–0.512), 6/30 success (0.095–0.373); frozen base 11/30 finished (0.219–0.545), 8/30 success (0.142–0.444). Screen failed (needed ≥16/30 finished). `round2/pivot/S2_RERUN_E0_REPORT.md` @ `c4cb5155de1883b7f5aabddaaa6ec83c7ec4327c`. Scope spend ~$2.75 of $3.64 (provisional).

## Effort negative

Base Mini only, effort 0.2, same 30 E0 items, greedy: 0/30 finished, 0/30 success (Wilson 0.000–0.114). All 30 time-cuts at 561 tokens; not a like-for-like 2048-budget test. Effort 0.1 was not run. Spend $0.31712 of $0.50. `round2/pivot/EFFORT_AND_GRPO_PRECHECK.md` @ `89850ae0097c0716b542b61e37c35a8cef3c5eda`.

## Mistral probe

Teacher `mistralai/mistral-large-4-0` (canonical `mistralai/mistral-large-4-0-20261006`). **NO-GO**. Solve 2/15 = 0.133 (Wilson 0.037–0.379). Finished 3/15. Accepted 1/15. Mini median tokens-to-answer on the 2 correct outputs: 4093 (min 2825, max 5361); gate was ≤900. 15 of 20 attempts started; cap stopped the rest. Spend $0.24737 of $0.25 (OpenRouter, not Modal). `round2/pivot/TEACHER_PROBE_REPORT.md` @ `2fe3f3df20e8a83b9ae3e98a1657a89fa5ba1568`.

## R1 lock (not this candidate’s headline)

Held-out 30-target solve: base 1/30, R1 adapter 0/30, one pass each. `competition/LOCK.md` @ `c064aa9ce5ccb911ace95c5b6c60ce6a0a4fb513`.

## Spend to date (scoped; do not add these into one total)

- `round2/pivot/SPEND_LEDGER.md` @ `033b28834a7354fb7ae96edae7a6685f9f538604`: cumulative **$7.934223** (provisional) **since 2026-12-06 13:23 UK**. Includes the n=100 screen and later forced-stop train/dev. Does **not** include GRPO+E0 $2.129337 (earlier the same day), S2 rerun ~$2.75, effort $0.31712, Mistral OpenRouter $0.24737, or earlier R1/ladder spend.
- Screen (inside that ledger): $3.942478 of $5.08.
- GRPO+E0 (not in that ledger): $2.129337 of $3.50.

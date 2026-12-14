# 100-fresh-seed paired screen: GRPO checkpoint-50 adapter vs base

UK times are GMT (UTC+0). Run 2026-12-06 13:02–13:51 GMT. Base model thinkingmachines/Inkling-2-Mini rev fcd43a42, Halo base_commit 12fac07e, branch `submission-skeleton`, local only (no push). Adapter: `/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50` from GRPO app `ap-SxnXAV5D34gaskEeFlxUGR` on volume `halo-runs`.
Approval: Jerry's card "Both: 100-task screen $5.08 + pilot $0.99". This report is **only the screen** (hard cap **$5.08**). The forced-stop pilot was another worker's (cap $0.99); its apps were not touched and are excluded from spend below.

**Result.** All 200 generations completed (100 seeds × 2 arms). No time-cuts: every unfinished sample hit the 2,048-token cap. Adapter finished **46/100**, success **35/100**; same-run base finished **29/100**, success **24/100**. Paired finish +17.0 pp (McNemar exact p = 0.0023; paired Newcombe 95% [6.84, 26.60] pp, excludes 0). Paired success +11.0 pp (McNemar exact p = 0.0433; paired Newcombe 95% [1.38, 20.39] pp, excludes 0). Combined Modal spend **$3.942478** of the **$5.08** cap.

## 1. Seeds and harness

Re-ran `round2/pivot/forced_stop/fresh_seeds.py` before any GPU work. It regenerated `forced_stop/out/fresh_screen_seeds.json` byte-identical to the committed copy (all leak asserts passed). Seeds **400000–400099** (contiguous; no seed was invalid, **no spares** 400100–400119 used). `seed_list_sha256` `ac676ead666953a15085e8413789419b1738b421cca3672175912df51c262b29`. Disjoint from all known project train/dev/eval seed sets (S1 train, GRPO dataset, SFT rows, E0 20000–20029, HELDOUT 20000–20099, FROZEN 7700–7735, ladder/interp eval prompts, and the other named pools in that file). Prompt lengths 1,780–1,800 tokens.

Same E0 harness as `GRPO_E0_REPORT.md`: L3-full, 2,048 new tokens, effort 0.1, **T = 1.0**, 1 sample per seed per arm, frozen ladder scorer, no `stop_frac`. One model load; adapter (PEFT) first then base (`disable_adapter()`) **per chunk** (interleaved), so a deadline cut would still leave a paired subset. Results written and the volume committed after every chunk. Generation seed is `100 + chunk_index`, shared by both arms of a chunk.

Chunking: `MAX_BATCH` raised to 34 under the unchanged memory rule `n·L² ≤ 140e6` (the priced plan in `FORCED_STOP_DESIGN.md` / `out/SCREEN_SIZES.json`). The greedy chunker produced **34 / 34 / 32** (design table quoted 34/33/33; same three full passes). Max `n·L²` = 108,696,096 ≤ 140e6. Prompt max_len per chunk: 1,785 / 1,788 / 1,794.

## 2. Timeout sized for completion first, then checked against the cap

LESSON (invalid effort probe): never shrink the test to fit the cap. Timeout was sized first for full 2,048-token passes on all 200 generations, then checked against $5.08.

Timing model from the other worker's design (`SCREEN_SIZES.json`, n=100, memory-rule chunks): expected 3,035 s, ×1.15 = **3,490 s** timeout, expected / cap **$4.43 / $5.08**. Launcher worst case `(3490 + 100) × 0.001414 = $5.0763`. With CPU preflight already spent $0.000844 at launch, $5.0763 + $0.000844 = $5.077144 ≤ $5.08. The as-is MAX_BATCH=30 plan (30/30/30/10) was $5.48 / $6.28 and would **not** have fit; it was not used. The timeout was not reduced.

Spend guards: (1) function timeout 3,490 s; (2) launcher watchdog `modal app stop` at spawn + 3,490 s; (3) in-container `Guard` hard-exits at deadline_end + 5 s. None of them fired; the job finished on its own at 2,799.8 s.

## 3. Preflight (before GPU)

Local: `screen_twin` (interleaved 3×2 chunks, incremental writes, T=1.0 and no `stop_frac`, missing-adapter error, deadline skips) passed; launcher tests including the new `screen` typo-guard, cap arithmetic (`5.0763 ≤ 5.08`; refused at $5.00 and with $0.01 already spent), and `TABLE_MATCH` all ok.

Modal CPU (exact image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, volume `halo-runs`, same KW0, no GPU): `SCREEN_LAUNCH_APPROVED=1 bash run_pivot.sh screen 5.08 --preflight-only`, app `ap-BSpmZk36zQMyefCczDir7T`, 13:02–13:04 GMT, ~110 s wall. PASS: deadline match, seed list 100 / first `L3-full-400000` / last `L3-full-400099` / sha ok, chunk plan 34/34/32 and `n·L²` ok, adapter checkpoint-50 loaded (r=16, α=32, 240 tensors, base Inkling-2-Mini), import closure, screen twin, stage twin, tiny real-scorer path. `cuda_available` was false (CPU). Log: `screen100/out/preflight_screen.log`.

## 4. Screen (`ap-vznc7hj7cRXPQv5IhKQraJ`)

Launched 13:04:44 GMT after the preflight marker; stopped 13:51 GMT. `done: true`, wall since launch **2,799.8 s**. Load 47.9 s. Chunks (adapter / base seconds, finished, time_cuts all 0):

| chunk | n | max_len | adapter s (fin) | base s (fin) |
|---|---|---|---|---|
| 0 | 34 | 1,785 | 472.8 (12) | 457.2 (8) |
| 1 | 34 | 1,788 | 470.4 (21) | 454.0 (12) |
| 2 | 32 | 1,794 | 450.0 (13) | 435.5 (9) |
| **total** | **100** | | **1,393.2 (46)** | **1,346.7 (29)** |

Scoring used the same frozen `score_text` + `second_pass` path as E0 (`analyze_screen.py`). The analyser was self-tested on the committed E0G records (paired finish b=2, c=6; success b=3, c=5) before being applied here. McNemar is the two-sided exact binomial (p=0.5) on discordant pairs; the paired difference CI is Newcombe (1998) method 10.

| arm | finished | Wilson 95% | success (finished ∧ scorer-ok) | Wilson 95% | correct-when-finished | Wilson 95% | median finished len | p90 finished len |
|---|---|---|---|---|---|---|---|---|
| **GRPO adapter** | **46/100 (46.0%)** | **[0.366, 0.557]** | **35/100 (35.0%)** | **[0.264, 0.447]** | **35/46 (76.1%)** | **[0.621, 0.861]** | **1221** | **1763.5** |
| same-run base | 29/100 (29.0%) | [0.210, 0.385] | 24/100 (24.0%) | [0.167, 0.332] | 24/29 (82.8%) | [0.655, 0.924] | 1564 | 1954.6 |

Paired finish: both 23, adapter-only **c = 23**, base-only **b = 6**, neither 48. Exact McNemar p = **0.002316**. Difference +17.00 pp; paired Newcombe 95% **[6.84, 26.60] pp** (excludes 0). Unpaired Newcombe [3.58, 29.59] pp.

Paired success: both 17, adapter-only **c = 18**, base-only **b = 7**, neither 58. Exact McNemar p = **0.043285**. Difference +11.00 pp; paired Newcombe 95% **[1.38, 20.39] pp** (excludes 0). Unpaired Newcombe [−1.64, 23.18] pp (includes 0 — the unpaired interval is the weaker one; the design is paired).

Finished adapter traces are shorter (median 1,221 vs 1,564; p90 1,763.5 vs 1,954.6), same direction as E0 and as the length bonus. Correct-when-finished is slightly worse on the adapter (35/46 = 76.1% vs 24/29 = 82.8%). Adapter buckets: success 35, wrong_circuit 11, truncated 53, not_reproduced 1. The `not_reproduced` row (`L3-full-400058`) is unfinished at 2,048 tokens (the scorer named that bucket rather than `truncated`); all 54 unfinished adapter samples and all 71 unfinished base samples hit the cap. Zero samples were cut short of 2,048 by the deadline.

Compared with greedy E0 on the 30 old items (seeds 20000–20029): E0 was +13.3 pp finish (15/30 vs 11/30, n=30, Newcombe included 0) and +6.7 pp success, and missed the finished GO gate by one item. This T=1.0 n=100 screen on fresh seeds is consistent in direction, and both paired intervals now exclude 0.

Raw outputs: `screen100/out/{records,result,SCREEN100_SCORED,SPEND}.json`.

## 5. Spend (Modal billing, not an estimate)

`modal billing report --for today -r h --show-resources --json`, fetched 13:55 GMT. Only the two `pivot-screen` apps below; the forced-stop pilot, leela-clean-rerun, and other workers' apps are excluded. Figures are provisional until the billing hour closes. Raw items in `screen100/out/SPEND.json`.

| app | role | H200 | CPU | memory | egress | total |
|---|---|---|---|---|---|---|
| ap-BSpmZk36zQMyefCczDir7T | screen CPU preflight | — | 0.001082 | 0.000643 | — | **$0.001725** |
| ap-vznc7hj7cRXPQv5IhKQraJ | screen H200 | 3.892734 | 0.037175 | 0.010843 | 0.000000 | **$3.940752** |
| **combined** | | | | | | **$3.942478** |

Cap $5.08; under by $1.137522. Expected was ~$4.43; actual wall 2,799.8 s of 3,490 s (chunks finished a bit faster than the 1.15× timeout model), so the bill came in below expected and well below the worst-case $5.0763.

## 6. Files (local only, no push)

Stage body `modal/pivot_stage_screen.py`, Modal entrypoint `modal/modal_pivot_screen.py`, launcher stage + typo guard `SCREEN_LAUNCH_APPROVED`, tests in `modal/test_launcher.sh`, seed list `screen100/screen_seeds.json`, analyser `screen100/analyze_screen.py`, raw outputs under `screen100/out/`.

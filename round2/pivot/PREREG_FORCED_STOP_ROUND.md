# Preregistration: forced-stop training round (variant P / combined), screened against GRPO checkpoint-50

Written Sun 6 Dec 2026 14:10 GMT (Europe/London = UTC+0), **before any GPU launch of this round and before any data from a new adapter exists**. Branch `submission-skeleton`, local + private remote only.
Track ft-inkling, base `thinkingmachines/Inkling-2-Mini` rev fcd43a42, Halo 1.3.0 base_commit 12fac07e. Anything below can only be changed by a dated amendment file committed **before** the launch it affects.

## 1. Question
Does a forced-stop-trained adapter that **continues the champion (GRPO checkpoint-50)** solve more fresh L3-full tasks than checkpoint-50 itself, **without** becoming less accurate when it does finish?
Champion evidence (`SCREEN100_REPORT.md`, seeds 400000-400099): ckpt-50 finish 46/100, success 35/100; base finish 29/100, success 24/100. Correct-when-finished (cwf = success / finish): ckpt-50 35/46 = 76.1% (Wilson 62.1-86.1%), base 24/29 = 82.8%.

## 2. Arms (all on the same items, interleaved per chunk, same harness as the 100-seed screen)
| arm | what | status |
|---|---|---|
| `ckpt50` | **champion**, `/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50` | exists, **always run** |
| `A` = P-from-ckpt50 | forced-stop rows only, continues ckpt-50 (`configs/fs-reinforce-from-grpo50.yaml`, arm `grpo50`) | **primary candidate** |
| `B` = combined-from-ckpt50 | GRPO rows + forced rows (50/50 by row count), continues ckpt-50 (`configs/fs-combined-from-grpo50.yaml`, arm `combined50`) | optional second candidate |
| `base` | Inkling-2-Mini without adapter | optional (secondary comparisons only) |
Training recipe is frozen by the committed configs (hashes in section 8): reinforce, quantile_norm, min_log_prob -3, kl_beta 0, 50 steps x 8 rows, lr 1e-4 cosine, LoRA r16/alpha32, seed 42. **No hyperparameter is tuned on seeds 400120+.** Training data = the pilot's 357 groups (cuts 1,600 + 1,800), seeds from the S1 train pool, disjoint from every screen seed (asserted by `build_groups` leak guard).

## 3. Fresh seeds and n (fixed)
* **n = 200 paired items: seeds 400120-400319**, run as **two launches of 100** (launch 1 = 400120-400219, launch 2 = 400220-400319) so each launch fits the $10/run limit; the test is run **once, on the pooled 200, after both launches finish**. No interim decision after launch 1.
* File `forced_stop_train/out/fresh_screen_seeds_400120_n200.json`, `seed_list_sha256` d0b6029656e69b8e26294f93480fa622d5fe329c5aefcb544cacd8e3351c3a8f; launch lists sha256 07ba0fbe...ada45 and af5b4c74...0290 (the first launch list is byte-identical to the earlier n=100 file).
* Leak checks (all asserted in `fresh_seeds_400120.py`, 0 collisions): integer seed not in any project seed set, pivot pool, GRPO dataset or S1 SFT rows; **no overlap with 400000-400119** (the screened 400000-400099 and the unused spares 400100-400119: integer, exact target hash, structural hash and prompt sha); exact target hash not equal to any eval / ladder / R1 / pilot / pool target; structural hash not equal to any frozen / heldout eval target or pool target; prompt sha not in the eval prompt corpus. Prompt tokens min 1,773 / median 1,786 / max 1,798.
* Spares 400320-400339 are used only if a seed is **invalid for the harness** (never because of an outcome), in order, and the report says so.
* Harness: L3-full, 2,048 new tokens, reasoning effort 0.1, T = 1.0, 1 sample per seed per arm, frozen ladder scorer (`screen100/analyze_screen.py` -> `pivot_stage_eval.score_pass`), chunks <= 34 (n*L^2 <= 140e6).

## 4. Primary gate (both must hold; evaluated for each new adapter in the screen)
1. **Success** of the new adapter beats `ckpt50` on the 200 seeds by a **paired exact McNemar test, one-sided, alpha = 0.05 / m**, m = number of new adapters screened on these seeds (m = 1: alpha 0.05; m = 2: 0.025 each). Test = P(X >= c | b + c, 0.5), c = items only the new adapter solves, b = items only ckpt-50 solves.
2. **Correct-when-finished >= 76%** for the new adapter on the pooled 200 (success / finish, **point estimate**; integer rule success >= ceil(0.76 x finished)). Wilson 95% interval is printed, not gating.
Scorer: `forced_stop_train/screen_gate.py` (cwf is a tracked per-arm metric next to finish and success, and the gate verdict; self-test re-scores the finished screen: 46/35 vs 29/24, p 0.0023 / 0.0433, cwf 35/46). The screen runner itself (`modal/`, another worker's file) is untouched; its raw `records.json` is scored by `screen_gate.py`.
**Both-gates-pass = the adapter is a submission candidate. Either failing = it is not**, whatever the secondary results say.

## 5. Secondary (reported, never gating)
finish new vs ckpt-50 (one-sided exact + paired Newcombe 95% CI); success and finish of ckpt-50 and of every new adapter vs `base` (only if a base arm is run on the same seeds); cwf of every arm incl. ckpt-50 on these seeds; mean / median tokens; truncated-at-cap counts; paired Newcombe CI for the success difference.

## 6. Power (exact, `prereg_power.py`, `out/PREREG_POWER.json`)
Model: ckpt-50 success p0 = 0.35; new = p0 + delta; phi = correlation of the paired outcomes (0.42 observed ckpt-50 vs base; a continuation of ckpt-50 should be at least as correlated, so 0.30 is pessimistic and 0.55 plausible). One-sided exact McNemar alpha 0.05. Type-I error is 0.033-0.040 (exact test is conservative).
| true gain in success | n=100, phi .30 / .55 | **n=200 (registered), phi .30 / .42 / .55** | n=300, phi .42 |
|---|---|---|---|
| +5 pp | 0.18 / 0.22 | **0.30 / 0.34 / 0.40** | 0.46 |
| +8 pp | 0.34 / 0.45 | **0.58 / 0.65 / 0.75** | 0.81 |
| +10 pp | 0.47 / 0.63 | **0.75 / 0.82 / 0.90** | 0.94 |
| +15 pp | 0.78 / 0.93 | **0.97 / 0.99 / 1.00** | 1.00 |
At m = 2 (alpha 0.025 each, phi .55, n=200): +5 pp 0.28, +10 pp 0.83, +15 pp 0.995.
Honest reading: n=200 cannot reliably detect < +8 pp; a real +5 pp is more likely missed than found. n=100 (single $4.56 launch) would have only 0.47-0.63 power at +10 pp, which is why n=200 was registered.
**cwf gate:** P(point estimate >= 0.76) is 0.55 when the true cwf is 0.76 (finished ~100 of 200), 0.87 at 0.80, 0.99 at 0.85, 0.11 at 0.70. The threshold equals ckpt-50's own observed level (76.1%), so it is a **no-regression check with real noise**: a new adapter with exactly ckpt-50's true accuracy passes it only about half the time. Joint power (approx., independent product) at n=200, phi .55: +10 pp and true cwf 0.80 -> 0.78; +10 pp and cwf 0.85 -> 0.90; +10 pp and cwf 0.76 -> 0.50; +5 pp and cwf 0.80 -> 0.35.

## 7. Discipline
* One analysis, after both launches complete, on all 200 items. If a launch fails, the items completed are analysed and the deviation is declared; no seed is dropped or added because of outcomes.
* These 200 seeds are consumed by the first adapter(s) screened on them. A later adapter screened on the same seeds raises m (and must be declared by amendment before its launch); a later adapter should use fresh seeds (400340+, new leak check).
* The training groups and configs are not changed after this commit without an amendment. The forced-answer rows' correctness comes from the frozen scorer on the pilot samples (`FORCED_STOP_PILOT_REPORT.md`).
* Correct-when-finished guard in training (checked numerically, `out/ADVANTAGE_GUARD.json`): across all 357 real groups, correct forced answers have advantage > 0 (min +0.253, mean +0.350, max +1.282), wrong forced answers < 0 (-0.842 .. -0.253, mean -0.371; 110 groups hold a wrong forced answer; within-group margin correct - wrong >= 1.366), natural contrast rows -1.282 .. -0.253 (mean -1.025). All 15 correctness patterns of 4 forced answers pass the sign test for `wrong_reward` 0.0 (default) and -0.5 (stronger option, `build_groups.py --wrong-reward`).

## 8. Budget and frozen files
Prices (`out/PRICE_TABLE.json`, rate $0.001414/s, +100 s overhead per launch; cap = timeout x 1.15 for screens): training 1 launch $1.20 expected / $1.53 cap (A), $1.10 / $1.40 (B). Screen per 100-seed launch: **2-way (ckpt-50 + new) $4.56 / $5.25**, 3-way with base $6.60 / $7.60, ckpt-50 + 2 new adapters $6.73 / $7.75; the whole registered n=200 2-way = $9.13 expected / $10.51 total cap over two launches (each $5.25, fits $10); with a base arm $13.21 / $15.20 total, $7.60 per launch. Spend so far $4.57 of $50 (`SPEND_LEDGER.md`). The multi-adapter screen needs the screen runner to load several adapters in one process (not written; owner of `modal/`).
| frozen file | sha256 (first 16) |
|---|---|
| `data/groups.jsonl` (357 groups) | 4b49337e06bcf174 |
| `data/combined.jsonl` (regenerated by `build_combined.py`, not committed) | d7e096c03e080cd9 |
| `configs/fs-reinforce-from-grpo50.yaml` | e5e10f7abddb7234 |
| `configs/fs-combined-from-grpo50.yaml` | 9cf578bff6e23ef8 |
| `out/fresh_screen_seeds_400120_n200.json` | bac2356abe6d000a |
| `screen_gate.py` | 9863e29da27218dc |
| `prereg_power.py` | 6222fd2e4f57ece2 |
All paths relative to `round2/pivot/forced_stop_train/`.

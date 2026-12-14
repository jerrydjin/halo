# ckpt-40 evaluation: results (prereg `PREREG.md`, phase 2)

Written 2026-12-10 19:4x UK (Europe/London = UTC+0). Analysis only, $0 in this step. The three approved jobs (Jerry, 17:57 UK: "Go, auto-recharge is still off") all COMPLETED. Nothing was relaunched, resumed or confirmed; no ckpt-30.

## Verdict

**ckpt-50 stays.** ckpt-40 fails condition 1 of the ship rule (its macro CI against ckpt-50 is not entirely above 0). ckpt-40 is not flagged on any task and is not significantly worse on the target; it is simply not shown to be better on the general check.

## 1. Jobs, spend and balance (h200, $5.00/h)

| job | job id | runtime | cap | real cost (balance drop) | balance before | balance after |
|---|---|---|---|---|---|---|
| c40-target | 6b1ae8751d2c2e31c0b1a62f | 8m 48s | $3.4153 | $0.7500 | $79.16603 | $78.416033 |
| c40-general-a | 6b1aeb317e960a4a6333b04d | 57m 58s | $8.8298 | $4.9166 | $78.416033 | $73.499386 |
| c40-general-b | 6b1af9c47e960a4a6333f868 | 21m 16s | $5.0813 | $1.8333 | $73.499386 | $71.66606 |
| **total** | | 1h 28m 2s | **$17.3264** | **$7.49997** | | |

- Balance now **$71.66606**; drop from $79.16603 before the first job = **$7.49997**, equal to the sum of the three per-job drops.
- Runtime x $5/h gives $0.7333 + $4.8306 + $1.7722 = $7.3361; the balance drop is $0.164 more (about 2 minutes of billing), so the two agree.
- Cumulative spend from the $156.6657 baseline: **$84.9996 of $110** (was $77.4997); $25.00 remains. Floor $46.67: balance $71.67 is $25.0 above it.
- The guard ledger books each job at its cap ($17.33), which overstates the real $7.50.
- Both general jobs verified the ckpt-40 adapter sha256 pins (`cbba8c93...`, config `878cb94d...`) in their logs, and ran code `5cf24dbe`. Items and plan files of jobs A and B are byte-identical to the add-on's, so the pairing is item by item.

## 2. General check (624 items: ifeval 240, gsm8k 96, mmlu 192, tooluse 96; base and ckpt-50 reused)

Accuracy ckpt-40: ifeval 214/240 = 0.8917, gsm8k 95/96 = 0.9896, mmlu 170/192 = 0.8854, tooluse 82/96 = 0.8542, macro **0.9052**. Base macro 0.9320, ckpt-50 macro 0.8924.

**ckpt-40 minus base**

| task | n | ckpt-40 | base | diff pp | paired 95% CI pp | McNemar p |
|---|---|---|---|---|---|---|
| ifeval | 240 | 0.8917 | 0.9208 | -2.92 | [-6.25, +0.42] | 0.1435 |
| gsm8k | 96 | 0.9896 | 0.9896 | +0.00 | [+0.00, +0.00] | 1.0000 |
| mmlu | 192 | 0.8854 | 0.8906 | -0.52 | [-3.12, +2.08] | 1.0000 |
| tooluse | 96 | 0.8542 | 0.9271 | -7.29 | [-12.50, -3.12] | 0.0156 |
| **macro** | 624 | 0.9052 | 0.9320 | **-2.68** | **[-4.45, -1.09]** | |

**ckpt-40 minus ckpt-50**

| task | n | ckpt-40 | ckpt-50 | diff pp | paired 95% CI pp | McNemar p |
|---|---|---|---|---|---|---|
| ifeval | 240 | 0.8917 | 0.8875 | +0.42 | [-3.33, +4.17] | 1.0000 |
| gsm8k | 96 | 0.9896 | 0.9896 | +0.00 | [+0.00, +0.00] | 1.0000 |
| mmlu | 192 | 0.8854 | 0.8594 | +2.60 | [-0.52, +5.73] | 0.1797 |
| tooluse | 96 | 0.8542 | 0.8333 | +2.08 | [-3.12, +7.29] | 0.6875 |
| **macro** | 624 | 0.9052 | 0.8924 | **+1.28** | **[-0.39, +3.02]** | |

For comparison, the add-on had ckpt-50 minus base macro -3.96 pp (tooluse -9.38 pp). ckpt-40 is better than ckpt-50 by +1.28 pp on the macro, but the CI [-0.39, +3.02] includes 0. Missing ckpt-40 items: 0.

## 3. Target (L3-full, fresh block 440000-440299, n=300, 2,048 tokens, vLLM)

| arm | solved | success | Wilson 95% CI | tokens per solved | bootstrap 95% CI |
|---|---|---|---|---|---|
| ckpt-50 | 121/300 | 0.4033 | [0.3494, 0.4597] | 4151.67 | [3586.15, 4897.48] |
| ckpt-40 | 118/300 | 0.3933 | [0.3397, 0.4496] | 4285.49 | [3674.46, 5059.05] |
| base | did not run | - | - | - | - |

- Paired ckpt-40 minus ckpt-50: **-1.00 pp**, Newcombe 95% CI [-6.23, +4.24], **exact McNemar p = 0.8043**. Discordant pairs: ckpt-40 only 31, ckpt-50 only 34 (both 87, neither 148).
- Tokens per solved ratio ckpt-40 / ckpt-50 = 1.0322, 95% CI [0.8901, 1.1907]; mean tokens ratio 1.0066 [0.9802, 1.0322].
- **Base did not complete in the target job.** Its arm ended with verdict `STOP_server_not_ready` (its vLLM log is empty); ckpt-50 and ckpt-40 both finished 300/300. Base was the optional arm, and no retry is authorised, so it was not rerun. The prereg reports base only if it ran, so there is no base target number. This does not touch the ship rule, which pairs ckpt-40 with ckpt-50 only.

## 4. Ship rule, line by line (PREREG section 6, applied exactly)

| # | condition (ckpt-50 stays unless all hold) | observed | holds? |
|---|---|---|---|
| 1 | ckpt-40 minus ckpt-50 general macro 95% CI entirely above 0 (lower bound > 0) | +1.28 pp, CI [-0.39, +3.02], lower bound -0.39 | **NO** |
| 2 | no flag (task <= -10 pp vs base or vs ckpt-50; macro <= -5 pp vs base) | worst task vs base tooluse -7.29; worst vs ckpt-50 none negative beyond -0; macro vs base -2.68 | yes, no flags |
| 3 | target success not significantly worse than ckpt-50 (diff > 0 or McNemar p >= 0.05) | diff -1.00 pp, p = 0.8043 | yes |
| 4 | nothing missing (general items, both mandatory target arms for 300 seeds) | 0 general items missing; ckpt-50 and ckpt-40 300/300 | yes |

**Result: 3 of 4 hold, condition 1 fails. ckpt-50 stays.**

## 5. Consequences and caveats

- Submission docs are not changed. Only a short note is added (STATE.md); nothing in `competition/` is touched.
- One sample per item at T=1.0; the general-check macro CI half-width is about 1.7-1.9 pp, so a real +1.3 pp macro gain cannot be told from noise at n=624. The target check (n=300) cannot detect a 5 pp difference.
- ckpt-40 is numerically better than ckpt-50 on mmlu and tooluse and on the macro, and slightly worse on the target; no difference is significant.

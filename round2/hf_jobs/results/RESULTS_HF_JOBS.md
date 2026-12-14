# TL-20 results

Jobs: L3 pass1 6b18c0a76c85904311530f5e, L3 pass2 6b18c2f9126924c4c85203c0, general 6b18c0a86c85904311530f60 (all COMPLETED). Code pack d1fb384e578ca68db13d4d3f8d48ec3cc32912b5. HF balance $170.00 baseline -> $156.6657 after all jobs (total spend $13.3343 of $25).


## L3@2048, passes 0-2

| pass | adapter success | adapter finished | base success | base finished | diff (succ) | diff pp | McNemar p |
|---|---|---|---|---|---|---|---|
| 0 | 35/100 | 46/100 | 24/100 | 29/100 | +11 | 11.0 | 0.043285 |
| 1 | 42/100 | 51/100 | 22/100 | 28/100 | +20 | 20.0 | 0.000535 |
| 2 | 36/100 | 44/100 | 23/100 | 28/100 | +13 | 13.0 | 0.035082 |

| arm | success mean | range | SD | finished mean | range | SD |
|---|---|---|---|---|---|---|
| adapter | 37.667 | 35-42 | 3.786 | 47.0 | 44-51 | 3.606 |
| base | 23.0 | 22-24 | 1.0 | 28.333 | 28-29 | 0.577 |

Difference of means (adapter - base, successes): 14.667. Adapter ahead in 3 of 3 passes.
Pooled discordant pairs: adapter only 67, base only 23, exact McNemar p 4e-06 (passes share items, so the pooled p is not from independent pairs).

Claim wording: **the gain holds across seeds** (rule: holds only if ckpt-50 mean minus base mean > 0 and ckpt-50 beats base in at least 2 of the 3 passes).

## General check (ckpt-50 vs base)

| task | n | adapter | base | diff pp | 95% CI pp | McNemar p | finish a | finish b | flag |
|---|---|---|---|---|---|---|---|---|---|
| ifeval | 48 | 0.875 | 0.896 | -2.08 | [-12.5, 8.33] | 1.0 | 0.96 | 0.96 |  |
| gsm8k | 48 | 0.958 | 0.958 | 0.0 | [0.0, 0.0] | 1.0 | 1.00 | 1.00 |  |
| mmlu | 96 | 0.875 | 0.833 | 4.17 | [1.04, 8.33] | 0.125 | 1.00 | 0.99 |  |
| tooluse | 48 | 0.917 | 0.875 | 4.17 | [-6.25, 14.58] | 0.6875 | 1.00 | 1.00 |  |
| macro | | 0.906 | 0.891 | 1.56 | [-2.34, 5.47] | | | |  |

IFEval levels (adapter / base): prompt_strict 0.875 / 0.8958, prompt_loose 0.9167 / 0.8958, inst_strict 0.9028 / 0.8889, inst_loose 0.9306 / 0.8889

Flags: tasks flagged [], clear drops [], macro flagged False. No regression detected at this n; this is not evidence of no regression.
Rule: task FLAGGED if diff <= -10.0 pp; CLEAR DROP if flagged and CI upper < 0; macro FLAGGED if <= -5.0 pp.

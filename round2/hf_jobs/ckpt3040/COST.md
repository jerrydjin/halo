# ckpt-40 evaluation: cost table (phase 1, nothing launched)

2026-12-10 16:5x UK. All GPU jobs are HF Jobs, flavor **h200** at **$5.00/h**. Per-job cap = (ceil(timeout/60) + 1) min x $5.00/60, computed by the launcher's guard (`guard.job_cap_usd`). The guard books a finished job at its cap, so the ledger can exceed the real spend; the real spend should be about half the caps.

| job | preset | what | timeout | cap |
|---|---|---|---|---|
| 1 | `c40-target` | vLLM, ckpt-50 then ckpt-40 then base (if >= 600 s left), 300 L3-full items each, 2,048 tokens | 2,400 s | $3.4153 |
| 2 | `c40-general-a` | general_check, ckpt-40 adapter only, ifeval 240 + gsm8k 96 (336 items, 7 batches) | 6,300 s | $8.8298 |
| 3 | `c40-general-b` | general_check, ckpt-40 adapter only, mmlu 192 + tooluse 96 (288 items, 6 batches) | 3,600 s | $5.0813 |
| | | **sum of caps** | | **$17.3264** |

## Where the timeouts come from (evidence jobs, same code and GPU)

- General jobs: generation seconds per batch in the add-on's records (`secs`): job A adapter arm 7 batches = 3,233 s (mean 462 s, max 536 s); job B adapter arm 6 batches = 1,325 s (mean 221 s, max 534 s). Model load plus datasets about 100-200 s. Items per second at that rate: A 336 / about 3,400 s = 0.10; B 288 / about 1,500 s = 0.19. One arm only (the add-on ran two arms in one job; its job A was cut at 6,300 s with both arms, which is why no resume is planned and why the timeout is kept at 6,300 s for half the work). Expected run time: A about 3,400 s, B about 1,500 s. Timeout margins: 1.9x and 2.4x.
- Target job (efficiency add-on tokens job, 2 arms of 300 items): wall per arm 140.8 s and 125.1 s (about 2.1-2.4 items/s with vLLM at concurrency 128), job time 230.5 s and 172.5 s, adapter download 12.6 s, merge 22.6 s, whole job 8 min 17 s. Three arms plus two merges: about 12 minutes expected. Timeout 2,400 s is 3.3x that; the job skips base if less than 600 s remain.
- Expected real spend: A about $4.7 + B about $2.1 + target about $1.0 = **about $8**, against **$17.33** of caps.

## Fit

| check | value | limit | result |
|---|---|---|---|
| cumulative spend after all three caps (worst case) | 77.4997 + 17.3264 = **$94.8261** | $110.00 | fits, $15.17 spare |
| remaining budget before | $32.5003 | - | caps use 53% |
| HF balance now | $79.16603 (read 16:5x UK) | - | open caps 0 |
| balance after all three at full cap, worst case | 79.1660 - 17.3264 = **$61.8396** | floor **$46.67** | fits, $15.17 above the floor |
| each job on its own, guard floor check | $75.7507 / $70.3362 / $74.0847 | $46.67 | all pass (`DRYRUN_OUTPUT.txt` section 3) |

Not included: nothing for resume jobs (none authorised), nothing for a second target block, no confirm run. If a job is cut by its timeout it is reported as cut and ckpt-50 stays (PREREG section 6).

## Gate found in the dry run

The guard refuses every launch until `--autorecharge-off-confirmed "<who/when>"` is given, and the launcher additionally requires that text to contain "ckpt-40". Jerry's confirmation that HF auto-recharge is OFF is therefore needed before any launch. It has not been given in this task.

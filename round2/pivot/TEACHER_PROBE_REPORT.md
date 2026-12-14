# Mistral Large 4 teacher-repair probe. 2026-12-05 (Europe/London = UTC)

**Verdict: NO-GO** against the preregistered gates (solve ≥ 50% AND median ≤ 900 Mini tokens on the probe items). Do not start the 200-trace collection.

20-attempt probe, no adaptive retry, no Modal, no GPU, no SFT, no 200-trace run, no push, no Baseten. A local $0 preflight (`teacher_probe.py selftest`, mocked client) passed first: prompt build, parse, frozen scorer, Mini+provider token counts, cost accounting, and the cap-stop. Sampling then ran until the spend guard refused the next call.

Teacher: OpenRouter `mistralai/mistral-large-4-0` (canonical `mistralai/mistral-large-4-0-20261006`). Live price confirmed 5 Dec 2026 23:08 UTC from public `GET /api/v1/models`: **$0.70 / $2.10 per 1M** input/output, one endpoint (`mistral/zdr`). Reasoning is optional, default on; supported efforts are only `high` and `none`; this probe used `high`.

## Items and leak check

The published probe in `ALT_HOSTS_AND_TEACHER_REPAIR.md` is a fixed 20-attempt L4 claim-assembly job (the FULL multi-turn protocol: 4 tool rounds + claim, 24 calls), TRAIN split only. Official L4 *ladder* items in `build_ladder.l4_items()` are built only from held-out solver transcripts on seeds 20000–20039, so they are excluded. L3 ladder items were not mixed in: the GO gates and the $0.14 / $0.25 cost model are for L4/FULL traces, and adding easier L3 items would inflate the solve rate of a probe whose job is to decide whether to collect 200 L4 traces.

Seeds allocated: 20 distinct TRAIN-eligible seeds **100700–100719** (from 100700 upward, after the R1 train range 100000–100699; eval collisions skipped via exact and structural target hashes). 15 of 20 were started; 5 were never called because the cap stopped the run.

Leak check: **PASS** (asserted in code, recorded in `teacher_probe/leak_check.json`). Zero overlap with FROZEN 7700–7735, HELDOUT 20000–20099, R1 train, pilot 200000–200799, and pivot pools. `interp_splits.check`: seed / exact-hash / structural-hash overlap with eval = 0.

## Results

- solve rate: **2/15 = 0.133** (Wilson 95% CI **0.037–0.379**). The upper bound is still below 50%. Completing the remaining five items could not have cleared the gate even in the best case (7/20 = 35%, and the doc already says stop below 35%).
- finished (every completed turn had `finish_reason == stop`): 3/15. Of those, one is the cap-stopped partial (seed 100714, 4 turns, no claim).
- accepted (correct, all turns finished, no second pass): **1/15** (seed 100711 only). The other success (100705) wrote a correct CLAIM but had an earlier `finish_reason=length` turn.
- buckets: truncated 12, success 2, distractor 1.

Dominant failure: on **11 of the 14 completed attempts**, the last turn ended `finish_reason=length` with 2,047 of 2,048 completion tokens spent as reasoning and an empty visible answer — no CLAIM. High reasoning ate the per-call budget on the turn that had to write the claim.

### Length

Tokens-to-answer = cumulative completion tokens through the first parseable CLAIM. Only 3 of 15 items emitted a CLAIM (2 correct, 1 distractor). For items with no CLAIM, tokens-to-answer is undefined; total Mini completion tokens over all turns are reported as well.

| set | Mini tokenizer (primary, SFT length) | provider `completion_tokens` (includes reasoning) |
|---|---|---|
| correct outputs (n=2) | median **4,093**, p90 5,107, mean 4,093, min 2,825, max 5,361 | median **3,813**, p90 4,809, mean 3,813, min 2,568, max 5,058 |
| all outputs with a CLAIM (n=3) | median **4,103**, p90 5,109, mean 4,096, min 2,825, max 5,361 | median **3,765**, p90 4,799, mean 3,797, min 2,568, max 5,058 |
| all 15 attempts, total Mini / provider tokens (every turn) | median **5,122**, p90 7,056, min 2,825, max 7,126 | (provider totals: median ~4,794, min 2,568, max 6,707) |

GO length uses the Mini median on **correct** outputs (must be ≤ 900). Both correct traces are three to six times that cap (2,825 and 5,361). Mini vs provider medians on correct outputs differ by about 280 tokens (~7%); GO uses Mini.

### Per-level breakdown

All items are level FULL (L4-style claim assembly). No L3 ladder items were run (see above).

| level | n started | correct | finished | accepted | solve (Wilson 95%) | Mini median correct | Mini median (with CLAIM) |
|---|---:|---:|---:|---:|---|---:|---:|
| FULL | 15 | 2 | 3 | 1 | 0.133 (0.037–0.379) | 4,093 | 4,103 |

Per item:

| seed | bucket | finished | accepted | Mini tta | provider tta | last-turn finish | cost |
|---:|---|---|---|---:|---:|---|---:|
| 100700 | truncated | no | no | — | — | length (2047 reasoning / 2048) | $0.01289 |
| 100701 | truncated | no | no | — | — | length (2047 / 2048) | $0.02045 |
| 100702 | truncated | no | no | — | — | length (2047 / 2048) | $0.01985 |
| 100703 | truncated | no | no | — | — | length (2047 / 2048) | $0.01794 |
| 100704 | truncated | no | no | — | — | length (2047 / 2048) | $0.01442 |
| 100705 | **success** | no (earlier length turn) | no | 5,361 | 5,058 | stop | $0.01814 |
| 100706 | distractor | yes | no | 4,103 | 3,765 | stop | $0.01385 |
| 100707 | truncated | no | no | — | — | length (2047 / 2048) | $0.02168 |
| 100708 | truncated | no | no | — | — | length (2047 / 2048) | $0.02246 |
| 100709 | truncated | no | no | — | — | length (2047 / 2048) | $0.01432 |
| 100710 | truncated | no | no | — | — | length (2047 / 2048) | $0.01525 |
| 100711 | **success** | yes | **yes** | 2,825 | 2,568 | stop | $0.01128 |
| 100712 | truncated | no | no | — | — | length (2047 / 2048) | $0.01604 |
| 100713 | truncated | no | no | — | — | length (2047 / 2048) | $0.01638 |
| 100714 | truncated (cap stop mid-traj) | 4/4 turns that ran were stop; no CLAIM | no | — | — | stop, then guard | $0.01243 |

## Spend

- hard cap: **$0.25**
- tracked spend (sum of per-call `usage.cost`): **$0.24737**
- API calls: 73. HTTP errors: 0. 429s: 0.
- stop reason: `guard: $0.247365 + worst $0.008646 > $0.25` — the 15th trajectory had finished 4 turns; the next call’s reserved worst case ($0.00865) would have crossed the cap, so it was not sent. Seeds 100715–100719 were never started.

A call is refused when `spent + (est_input * $0.70/1M + 2048 * $2.10/1M) * 1.25` would exceed $0.25. `max_tokens=2048` is the per-call ceiling (reasoning + visible output combined, per OpenRouter docs), so a single call cannot blow the cap. Per-attempt cost ran hotter than the $0.14 expected / $0.18 conservative model (~$0.016 average over the 15 started), which is why the cap hit at 15/20.

## GO / NO-GO

- solve ≥ 50%: **no** (2/15 = 13.3%; Wilson 3.7–37.9%).
- Mini median on correct outputs ≤ 900: **no** (median 4,093; both correct traces ≥ 2,825).
- The probe also stopped short of 20 attempts because of the cap.
- **NO-GO**. The 200-trace collection (cap $6.40) is not started. The doc’s own early-stop line (“below 35% solve or still long, stop”) applies on both counts.

## Disclosure (`generated_with`)

```json
{
  "provider": "openrouter",
  "model_id": "mistralai/mistral-large-4-0",
  "canonical_slug": "mistralai/mistral-large-4-0-20261006",
  "date": "2026-12-05",
  "params": {
    "temperature": 0.3,
    "top_p": 1.0,
    "max_tokens": 2048,
    "reasoning": {"effort": "high"},
    "tool_rounds": 4,
    "tool_limit": 24,
    "k": 1,
    "system_prompt": "You are investigating a small planted-circuit network with the provided tools. Be brief. Do not copy large tables into your thinking. When you have enough evidence, write the final message as exactly the CLAIM block required by the prompt (output, components, function, ablation_effect).",
    "usage_include": true
  }
}
```

Each raw trajectory in `round2/pivot/teacher_probe/traj_<seed>.json` stores the same object, plus per-turn provider and Mini token counts, `usage`, and the frozen scorer row.

## Caveats

- The cap stopped the probe at 15/20 attempts (mid-way through seed 100714). That does not change the verdict: 2/15 is already a miss, and both correct traces are far over 900 tokens.
- Mini vs provider token counts differ (correct-output medians 4,093 vs 3,813). GO uses the Mini tokenizer, which is the SFT length. The gap is modest and does not flip any gate.
- Reasoning effort is `high` (the only on-setting this model advertises). High reasoning often consumed the entire 2,048-token last-turn budget (`finish_reason=length`, 2,047 reasoning tokens, empty visible answer). Turning reasoning off was not tried; it was not part of this approved probe.
- A short system prompt asked the teacher to be brief and to use the official CLAIM block; it is disclosed above. It did not produce short traces.
- One trajectory is one item (k=1). No retry after sampling started. The one-retry rule was not used.
- OpenRouter key usage before this run was already $0.2725 against a $50 key limit; this probe added $0.24737. The key was never printed or logged.

Nothing else was launched.

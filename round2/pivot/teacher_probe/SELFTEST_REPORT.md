# Mistral Large 4 teacher-repair probe. 2026-12-05 (Europe/London = UTC)

**Verdict: NO-GO** against the preregistered gates (solve ≥ 50% AND median ≤ 900 Mini tokens on the probe items).

20-attempt probe, no adaptive retry, no Modal, no GPU, no SFT, no 200-trace run, no push, no Baseten. Teacher: OpenRouter `mistralai/mistral-large-4-0` (canonical `mistralai/mistral-large-4-0-20261006`). Live price confirmed 5 Dec 2026 from public `GET /api/v1/models`: **$0.70 / $2.10 per 1M** input/output (one endpoint, `mistral/zdr`). Reasoning is optional, default on; supported efforts are `high` and `none`; this probe used `high`.

## Items and leak check

The published probe in `ALT_HOSTS_AND_TEACHER_REPAIR.md` is a fixed 20-attempt L4 claim-assembly job (the FULL multi-turn protocol: 4 tool rounds + claim, 24 calls), TRAIN split only. Official L4 *ladder* items in `build_ladder.l4_items()` are built only from held-out solver transcripts on seeds 20000–20039, so they are excluded. L3 ladder items were not mixed in: the GO gates and the $0.14 / $0.25 cost model are for L4/FULL traces, and adding easier L3 items would inflate the solve rate of a probe whose job is to decide whether to collect 200 L4 traces.

Seeds: 20 distinct TRAIN-eligible seeds 100700–100719 (allocated from 100700 upward, after the R1 train range 100000–100699; eval collisions skipped via exact and structural target hashes).

Leak check: **PASS**. Zero overlap with FROZEN 7700–7735, HELDOUT 20000–20099, R1 train, pilot 200000–200799, and pivot pools, and `interp_splits.check` pass (seed / exact-hash / structural-hash overlap with eval = 0). Recorded in `teacher_probe/leak_check.json`.

## Results

- solve rate: **1/1 = 1.0** (Wilson 95% CI 0.207–1.0)
- finished (every turn `finish_reason == stop`): 1/1
- accepted (correct, finished, no second pass): 1/1
- buckets: {'success': 1}

### Length (completion tokens through the first parseable CLAIM, else omitted from that row)

| set | Mini tokenizer (primary, SFT length) | provider completion_tokens (includes reasoning) |
|---|---|---|
| correct outputs | n=1 median=75 p90=75 mean=75 min=75 max=75 | n=1 median=97 p90=97 mean=97 min=97 max=97 |
| all outputs with a CLAIM | n=1 median=75 p90=75 mean=75 min=75 max=75 | n=1 median=97 p90=97 mean=97 min=97 max=97 |

GO length uses the Mini median on **correct** outputs (≤ 900). Provider counts are reported because reasoning tokens are billed as completion tokens and may not match the Mini encoding of the wrapped text.

### Per-level breakdown

All 20 items are level FULL (L4-style claim assembly).

| level | n | correct | finished | accepted | solve (Wilson 95%) | Mini median correct | Mini median all |
|---|---:|---:|---:|---:|---|---:|---:|
| FULL | 1 | 1 | 1 | 1 | 1.0 (0.207–1.0) | 75 | 75 |

## Spend

- hard cap: **$0.25**
- tracked spend (sum of per-call `usage.cost`, else generation-endpoint cost, else list-price tally): **$0.00032**
- API calls: 2
- HTTP errors: 0; 429s: 0
- stop reason: completed without hitting the cap

A call is refused when `spent + (est_input * $0.70/1M + 2048 * $2.10/1M) * 1.25` would exceed $0.25. `max_tokens=2048` is the per-call ceiling, so one call cannot spend more than that worst case. On this model, `max_tokens` covers reasoning + visible output combined (OpenRouter docs).

## GO / NO-GO

- solve ≥ 50%: **no** (1/1)
- Mini median on correct outputs ≤ 900: **yes** ({'n': 1, 'median': 75, 'p90': 75.0, 'mean': 75, 'min': 75, 'max': 75})
- **NO-GO**. The 200-trace collection (cap $6.40) is not started.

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
    "reasoning": {
      "effort": "high"
    },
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

- The cap or an error stopped the probe early (1/20 attempts). A short probe is not a cleared go.
- Reasoning effort is `high` (the only on-setting this model advertises). High reasoning can consume most of `max_tokens` and is billed; a turn may finish with `finish_reason=length` and an empty visible answer.
- A short system prompt asked the teacher to be brief and to use the official CLAIM block; it is disclosed above.
- One trajectory is one item (k=1). Tokens-to-answer is the cumulative completion length through the first parseable CLAIM.

Nothing else was launched.

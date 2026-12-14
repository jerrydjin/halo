# Prereg amendment: low-effort base E0 probe (`e0_effort`). 2026-12-05 23:21 UTC (Europe/London = UTC)

## Approval
Jerry's card, answered in Andrej's transcript (position 807, 23:15 UTC 5 Dec): **"Yes, run the effort probe, cap $0.50"**. Relayed words: "yes, run the low-effort base probe on the 30 L3 items, cap $0.50". Nothing else is approved (no SFT, no GRPO, no push).

## What runs
- **Base** Inkling-2-Mini only (revision fcd43a42, **no adapter**).
- Efforts **0.2 then 0.1**. If both will not fit in the remaining deadline, 0.2 is completed first and 0.1 is skipped.
- The same 30 L3-full E0 items (seeds 20000–20029), greedy T=0.0, top_p=1.0, cap 2048, stop_frac OFF, gen seed 0. Same `l3_pass` / `score_pass` / `run_eval.load_generate` harness as E0, with `reasoning_effort` parameterized.
- Before each pass the first item is rendered and the line `Thinking effort level: {effort}` is checked; a mismatch aborts with no further sampling.

## Hard cap $0.50
H200 rate $0.001414/s. Function timeout **238 s**, deadline **226 s**, watchdog 238 s.
Launcher worst-case (existing convention): `(min(238, 238) + 100) * 0.001414 = $0.4779`. The 100 s is start-up + idle-tail margin. The remaining $0.0221 of the $0.50 is reserved for the mandatory Modal CPU preflight (~$0.001 historically) and CPU/memory charges (E0 was ~$0.01 on a longer run). The function timeout is the hard stop; the body also stops starting a new effort if less than 15 s remain and commits partial results.

E0's adapter pass cost $0.77555 in 544 s (one 30-item chunk 497.7 s). Two efforts at that wall would not fit in $0.50. If low-effort traces finish well short of 2048 tokens, a 30-item batch can complete in the ~168 s of generation budget after load; if they still run long, `max_time` may cut the batch and those items are reported as time-cuts, not as 2048-length failures.

## Go criteria (preregistered)
Per effort: finished **≥ 16/30** AND correct-when-finished **≥ ~70%**. Compared with the frozen E0 base row: finished 11/30, success 8/30, acc|fin 8/11 = 0.727, median finished tokens 1,565.

## Important context (effort of prior runs)
S0, S1 and E0 already passed `reasoning_effort=0.1` explicitly (they did **not** rely on the template default of 0.9). See EFFORT_AND_GRPO_PRECHECK.md item 1. This probe's 0.1 arm, if it runs, is a base-model replication of the frozen ladder/E0-base cell (E0 itself was adapter-only). The new cell is **0.2**.

## Guard
`--launch` and `--preflight-only` require `EFFORT_PROBE_LAUNCH_APPROVED=1`. Dry-run is allowed without it. Standing one-retry rule: one fix-and-retry within this same cap only if an infra bug crashes the run before any sampling.

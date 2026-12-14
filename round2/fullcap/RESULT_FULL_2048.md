# FULL eval_interp at 2,048 tokens/turn: base vs GRPO ckpt-50 (seeds 20000-20029, one load, 1 repeat)

Run 2026-12-08 11:02-11:18 Europe/London, Modal app `ap-cNi9UgDIlQ5mjZhfja3cMk` (`interp-fullcap`), wrapper commit `e846ac073570811c1f2faccf40306ebe64eec36a`.
Judged cap = 2,048, fixed ex ante in `3cf090908d02ebd1e31c77b1c53108469bf70895` (2026-12-06 16:33:56 UK), before this run. Protocol: official `competition/interp_env/eval_interp.py`
(sha256 be070f74...ab68), 4 tool rounds + CLAIM, 24 calls, T=1.0, top_p 1.0, effort 0.1, stop_frac 0.9, eager, multimodal loader, `--repeats 1 --seed 0`,
`--deadline-s 0` (no episode cut; guard did not trip, `skipped_deadline_turns` 0 both arms). Adapter sha256 11c18727...2598 verified in-container. rc 0, metrics complete.

| arm | success | finish (CLAIM produced) | correct-when-finished |
|---|---|---|---|
| base | 1/30 = 3.3% [0.6, 16.7] | 27/30 = 90.0% [74.4, 96.5] | 1/27 = 3.7% [0.7, 18.3] |
| ckpt-50 | 1/30 = 3.3% [0.6, 16.7] | 27/30 = 90.0% [74.4, 96.5] | 1/27 = 3.7% [0.7, 18.3] |

Wilson 95% CIs. Paired exact McNemar (two-sided): success trained-only 1 / base-only 1, p = 1.000; finish trained-only 2 / base-only 2, p = 1.000. No detectable difference; n=30 is far too small to see anything under ~30 pp.
Buckets: base wrong_circuit 25, distractor 1, truncated 3, success 1; ckpt-50 wrong_circuit 23, distractor 3, truncated 3, success 1.

**The cap does not bind on the FULL task.** Largest single-turn generation: base 762 tokens, ckpt-50 505 (cap 2,048). Every episode in both arms has all turns <= 1,024 tokens (30/30 each); <= 512: base 22/30, ckpt-50 30/30.
So the same records would score identically at a 1,024 cap (exact re-score from these records, $0, no run), and at 512 for ckpt-50. The 3 truncated episodes per arm are not cap hits (no turn near 2,048): they never left thinking / wrote no CLAIM.
This contrasts with the L3-full screen (finish 46 vs 29, success 35 vs 24 at 2,048): that single-step task is where the budget binds, the FULL task is where ckpt-50 shows no effect at n=30.
Sampling is stochastic (T=1.0): "identical at 1,024" holds for these records, not as a claim about a fresh run.

Spend: wall 966.2 s on one H200; billing (daily bucket, may still move until the 11:00 hour closes at 12:00 UK) run $1.427861, two CPU preflights $0.002077 + $0.001938 = $1.431876 total. Cumulative $13.750929 (was $12.287818; dev60 settled billing adds +$0.031235 vs its provisional $2.427270).
Not run: 1,024 and 4,096 (wait for Jerry; 1,024 is derivable from these records as above). Raw: `cap2048_20261208/` (records, scored, metrics, turn_tokens, eval.log, SUMMARY.json); reproduce: `python3 round2/fullcap/summarize_fullcap.py round2/fullcap/cap2048_20261208`.

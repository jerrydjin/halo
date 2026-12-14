# Cloud spec: FULL swing arm (b), on-policy expert relabelling (DAgger-1). Code only: no secrets, no Modal launches, no spend.

Read first: round2/fullswing/PREREG_FULLSWING_DAGGER_20261208T1430Z.md (the rules, including amendment 1) and the arm (a) code it reuses:
build_sft_data.py (guard, rows), full_eval_lib.py + modal_full_eval.py (FULL eval kinds), fsw_train_lib.py + modal_fullswing_train.py
+ fsw_sft.py (Halo SFT from ckpt-50), summarize_dev60.py, test_fullswing.py, competition/interp_env/{loop.py,solver_r1.py,scorer.py,eval_metrics.py}.
Do NOT change arm (a)'s behaviour or literals (its kinds, CONFIG, EXPECT_SHA, T_FN). Add new files and new kinds next to them.
Commit on your branch with tests passing (`python -m pytest round2/fullswing -q`, CPU, no torch/GPU needed for new tests).

## Part A: sampling and dev60 eval kinds (full_eval_lib.py, modal_full_eval.py)
1. kind `dagsample`: adapter ckpt-50 (pinned path + sha as dev30new), arms "trained", blocks ((610013, 60),), run through the seed-range-only
   launcher eval_interp_anyseed.py (seeds outside 20000-20099, as kind screen), t_fn 1500, cap_usd 2.26 ((1500+100) x 0.001414 = 2.2624).
   Same PROTOCOL_ARGV (official eval_interp, cap 2048, --backend hf). Records are written to the run dir on the volume as for other kinds.
2. kind `dagdev60`: adapter "dagger" = newest checkpoint-* under /mnt/halo/checkpoints/interp-fullswing-dagger-lora, requires --expect-sha
   (as sftdev60 with SFT_ROOT), arms "trained", blocks ((20000, 30), (20060, 30)), t_fn 2900, cap_usd 4.24 ((2900+100) x 0.001414 = 4.242;
   keep the existing worst_case_usd <= cap assertion; round the cap up to 4.25 if the assertion needs it, and say so).
   Early-stop rule from prereg section 4: after block 1, skip block 2 iff solved(block1) + 30 < 8 (record "skipped_by_rule" in result.json).
3. One GPU function per kind with the literal timeout, as the file does now. The CPU preflight must accept both kinds (dagdev60 with
   --require-adapter only after training exists; without it, it checks literals and the launcher only).
4. Tests: literals (t_fn, cap, blocks, arms, launcher use) and the skip rule.

## Part B: data builder round2/fullswing/build_dagger_data.py (CPU, numpy only)
Input: `--records DIR` (eval_interp output of kind dagsample: <dir>/trained/repeat0/records.json, or any records.json under it).
Output dir default round2/fullswing/data/dagger/: rows.jsonl (same row schema as data/sft_rows.jsonl, which Halo's config reads:
`messages`, `reasoning_effort`), stats.json, leak_report.json, states.jsonl.gz (one line per state with its keep/drop reason).
1. Seeds: every record seed must be in 610013-610072 and pass the collision check against build_sft_data.RESERVED plus (600000, 600243)
   (exact_h on target, struct_h on gt). Any violation means exit 1.
2. States: for record rec with turns t_0..t_{R-1} (rec["turns"], raw model text incl. thinking): state r = the transcript before turn r.
3. Replay + relabel: for each r, run loop.run([target], gen, caps=lambda rnd, n: 2048, rounds=4, limit=24) where gen returns the recorded
   rec["turns"][j]["text"] verbatim for rounds j < r and the guarded expert for rounds >= r. Assert the replayed msgs[:2r+1] equal rec["msgs"][:2r+1]
   exactly; on a mismatch, drop the state with reason "replay_mismatch" (report count; expect 0).
   Expert = build_sft_data.guarded(PrefixExpert(SolverR1(4, 24, rng_seed=1))), where PrefixExpert, on its first call for an env at round r > 0,
   creates the SolverR1 state exactly as SolverR1.__call__ does, sets st["P0"] to the probe set its round-0 step would have chosen
   (same style RNG; do NOT emit round-0 calls), then ingests EVERY results message in the prefix in order (msgs[2], msgs[4], ...), and uses
   the events of the LAST one as `new` for its Seen lines. After that it behaves exactly like SolverR1. It must read nothing but msgs,
   target["seed"], and its own env scratch (the existing guard enforces this; add a test that a target/env read raises LeakError).
   The budget is the real env's: the replay leaves used = the prefix's calls; rounds left = 4 - r.
4. Keep rule: keep the state iff the continuation's final claim scores bucket "success" with scorer.score / eval_metrics, as build_sft_data does.
   Otherwise drop with reason ("expert_fail_<bucket>"). Row = build_round1.rows_from(continuation) row for turn r (history = the model's
   prefix, target = the expert's turn r). Assert that row's history messages equal the recorded model prefix. Run r1_leak_check.check_row on
   expert rows (0 violations or exit 1).
5. Own claims: if rec["final"] has a claim and the official score has comps_ok, the state at the final round gets row = prefix + ckpt-50's own
   final turn (rec["turns"][-1]["text"], rendered through the same row builder so the format is identical), and NO expert row for that state.
   stats: own_claim_rows, own_claim_rows_fn_ok.
6. Upweight: an expert row whose target makes >= 1 read_activations call with a list `inputs` is written twice (stats: probing_rows, written).
7. stats.json: records, states, kept, dropped by reason, expert continuation success rate, rows by type (expert/own_claim), probing share,
   rows per turn index, calls the expert makes per kept state, sha256 of rows.jsonl. Deterministic (same input = same bytes).
8. Tests (CPU): build a few fake "model" records by running loop.run with a weak scripted policy (e.g. SolverR1 truncated to 1-2 calls/round,
   or fixed calls), then check: replay equality, LeakError guard, budget (a state with 0 calls left and no claimable evidence is dropped),
   one target per prompt, upweight count, seed-range refusal, determinism.

## Part C: training entrypoint round2/fullswing/modal_dagger_train.py + configs/fullswing-dagger-from-ckpt50.yaml
1. Config = copy of configs/fullswing-sft-from-ckpt50.yaml with: dataset /workspace/fsw_data/dagger_rows.jsonl, learning_rate 5.0e-05,
   warmup_steps 1, max_steps 12 (placeholder; I set the final value = min(12, one epoch from the preflight's steps_per_epoch_est)), save_steps
   = max_steps, output_dir /mnt/halo/checkpoints/interp-fullswing-dagger-lora. Everything else identical.
2. modal_dagger_train.py: same shape as modal_fullswing_train.py (reuse fsw_train_lib; refactor only by adding parameters with defaults that keep
   arm (a) byte-identical in behaviour). Literals: T_FN 900, CAP_USD 1.41 ((900+100) x 0.001414 = 1.414, so use 1.42 if the assertion needs it),
   INIT ckpt-50 + sha, CONFIG above, DATA_SRC round2/fullswing/data/dagger/rows.jsonl, CKPT_ROOT interp-fullswing-dagger-lora, the same GATE
   (configs/fullswing_health_gate.yaml), EFFECT_MIN 0.02 applied to BOTH |new-off| and |new-ckpt50| (prereg amendment 1). main(expect_sha,
   expect_rows) checks the local file before spawning. The preflight checks config parse (CPU path as fsw_sft.py does), key check, packing
   rules, steps_per_epoch_est, and asserts config max_steps <= min(12, steps_per_epoch_est) and < 23.
3. Tests for literals and the max_steps assertion.

## Part D: verdict round2/fullswing/summarize_dagger_dev60.py
Like summarize_dev60.py, but: base / ckpt-50 come from the committed records (round2/fullcap/cap2048_20261208 for 20000-20029,
round2/fullswing/runs/dev30new_1796732469 for 20060-20089), arm "dagger" from --dagdev60 DIR. Missing dagger seeds count as not success,
not finished, comps wrong (do not raise). Rule (prereg section 4): success > 4 and > 3; success >= 8; finish >= 48; malformed <= 1;
components right >= 25. Report probing (read / any), calls used (median, distribution), fn_ok given comps_ok, buckets, and an exact
McNemar vs each baseline (reported only). Writes DAGGER_DEV60_VERDICT.json/.md. Tests: rule incl. missing seeds; baseline numbers reproduce
the prereg table (base 4/54/0/31, ckpt-50 3/56/1/31).

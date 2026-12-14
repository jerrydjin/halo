# L3@2048 eval

`l3_eval.py` scores base Inkling-2-Mini and an adapter on the single-step L3 ladder item at 2,048 new tokens. It runs the harness of the ckpt-50 n=100 screen (`round2/pivot/modal/pivot_stage_screen.py`, `run_screen`) without Modal, from this repository alone.

## Commands

```bash
# CPU check: no model, no network. Prints DRYRUN_OK.
python3 competition/l3_eval/l3_eval.py --adapter jerrydjin/inkling-2-mini-halo-grpo-ckpt50 --seeds 3 --dry-run

# GPU run: writes records and summary.json to --out, prints SCORE base <frac> and SCORE adapter <frac>.
python3 competition/l3_eval/l3_eval.py --adapter jerrydjin/inkling-2-mini-halo-grpo-ckpt50 --seeds 3 --out /tmp/halo-l3-eval

# CPU tests
python3 competition/l3_eval/test_l3_eval.py          # or: python3 -m pytest competition/l3_eval/test_l3_eval.py
```

The real run refuses the placeholder adapter, a local directory without `adapter_config.json`, and a Hub id with no public `adapter_config.json`. Replace the placeholder with the published adapter before you use the command.

## Protocol

| | |
|---|---|
| Items | L3-full, item seeds 400000-400099 (seed list sha256 `ac676ead...`), built by the frozen `build_ladder.l3_item` |
| Model | `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, adapter loaded once by `run_eval.load_generate(..., "eager")` |
| Sampling | 2,048 new tokens, `reasoning_effort` 0.1, T=1.0, top_p 1.0, no `stop_frac`, one sample per item per arm per pass |
| Chunks | harness chunker (n·L² ≤ 140e6, at most 34 rows): 34/34/32 |
| Order | per chunk the adapter arm, then the base arm under PEFT `disable_adapter()` |
| Seeds | `--seeds N` runs N passes. Chunk c of pass k samples with seed `(100 + c) + 1000·k`, the same for both arms of the chunk. Pass 0 is the screen: seeds 100, 101, 102 |
| Scoring | frozen ladder `score_text` + `second_pass` (`pivot_stage_eval.score_pass`), statistics by the screen analyser `analyze_screen.analyze`: finished, success, Wilson 95%, exact McNemar, paired Newcombe, per pass and pooled over passes |

The output dir holds `passN/records.json` (the screen's record format), `passN/scored.json`, `log.json` and `summary.json`. The `SCORE` lines give pooled success over all passes.

## Vendored code

`vendor/` holds byte-for-byte copies of the frozen code. `vendor/VENDOR_SHA256.txt` lists each file's sha256 and its source:

- From `/workspace/halo-staging`, which is not in git: `ladder/build_ladder.py`, `ladder_score.py`, `second_pass.py`, `toy_scaled.py`, plus `eval/run_eval.py` with the three modules it imports at top level (`thinking.py`, `report.py`, `verifiers.py`).
- From this repository: `pivot_stage_eval.py`, `pivot_stage_screen.py`, `analyze_screen.py` and `screen_seeds.json`.

The ladder's other imports (`scorer`, `toy`, `iprotocol`, `loop`, `solver_r1`, `tools`, `protocol`) come from `competition/interp_env/`. `vendor_path.py` is the one path shim. The vendored files still put `/workspace/halo-staging/...` on `sys.path`. The shim imports every module they need from the repository first and then removes those entries, and it raises if a frozen module resolves from anywhere else.

## What is proven on CPU

- Each vendored file matches its listed sha256. The dry-run also checks that each one is byte-identical to its source when the source exists on the host. On this box every staging source exists, and all twelve match.
- The ladder files, `pivot_stage_eval.py`, `pivot_stage_screen.py`, `analyze_screen.py` and `screen_seeds.json` match the shas in `competition/ckpt50/pins.json`.
- Re-scoring the committed screen records (`round2/pivot/screen100/out/records.json`) with the vendored scorer and the repo's `interp_env` gives adapter 46 finished / 35 success and base 29 / 24. The scored output is byte-identical to the committed `SCREEN100_SCORED.json`, so the repo's `iprotocol.py` scores these records the same way as the staging copy.
- With the same fake model, pass 0 makes the same `generate` calls as the vendored `run_screen`, with the same prompts, chunk order, arm order, seeds and sampling dict (`max_time` aside). It also writes the same records.
- Passes 1 and later change only the seed.

## What is not proven

- No GPU run of this entrypoint has been done. Generation, `load_generate` against the pinned snapshot, and the token-length plan (the run checks the chunk max lengths against the screen's 1785/1788/1794 and stops on a mismatch) are untested here.
- The screen loaded `thinkingmachines/Inkling-2-Mini` by Hub id without a revision. This entrypoint pins `fcd43a42...`, the revision in the adapter's pins. They match only if that was the Hub's main revision on the screen's date.
- The screen passed a Modal deadline as `max_time`. This entrypoint passes none. The deadline never cut the screen (time_cut 0 in every chunk), but a slower GPU here runs to the 2,048-token cap.
- The CPU dry-run orders items by a character-length proxy. The 34/34/32 sizes hold for any prompt under 2,029 tokens, but which items share a chunk, and so which seed each item gets, depends on the real token lengths. Only the real run computes those.
- Sampling on another GPU, driver or library version can differ from the screen's tokens even with the same seed. Pass 0 repeats the screen's protocol, but its numbers do not have to come out the same.
- One pass took about 47 minutes on the screen's GPU, so three passes take about 2.3 hours plus the model load.

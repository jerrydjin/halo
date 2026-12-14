# Prepared (NOT applied) eval_command change: FULL@2048

`competition/submission.yaml` is unchanged. The manifest `eval_command` inlines `any_commit.sh` and ends `... eval --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --repeats 3 --seed 0 --out /tmp/halo-interp-eval`;
`eval` execs `competition/interp_env/eval_interp.py "$@"`, whose `--cap` defaults to 512 and `--deadline-s` to 0 (none). All other protocol values already equal the defaults used in the run above.

Change to point at FULL@2048: append `--cap 2048` to that trailing argument list (the base64 payload is untouched):

    - ... eval --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --repeats 3 --seed 0 --out /tmp/halo-interp-eval
    + ... eval --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --repeats 3 --seed 0 --cap 2048 --out /tmp/halo-interp-eval

Also then update `result.baseline/.value`, `conditions`, `eval_data`, `limitations` to the FULL@2048 numbers (RESULT_FULL_2048.md: 1/30 vs 1/30 success, 27/30 vs 27/30 finish), instead of the L3 screen figures.
Cost of that command for judges is about 3 x 966 s of H200 (~$4.3) at this cap. Do not commit the switch until FULL@2048 vs L3@2048 is decided.
Check with: `python3 competition/interp_env/eval_interp.py --adapter /x --cap 2048 --repeats 3 --seed 0 --dry-run` (prints protocol.max_new_tokens_per_turn 2048).

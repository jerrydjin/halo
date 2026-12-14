# Cloud spec: wire arm `grpo_r2` (training) and kind `dev60r2` (eval) — no secrets, no Modal calls, no spend

Repo dir: `round2/pivot/forced_stop_train/`. Everything must be tested by pytest/CPU only (no `modal` invocations). Edit ONLY the files named below.

## 1. Training arm `grpo_r2` (mirror of arm `ansstop50`, which already exists)
Data: `data/r2_groups.jsonl` (already present; sha256 `be39c6c93b9ae2cf50fcf3397c2311b0d6812784e9f0a373a30d5e9bcf0615e1`, 471 rows, pre-rendered str rows). Config: `configs/fs-grpo-r2-from-ckpt50.yaml` (already present, do not edit).
- `modal_preflight_train.py`: add `"grpo_r2": "fs-grpo-r2-from-ckpt50.yaml"` to `ARMS`; add `"grpo_r2"` to `INIT_ARMS`; add dataset key `"r2"` to `EXPECT` (sha above, 471), `DATA_LOCAL` (`data/r2_groups.jsonl`) and `DATA_IMG` (`/workspace/fs_data/r2_groups.jsonl`); `dkey("grpo_r2") == "r2"`. Deadline/timeout: same as arm grpo50 (`T_FN, DL = 980, 968`; the `main` entrypoint assertion `dl_env == want` must accept 968 for key `r2`). The checkpoint dir is already `/mnt/halo/checkpoints/interp-pivot-fs-{arm}-lora` = `...fs-grpo_r2-lora`, which equals `GRPOR2` in `modal_fs_eval.py` — keep that.
- `run_tiny_fs_grpo.py`: add `grpo_r2` to the cfg_name dict, the INIT-arm tuples (lines ~64, ~94) and the argparse `choices`, exactly like `ansstop50`.
- `test_fs_train.py`: update the `set(M.ARMS) == {...}` assertion to include `grpo_r2`; add tests: (a) `dkey("grpo_r2")=="r2"` and EXPECT/DATA_LOCAL/DATA_IMG have key `r2`; (b) the local dataset sha/rows equal EXPECT["r2"]; (c) the config for the arm parses and its `init_adapter` equals `GRPO50_ADAPTER`; (d) every existing test still passes.
## 2. Eval kind `dev60r2` in `modal_fs_eval.py`
Same as kind `dev60` (same timeout 2190, deadline 2178, cap 3.24, EXPECT_CHUNKS 2, same remote function pattern and seeds 20000-20059, effort 0.1, T=1.0, 2048 cap), but arms `[("ckpt50", CKPT50), ("grpo_r2", resolve_last_checkpoint(GRPOR2))]`. Do NOT change the behaviour of the existing kinds `dev60`/`dev3`. Add whatever small entries the dispatch needs (`remote_dev60r2` etc.) and a test in `test_fs_eval.py` that `kind_arms("dev60r2")` names those two arms with `GRPOR2` and that the kinds table has the same timeout/deadline/cap as dev60.
## 3. Out of scope
Do not edit run_fs.sh (the caller adds stages), the configs, build scripts, or anything under grpo_r2/. Run the full test suites `test_fs_train.py` and `test_fs_eval.py` (and any other test in this dir that passed before) and report the counts.

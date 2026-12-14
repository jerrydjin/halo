SUPERSEDED by PIVOT_PREREG_AMENDMENT_S2_E0_20261205T210716Z.md (Jerry approved Train + L3 test, cap $3.64 at 20:56 UTC). Do not use these flags or the 1800/1780 literals.

# Pivot preregistration amendment 3: S2 literals — PENDING APPROVAL (written 2026-12-05T21:03:15Z)

**Status: NOT APPROVED. Do not launch S2.** Jerry has been asked for a $2.70 cap; until he answers, these literals are staged only. `TRAIN_LAUNCH_APPROVED = False` in `modal_pivot_train.py` and `TRAIN_LAUNCH_APPROVED=0` in `run_pivot.sh`: `--launch train` is refused (exit 5) and the local entrypoint will not spawn. Dry-run and (once Modal is allowed again) `--preflight-only` still run. Flip both flags to 1/True only after approval, then re-run the train CPU preflight before any GPU spawn.

## Proposed literals (sized so worst case ≤ $2.70)
| item | current-before-this-amendment | pending |
|---|---|---|
| function timeout | 2,400 s | **1,800 s** (decorator literal, `T_FN`, `run_train` arg) |
| in-container deadline | 2,380 s | **1,780 s** |
| watchdog | 2,392 s | **1,792 s** (deadline + 12) |
| launcher overhead | 100 s (already from S1 amendment) | 100 s |
| worst case billed | (2,400+100)×0.001414 = $3.535 | **(min(1,800, 1,792)+100)×0.001414 = $2.6753** ≤ cap $2.70 |
| `scaledown_window` | 10 s (already set after S0) | 10 s |
Expected from the S1 token count: 426 rows, 899,485 tokens/epoch × 3 = 2.70M tokens, ≈45 steps × 23.8 s (R1 3.99e-4 s/token, accum-8 still unmeasured) + 28 s ≈ 1,105 s = **$1.56**. Gate-limit worst (36 s/step) ≈ $2.33. The fail-fast gate still aborts after 3 steps if >36 s/step, >64 GiB, or loss rising.

## Also in this commit (infra only; no sampling/filter/scoring change)
S1 post-filter crash: `contamination_check` imported `pivot_seeds` → `interp_splits`, and then opened `ladder/items.json`. Neither was in the vLLM image (`scripts/` was not mounted; ladder `ignore` dropped `*.json`). Fix: vendor `round2/pivot/deps/interp_splits.py` and `deps/items.json` (byte-identical to the canonical staging copies; tested) and add them as `/code/scripts/interp_splits.py` and `/code/ladder/items.json`; `/code/scripts` is on PATHS. A static import-closure auditor (`import_closure.py`) plus tests would have caught both holes; it is now run in the CPU preflight and in `test_import_closure.py`.

Preflight gap: the vLLM preflight always ran the **probe** body, which never calls `contamination_check`. It now runs the twin for the requested stage. The **sample** twin writes a probe tree, then runs the sample body so preseed, `full_gate_from` and `contamination_check` all execute. Train preflight runs the real `run_train` refusals + a fake command + gate-abort rc 2. Eval preflight runs the real L3 score/pair path with a fake generate, and the eval image now also includes `pivot_modal_lib.py` and `import_closure.py` (they were missing, so an eval preflight would have failed on import).

No Modal run of any kind was made for this amendment (no GPU, no CPU preflight, no billing).

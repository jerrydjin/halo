# Pivot preregistration amendment 3: S2 SFT + E0 L3 screen — APPROVED (written 2026-12-05T21:07:16Z, BEFORE launch)

Authority: Jerry, "Train + L3 test, cap $3.64" (20:56 UTC 5 Dec, verified in Andrej's transcript). Scope: **S2 SFT, then E0 only if SFT completes and the health gate passes.** Combined hard cap **$3.64** across S2, E0 and their CPU preflights (separate from S0/S1 spend). E1, E2, E3 and any 3-seed eval are **not** approved.

This supersedes `PIVOT_PREREG_AMENDMENT_S2_PENDING_20261205T210315Z.md` (which staged the same idea without approval and without E0).

## Literals
| item | value | worst-case billed (OVH 100 s, rate $0.001414/s) |
|---|---|---|
| S2 function timeout / deadline / watchdog | **1,720 / 1,708 / 1,720 s** | **$2.5735** (shaved ~80 s from the previously proposed 1,800/1,780 so that S2+E0 fit the combined cap; expected ≈1,105 s / $1.56 from the S1 token count) |
| E0 function timeout / deadline / watchdog | **640 / 620 / 632 s** (unchanged) | **$1.0350** |
| `scaledown_window` | 10 s on train and eval images | already on train; added on eval |
| S2 + E0 GPU worst | | **$3.6085** |
| plus CPU preflights (budget) | two preflights, ≲ $0.01 each | ≲ $0.02 |
| **combined worst** | | **$3.6285 ≤ $3.64** |
Launcher check: each `--launch` is refused if that stage's worst + `PIVOT_SPENT_USD` exceeds the cap passed in. S2 is launched with cap $2.70 and spent = preflight cost; E0 (only after a passing S2) with cap $3.64 and spent = preflights + actual S2. `TRAIN_LAUNCH_APPROVED=1` (default; set to 0 to re-lock).

## Train data (frozen)
`/mnt/halo/pivot/sample/filtered/sft_pivot.jsonl`, 426 rows, sha256 `4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315`. The one L2-mid row with 8-gram overlap 0.567 vs an eval prompt (disclosed in S1_REPORT.md; chance overlap, circuit params differ) is **kept**. Filter, scoring and sampling parameters are unchanged.

## S2 health gate (unchanged; `configs/sft_health_gate_pivot.yaml`)
After 3 steps: step time ≤36 s, peak memory ≤64 GiB, loss finite and falling (`max_loss_increase: 0.0`). Failure → rc 2, `modal app stop --yes`, **no E0**, no retry.

## E0 metric (frozen in the original prereg §6 stop rule 2; not changed after seeing data)
Adapter-only, **greedy** (T=0.0), L3-full, held-out seeds 20000–20029, 2048/turn, stop_frac OFF, effort 0.1. Compared with the **existing** greedy base ladder row (LADDER2048_TABLE: finished **11/30**, success **8/30**, acc\|fin 8/11, median finished tokens 1,565). Screen: adapter greedy finished **≥16/30** (+15 pp over 11/30). Report finish rate, success (finished ∧ scorer-correct), accuracy-given-finished, median length, and Wilson CIs for both arms. E0 does **not** re-run the base model (that is the preregistered cheap screen). E1 (3 seeds, T=1.0, base vs adapter in one load) is not approved.

## Infra fixes in this commit (no scoring/filter change)
* vLLM image now includes `interp_splits` and `ladder/items.json` (vendored at `round2/pivot/deps/`, byte-identical to the canonical copies; the S1 post-filter crash was `ModuleNotFoundError: interp_splits`, and `items.json` would have been the next hole because ladder's `ignore` drops `*.json`).
* CPU preflight of each stage runs **that stage's** real post-processing path (sample: preseed + `full_gate_from` + `contamination_check`; train: refusals + fake command + gate-abort rc 2; eval: real L3 score/pair with a fake generate). The previous probe-only twin would not have caught the S1 crash.
* Static import-closure auditor (`import_closure.py`) checks every first-party import and required data file against each image's `add_local_*` and PATHS; it is invoked inside the preflight and tested by `test_import_closure.py`. The eval image now also includes `pivot_modal_lib.py` and `import_closure.py`.

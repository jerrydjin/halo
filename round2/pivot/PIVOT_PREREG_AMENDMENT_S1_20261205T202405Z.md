# Pivot preregistration amendment 2: S1 sampling (written 2026-12-05T20:24:05Z, BEFORE the S1 launch)
Authority: Jerry, "Yes, go, cap $4.40" (20:20 UTC 5 Dec, verified by Andrej). Scope: **S1 sampling only**. SFT, evals, repeats stay NOT approved. The S1 cap is separate from S0's $0.448 spent.
Basis: S0 probe verdict GO (S0_REPORT.md, commit a9b690f5): ready 135 s, 3,693 tok/s, informative item yield 33.3% (Wilson 20.2–49.7%), median accepted 1,560.

## Changes to the frozen S1 wrapper (infra only; nothing about sampling parameters, pools, scoring or the filter changes)
| item | before | now |
|---|---|---|
| S1 function timeout / in-container deadline | 8,400 s / 8,380 s | **3,005 s / 2,993 s** (watchdog 3,005 s) |
| launcher worst-case overhead | 25 s | **100 s** (S0 billed ~90 s beyond the function wall) |
| S1 worst case billed | $11.91 | **(3,005 + 100) × 0.001414 = $4.3905** ≤ cap $4.40 (launcher also adds $0.005 for the S1 preflight) |
| `scaledown_window` (all functions of modal_pivot_vllm.py incl. preflight) | default (60 s) | **10 s** |
Why 3,005 s: S1 needs ≈1,720 s at the S0 point yield and ≈2,680 s at the Wilson-low yield with no FULL credit; 3,005 s covers that. The stage also stops itself at 300 counted accepted traces (adaptive) or the 2,400-item pool, whichever comes first, and the in-container deadline stops sampling at launch+2,951 s (deadline − 12 − 30).
Cost guard: local watchdog `modal app stop --yes` at spawn + 3,005 s; I also poll during the run and stop the app early if the projection passes $4.40.

## Unchanged and frozen (sha256 prefix)
pivot_filter.py c52ae54bc01324d7 (acceptance: finished, non-empty answer, frozen scorer ok, NOT second pass, shortest per item; L2 counted ≤60; FULL: success + all turns finished + no second pass), pivot_items.py 203e9f5748d4fef7, pivot_sample.py 7eecdd2e6144a83a, pivot_seeds.json dfd32bf8c207ec31, ladder_score.py 6d80e7aaab0072ab, second_pass.py 3a550ab7ee89e16a, r2_second_pass.py c4368385788d14ca. Sampling: T=0.7, top_p 1.0, max_tokens 2048, k=4, vLLM revision as S0. Not changed mid-run.
Pools: MAIN ladder items seeds 300200–302599 (≤2,400 items), MAIN_FULL targets 311000–311059 (60, only because probe P6 = include). S0 seeds (300000–300039, 310000–310003) are NOT reused for sampling; the 19 counted S0 accepted traces are carried in as declared in the original prereg §0 (counts toward the 300). Disjointness proof: SEED_DISJOINT_PROOF.txt (no overlap with FROZEN 7700–7735, HELDOUT/LADDER 20000–20099, R1 train, pilot 200000–200799, seed files, nor exact/structural target hashes).
Stop rules: stop at ≥300 counted accepted (STOP_RULE_OK marker) or deadline/pool end; STOP_RULE_1_NOT_MET ⇒ no training. If median accepted informative length > 1,700 ⇒ flagged in S1_REPORT.md (S0: 1,560).

## New post-run checks (script s1_checks.py, tested by test_s1_checks.py)
Leak: exact sha256 of every user message vs 1,162 eval prompts (ladder items, ladder-rung prompts for all FROZEN+HELDOUT seeds at every tier, first FULL-task prompt of every eval target); exact and structural hash of each row's target vs every FROZEN+HELDOUT target; per-prompt 8-gram overlap with the best single eval prompt (≥0.5 = near-duplicate = fail; boilerplate lines removed). The FULL-task first prompt is a target-independent template (identical text across targets by design; reported separately, not a leak).
Split: every row seed ≥300000, inside the preregistered pools, and in no known project seed set (FROZEN, HELDOUT, LADDER, R1 train, pilot, seed files).
Dataset sha256 recorded from the file on the volume (/mnt/halo/pivot/sample/filtered/sft_pivot.jsonl) and re-hashed after download.

## CPU preflight (standing rule)
S1 spec preflight (same image, same function spec minus GPU, `run_pivot.sh sample 4.40 --preflight-only`) must pass before `--launch`; failure ⇒ stop, no GPU. Result appended to S1_REPORT.md.

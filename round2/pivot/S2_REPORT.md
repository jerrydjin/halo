# S2 SFT report (Sat 5 Dec 2026, 21:07–21:12 GMT)

**Outcome: FAILED before any optimizer step. No loss curve, no adapter, health-gate thresholds were never evaluated.** E0 was not started (approval: only if SFT completes and the gate passes). No retry.

Authority: Jerry, "Train + L3 test, cap $3.64" (20:56 UTC). Combined cap $3.64 for S2 + E0 + their preflights. Amendment committed **before** launch: `e32ea7ef` (`PIVOT_PREREG_AMENDMENT_S2_E0_20261205T210716Z.md`). Dataset: 426-row `sft_pivot.jsonl`, sha256 `4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315` (the disclosed 0.567 L2-mid row was kept). The container confirmed `rows: 426`.

## What ran
1. Local work (import-closure audit, per-stage preflight twins, S1 image hole `interp_splits` + `ladder/items.json`, S2 literals 1,720/1,708 so S2 worst $2.5735 + E0 worst $1.0350 + preflights ≲$0.02 = $3.6285 ≤ $3.64). Tests: `test_import_closure` 8/8, `test_preflight` 7/7, `test_launcher` 13/13 + table match, and the four older suites, all pass.
2. CPU preflights on Modal (both passed, no GPU):
   * train `ap-XbQdQuoBPPJag85TeObZ3D`: Python 3.12.3, torch 2.11.0+cu130, transformers 5.24.1, peft 0.22.0, import closure ok, `run_train` refusals + fake command + gate-abort rc 2 all ok, volume mounted, deadline 1,708 matches. **$0.00070**.
   * E0 `ap-yMd69NE2X6UsnsUJ6FBrKj`: same stack, import closure of the eval body (including `run_eval`, `regress`) ok, L3 score/pair twin ok, required files present. **$0.00090**.
3. S2 GPU launch 21:10:27 GMT, app `ap-cGmkRZhA2IKC8xqWBZzVoZ`, dry run was train-only. Health gate config loaded at +10 s (`check_after_steps=3, max_seconds_per_step=36.0, max_peak_mem_gib=64.0, max_loss_increase=0.0`). Trainer printed `0/42` steps (42 ≈ the 45 we priced) and crashed at +72 s, **before step 1**.

## Failure
`AttributeError: 'HealthGateCallback' object has no attribute 'on_train_begin'. Did you mean: 'on_step_begin'?`

`transformers.trainer.Trainer` 5.24.1 (the hopper-1.3.0 image) calls `callback_handler.on_train_begin` at the start of `_inner_training_loop`. `HealthGateCallback` (`competition/interp_env/sft_health_gate.py`) is duck-typed: it implements `on_step_begin`, `on_step_end`, `on_log` and explicitly does **not** subclass `transformers.TrainerCallback` (comment in the file). That used to be enough; this Trainer does `getattr(callback, event)(...)` with no default, so a missing `on_train_begin` is fatal. No step ran, so the 3-step health checks (loss finite and falling, ≤36 s/step, ≤64 GiB) never executed. `sft_rc=1`, verdict `FAILED`, `adapter: null`, `loss_lines: []`, wall 73.9 s, function 84.5 s since launch (boot 9.9 s). The CPU preflight did not catch this: its twin uses a fake command, not the real Trainer + callback.

I did **not** patch or relaunch. The app had already stopped itself (function exit); `modal app stop --yes` confirmed **stopped, 0 tasks**. E0 was not started.

## Health-gate numbers and loss curve
| item | value |
|---|---|
| steps completed | **0 / 42** |
| loss curve | **empty** (no `'loss'` log line) |
| s/step, peak mem, loss falling | **not measured** (crash before `on_train_begin` returned) |
| gate config as loaded | 3 steps, 36 s, 64 GiB, max_loss_increase 0.0 |

## E0
Not run. There is no adapter, so there are no adapter finish/success/length numbers to compare with the frozen greedy base L3-full row (11/30 finished, 8/30 success, median finished 1,565 tokens). The screen (adapter greedy finished ≥16/30) was not evaluated.

## Spend (Modal billing, hour 21:00 GMT, **provisional** until the hour closes)
| app | what | cost |
|---|---|---|
| `ap-XbQdQuoBPPJag85TeObZ3D` | train CPU preflight (pass) | $0.00070 |
| `ap-yMd69NE2X6UsnsUJ6FBrKj` | E0 CPU preflight (pass) | $0.00090 |
| `ap-cGmkRZhA2IKC8xqWBZzVoZ` | **S2 GPU** (H200 $0.08871 ≈ 64 s; CPU $0.00104; mem $0.00017) | **$0.08993** |
| **This scope** | S2 + both preflights | **$0.0915 of $3.64 (2.5%)** |

No E0 GPU spend. The leftover ~$3.55 of this cap is unused. Whole pivot to date ≈ $2.38 (S0+S1+this), unrelated to the $3.64 cap.

## E1 recommendation
**No-go.** E1 is not approved, and the E0 screen was never run. A passing E0 (adapter greedy L3-full finished ≥16/30 vs the existing 11/30 base row) is the preregistered gate to E1. Price, unchanged in substance from the prereg (OVH now 100 s): expected **$3.67–3.78** (6 L3 chunks × 419.9 s + load + overhead), hard cap at the frozen 3,000 s timeout **$4.38** ((3,000+100)×0.001414). That cap is larger than the unused remainder of this $3.64 envelope; E1 would need its own approval and cap.

A later S2 retry would need a one-line callback fix (`on_train_begin` no-op, or subclass `TrainerCallback`) and a new approval; it is not done here.

## Files
`proof/real/pivot/s2_train/train/{result.json,sft_stdout.txt}`; preflight reports under `s0_logs/`; this report `round2/pivot/S2_REPORT.md`.

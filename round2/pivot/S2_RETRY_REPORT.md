# S2 SFT retry report (Sat 5 Dec 2026, 21:13–21:37 GMT / Europe/London)

**Outcome: SFT ran three optimizer steps, then the preregistered health gate aborted (rc 2). Peak memory 84.22 GiB exceeded the 64 GiB cap.** Loss was falling and step time was under the 36 s cap. **No adapter was saved.** E0 was not started (approval: only if SFT completes and the gate passes). No further retry: this failure is after step 1, which the standing rule does not allow us to rerun.

Authority: Jerry, 21:13 UTC, "Yes, plus the standing retry rule". Remaining envelope after attempt 1 was ~$3.55 of the $3.64 combined cap. Amendment 4 committed **before** launch: `b9223d31` (`PIVOT_PREREG_AMENDMENT_S2_E0_RETRY_20261205T212423Z.md`). S2 literals 1,656 / 1,644 / 1,656 s (worst $2.4830). Dataset unchanged: 426-row `sft_pivot.jsonl`, sha256 `4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315` (container confirmed `rows: 426`).

## What ran
1. `HealthGateCallback` now subclasses `transformers.TrainerCallback` (the attempt-1 crash was a missing `on_train_begin` on transformers 5.24.1). Audit of the S2/E0 path: that was the only duck-typed object passed into `Trainer`. Gate thresholds unchanged (`configs/sft_health_gate_pivot.yaml`: 3 steps, 36 s, 64 GiB, `max_loss_increase: 0.0`).
2. CPU preflights were upgraded to the real code path (tiny randomly-initialised `Inkling2LoopForCausalLM`, Mini chat template, LoRA, real `Trainer` + `HealthGateCallback`, gate-abort rc 2; E0: tiny model + adapter, frozen scorer on 2 L3-full items). Local tests passed (`test_real_preflight`, `test_preflight`, `test_import_closure`, `test_launcher`).
3. Modal CPU preflights (no GPU):
   * Train `ap-VEnF862qppicKWUdfH83XE`: real Trainer 3-step path passed (loss logged, `on_train_begin` fired, adapter reloaded, injected gate abort rc 2). **$0.00098**.
   * E0 `ap-Rt1r9OR3R20RWTmjMyIeE4` and `ap-ARGqh1XxNxKgqsc2KJnM2x` failed because the hopper image's `causal_conv1d` CUDA extension rejects CPU tensors (`x.is_cuda()`). Follow-up commits `592adcd2` and `f4688384` tombstone that package in the CPU preflight and decode via the same `use_cache=False` forward the train preflight already used.
   * Train rerun `ap-Zv14Vytp266zGXHIup7qrF` passed. **$0.00066**.
   * E0 rerun `ap-ii6I7wzUh6UsvzGFSrhYrZ` passed (2 L3 items scored). **$0.00060**.
4. S2 GPU launch 21:31:04 GMT, app `ap-Y6qWb0iiFrzhjGTadj2n9x`, after both preflights passed. The callback fix worked: training entered `_inner_training_loop`, logged three steps, and the gate ran.

## Health-gate numbers and loss curve
| item | value |
|---|---|
| steps completed | **3 / 42** |
| loss | **0.2759 → 0.2714 → 0.2396** (finite and falling) |
| s/step (mean of steps 2–3; step 1 is warmup) | **23.94** (≤ 36) |
| peak memory | **84.22 GiB** (> 64.0) |
| gate config as loaded | 3 steps, 36 s, 64 GiB, max_loss_increase 0.0 |
| `sft_rc` / verdict | **2 / `GATE_ABORT_rc2`** |
| adapter | **null** |
| wall / since launch / boot | 160.8 s / 171.3 s / 9.8 s |

Trainer progress: step 1 took 49.4 s (compile / cache warmup), steps 2 and 3 about 24 s. Halo parameter stats just before step 1: **49.16 GB** of bf16 weights (26.39B params, 7.72M trainable / 0.03%). Activations on this packed batch then pushed peak allocated memory to 84.22 GiB. The 64 GiB cap is 1.25× the Round-1 50.9 GiB figure; it left only ~15 GiB of headroom over weights, which this Mini + LoRA + packing does not fit.

`modal_app_stop` inside the gate printed `stopped: False, reason: no Modal app id in the environment` (the function already exits with rc 2). The app is stopped (0 tasks).

## E0
Not run. There is no adapter, so there are no adapter finish/success/length numbers or Wilson CIs to compare with the frozen greedy base L3-full row (finished **11/30**, success **8/30**, acc|fin 8/11, median finished tokens 1,565). The screen (adapter greedy finished ≥16/30) was not evaluated.

## Spend (Modal billing report, hour 21:00 GMT, **provisional** until the hour closes)

Read at 21:38 GMT with `modal billing report --for today -r h --show-resources --json`. Attempt-1 GPU (`ap-cGmkRZhA2IKC8xqWBZzVoZ`) now shows **$0.12855**, not the $0.08993 written in `S2_REPORT.md` while that hour was still filling in.

| app | what | cost |
|---|---|---|
| `ap-XbQdQuoBPPJag85TeObZ3D` | attempt-1 train CPU preflight | $0.00070 |
| `ap-yMd69NE2X6UsnsUJ6FBrKj` | attempt-1 E0 CPU preflight | $0.00090 |
| `ap-cGmkRZhA2IKC8xqWBZzVoZ` | attempt-1 S2 GPU (crash before step 1) | $0.12855 |
| `ap-VEnF862qppicKWUdfH83XE` | retry train CPU preflight 1 (pass) | $0.00098 |
| `ap-Rt1r9OR3R20RWTmjMyIeE4` | retry E0 CPU preflight (CUDA conv fail) | $0.00054 |
| `ap-ARGqh1XxNxKgqsc2KJnM2x` | retry E0 CPU preflight (still CUDA conv) | $0.00047 |
| `ap-Zv14Vytp266zGXHIup7qrF` | retry train CPU preflight 2 (pass) | $0.00066 |
| `ap-ii6I7wzUh6UsvzGFSrhYrZ` | retry E0 CPU preflight (pass) | $0.00060 |
| `ap-Y6qWb0iiFrzhjGTadj2n9x` | **S2 retry GPU** (H200 $0.24194; CPU $0.00258; mem $0.00079) | **$0.24531** |
| **This scope (attempt 1 + retry)** | S2 + all preflights; no E0 GPU | **$0.37872 of $3.64 (10.4%)** |

This retry alone is $0.24856. Leftover of the $3.64 cap ≈ $3.26 (provisional).

## Commits
* `b9223d31` — amendment 4 (approved), callback subclass, real-path preflights, S2 literals 1656/1644. No launch.
* `592adcd2` — E0 preflight `use_cache=False` (insufficient on hopper CPU).
* `f4688384` — CPU preflights tombstone CUDA `causal_conv1d` and decode via the Trainer-style forward.

## E1 recommendation
**No-go.** E1 is not approved, and the preregistered E0 screen was never run. E1 price is unchanged: expected **$3.67–3.78** (6 L3 chunks × 419.9 s + load + overhead), hard cap at the frozen 3,000 s timeout **$4.38** ((3,000+100)×0.001414). That is larger than a leftover of this envelope would cover anyway; E1 would need its own approval and cap.

A later S2 attempt would also need a new approval. The standing retry rule is used up (this run got past step 1). The callback bug is fixed. The blocking issue is the **64 GiB memory gate vs 84.22 GiB observed**. Options, for a future approval only, not done here: (a) keep the 64 GiB cap and cut memory (activation checkpointing, smaller pack / microbatch), or (b) raise `max_peak_mem_gib` with a written amendment (64 was 1.25× Round 1, not a measurement of this Mini packed SFT). Changing the gate or the recipe after seeing these three steps is a new decision, not something this retry can do.

## Files
`proof/real/pivot/s2_train_retry/train/{result.json,sft_stdout.txt}`; this report `round2/pivot/S2_RETRY_REPORT.md`. Attempt-1 remains in `S2_REPORT.md` and `proof/real/pivot/s2_train/`.

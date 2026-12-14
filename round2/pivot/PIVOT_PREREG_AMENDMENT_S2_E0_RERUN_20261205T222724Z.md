# Pivot preregistration amendment 5: S2 rerun with 120 GiB memory gate, then E0 — APPROVED (written 20261205T222724Z, BEFORE launch)

Authority: Jerry, 21:38 UTC 5 Dec, card "Yes, rerun within the envelope": "yes, rerun S2 with a 120 GiB memory gate, then E0, within the remaining $3.64 envelope" (verified in Andrej's transcript). Scope: **S2 SFT, then E0 only if SFT completes and the health gate passes.** E1, E2, E3, the Mistral probe, Baseten and any push are **not** approved.

## Why
The S2 retry (app ap-Y6qWb0iiFrzhjGTadj2n9x, amendment 4) ran 3 steps (loss 0.2759 → 0.2714 → 0.2396, 23.94 s/step) and aborted rc 2 on **peak memory 84.22 GiB > 64.0 GiB**. The 64 GiB cap was 1.25× Round 1's 50.9 GiB, not a measurement of this packed Mini SFT. Loss and step time passed.

## The only changes (everything else frozen)
| item | before | after |
|---|---|---|
| `max_peak_mem_gib` (configs/sft_health_gate_pivot.yaml) | 64.0 | **120.0** |
| S2 function timeout / deadline / watchdog | 1,656 / 1,644 / 1,656 s | **1,440 / 1,428 / 1,440 s** |
Unchanged: `check_after_steps: 3`, `max_seconds_per_step: 36.0`, `max_loss_increase: 0.0` (loss finite and falling), the 426-row train data (sha256 4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315), LoRA recipe, E0 literals (640 / 620 / 632 s).

## Budget (provisional billing read 22:25 GMT)
Envelope $3.64; spent so far $0.37872 (9 apps, 21:00 GMT hour) → **$3.26128 remaining**.
| item | worst-case billed (OVH 100 s, $0.001414/s) |
|---|---|
| S2 GPU (1,440 s) | **$2.1776** |
| E0 GPU (640 s) | **$1.0350** |
| CPU preflights (train + E0 re-run, budget) | ≲ $0.010 |
| **Worst case, whole scope** | **$3.2226 ≤ $3.26128** (margin $0.039) |
Expected S2: ~42 steps (step 1 ≈ 49 s, then ≈ 24 s) + ~80 s load ≈ 1,150–1,200 s ≈ $1.8. Launcher: S2 launched with cap $2.22 and `PIVOT_SPENT_USD` = this run's S2 preflight; E0 (only after a passing S2) with cap $3.64 and spent = $0.37872 + preflights + actual S2. If projected spend would exceed the envelope: stop.

## Rules for this run
* S2 gate (after step 3): step time ≤ 36 s, peak memory ≤ 120 GiB, loss finite and falling. **If the gate fails, or anything fails after step 1: stop and report. No retry.** The standing one-retry rule covers only an infra crash before step 1.
* If SFT completes and passes: record the adapter sha256 (files fetched from volume `halo-runs`, `checkpoints/interp-pivot-mini-lora`), then run E0 exactly as preregistered (amendment 3/4: adapter-only greedy T=0, L3-full, seeds 20000–20029, 2048 cap, stop_frac OFF, effort 0.1; compared with the existing greedy base ladder row finished 11/30, success 8/30; screen finished ≥ 16/30). The user also asked for "base vs adapter" numbers: the base arm is that **existing** frozen row (no base re-run is approved or priced here). Finish rate, success, accuracy-given-finished, median length, Wilson CIs for both.
* Part B (E1/E2 prep) is local only, zero Modal spend, marked pending approval; nothing there is launched.

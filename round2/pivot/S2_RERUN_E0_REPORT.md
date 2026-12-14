# S2 rerun (amendment 5) and E0, report. 2026-12-05 (Europe/London = UTC)

## S2 (app ap-Us9bYWV57S8nbh4FiLsIjT), gate PASSED, verdict TRAINED
Only change vs the aborted attempt: memory gate 64 -> 120 GiB; timeout 1440/1428.
Gate: `PASS n_steps=3 losses=[0.2759,0.2714,0.2396] s_per_step=24.03 peak_mem_gib=84.22` (limits: 36 s, 120 GiB, loss non-increasing).
42 steps, 3 epochs, 426 rows, 1,188,774 unmasked output tokens, train_runtime 1032 s (24.6 s/it), train_loss 0.2566, rc 0.
Loss per step: 0.2759 0.2714 0.2396 0.2694 0.2633 0.2552 0.274 0.2598 0.2599 0.2515 0.2677 0.2773 0.2511 0.2806 0.2758 0.269 0.2383 0.2506 0.2477 0.2593 0.3077 0.2564 0.217 0.2445 0.2628 0.2429 0.2349 0.2473 0.2565 0.2441 0.2438 0.2507 0.2459 0.2407 0.2613 0.2415 0.2122 0.293 0.2707 0.273 0.2522 0.2413
(flat ~0.27 -> ~0.24; modest drop, no divergence).
Adapter: volume halo-runs checkpoints/interp-pivot-mini-lora/checkpoint-42, adapter_model.safetensors sha256 a06010c3c865d2ca53cbb5d1c58e26fccd8bc17ab38e85e088ee69e48cda11d6.

## E0 (app ap-cjqit7DgUyY11eb0qIjFJp), as preregistered
Adapter-only greedy T=0, L3-full, held-out seeds 20000-20029, 2048 cap, effort 0.1. Completed in 544 s (deadline 620), one chunk 497.7 s.
| arm | finished | finish rate (Wilson 95%) | success | success rate (Wilson 95%) | acc given finished | median finished tokens |
| base (frozen greedy row) | 11/30 | 0.367 (0.219-0.545) | 8/30 | 0.267 (0.142-0.444) | 8/11 = 0.727 (0.434-0.903) | 1565 |
| adapter | 10/30 | 0.333 (0.192-0.512) | 6/30 | 0.200 (0.095-0.373) | 6/10 = 0.600 (0.313-0.832) | 1774 |
Screen (adapter finished >= 16/30): **FAILED** (10/30). Adapter did not shift finishing; point estimates are slightly below base, CIs overlap fully. No evidence of any effect.

## Spend (Modal billing, provisional, read 23:01 UTC)
S2 ap-Us9bYWV57S8nbh4FiLsIjT $1.59523; S2 preflight ap-cSser9hJnghSydXJXY75K3 $0.00082;
E0 ap-cjqit7DgUyY11eb0qIjFJp $0.77555 (H200 0.76603, CPU 0.00750, mem 0.00203); E0 preflight ap-wxqnBtTIdY7iUMg6WLblqK $0.00048.
Earlier scope apps: ap-XbQdQuoBPPJag85TeObZ3D 0.0007, ap-yMd69NE2X6UsnsUJ6FBrKj 0.0009, ap-cGmkRZhA2IKC8xqWBZzVoZ 0.12855, ap-VEnF862qppicKWUdfH83XE 0.00098, ap-Rt1r9OR3R20RWTmjMyIeE4 0.00054, ap-ARGqh1XxNxKgqsc2KJnM2x 0.00047, ap-Zv14Vytp266zGXHIup7qrF 0.00066, ap-ii6I7wzUh6UsvzGFSrhYrZ 0.0006, ap-Y6qWb0iiFrzhjGTadj2n9x 0.24531.
Scope total ~ $2.75 of $3.64; ~ $0.89 remains. E1/E2 are not launched and do not fit in the remainder.
Raw result: S2_RERUN_E0_result.json.

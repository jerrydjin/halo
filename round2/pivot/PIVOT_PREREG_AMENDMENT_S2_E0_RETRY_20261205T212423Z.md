# Pivot preregistration amendment 4: S2 + E0 retry — APPROVED (written 20261205T212423Z, BEFORE launch)

Authority: Jerry, 21:13 UTC 5 Dec, card "Yes, plus the standing retry rule" (verified in Andrej's transcript). This is the **one** allowed fix-and-retry of S2, then E0, after the first S2 GPU run crashed with `AttributeError: HealthGateCallback has no attribute on_train_begin` **before any optimizer step**. Scope is unchanged: **S2 SFT, then E0 only if SFT completes and the health gate passes.** Combined cap remains **$3.64**; after attempt-1 spend **$0.0915**, the remaining envelope is **~$3.55**. E1, E2, E3, the Mistral probe and Baseten are **not** approved.

Standing rule (Jerry): one fix-and-retry per approved stage, within that stage's same cap, and **only** for an infra crash before any training step or sampling. A failure after step 1, a second retry, a new stage, or a cap change: stop and report.

This supersedes the S2 literals in `PIVOT_PREREG_AMENDMENT_S2_E0_20261205T210716Z.md`. Train data, the health-gate thresholds, and the E0 metric are **unchanged**.

## Literals (tightened so S2 + E0 + preflights fit the remaining $3.55)
| item | value | worst-case billed (OVH 100 s, rate $0.001414/s) |
|---|---|---|
| S2 function timeout / deadline / watchdog | **1,656 / 1,644 / 1,656 s** | **$2.4830** |
| E0 function timeout / deadline / watchdog | **640 / 620 / 632 s** (unchanged) | **$1.0350** |
| `scaledown_window` | 10 s | unchanged |
| S2 + E0 GPU worst | | **$3.5180** |
| plus CPU preflights (budget) | two upgraded preflights, ≲ $0.01 each | ≲ $0.02 |
| **combined worst this retry** | | **$3.5380 ≤ $3.54 of the remaining $3.55** |
| plus attempt-1 spend | $0.0915 | **$3.6295 ≤ $3.64 original cap** |

Launcher check: S2 is launched with cap **$2.53** and `PIVOT_SPENT_USD` = this retry's preflight cost; E0 (only after a passing S2) with cap **$3.55** and spent = this retry's preflights + actual S2. `TRAIN_LAUNCH_APPROVED=1`. The attempt-1 `SPAWNED_train` marker is renamed to `SPAWNED_train_attempt1` so the allowed retry can spawn; this is the last S2 spawn permitted under the standing rule.

## Train data (frozen, same as amendment 3)
`/mnt/halo/pivot/sample/filtered/sft_pivot.jsonl`, 426 rows, sha256 `4628b8562c034eee6cae9d9970b803c5b2628c6cea7c4e94adfab30397c9c315`. The one disclosed L2-mid 8-gram overlap row is kept. Filter, scoring and sampling parameters are unchanged.

## S2 health gate (thresholds unchanged; `configs/sft_health_gate_pivot.yaml`)
After 3 steps: step time ≤36 s, peak memory ≤64 GiB, loss finite and falling (`max_loss_increase: 0.0`). Failure → rc 2, `modal app stop --yes`, **no E0**. The callback is no longer duck-typed: `HealthGateCallback` **subclasses `transformers.TrainerCallback`**, so `on_train_begin` and the other default hooks exist. Gate behaviour (when it checks, what it checks, abort rc 2) is the same.

## E0 metric (frozen; not changed after seeing data)
Adapter-only, **greedy** (T=0.0), L3-full, held-out seeds 20000–20029, 2048/turn, stop_frac OFF, effort 0.1. Compared with the **existing** greedy base ladder row (finished **11/30**, success **8/30**, acc|fin 8/11, median finished tokens 1,565). Screen: adapter greedy finished **≥16/30**. Report finish rate, success, accuracy-given-finished, median length, and Wilson CIs for both arms. E0 does **not** re-run the base model.

## Infra fixes in this commit (no scoring/filter/metric change)
* `HealthGateCallback` subclasses `transformers.TrainerCallback`. Audit of the S2/E0 path: this was the only duck-typed object passed into `Trainer`. Halo SFT uses a real `peft.LoraConfig` / `get_peft_model`; the data collator is Halo's completion-only collator, not a Trainer callback. No other duck-typed Trainer/PEFT objects on this path.
* Train-stage CPU preflight now runs the **real** `transformers.Trainer` for 3 steps on a tiny randomly-initialised `Inkling2LoopForCausalLM` (same config family as Mini's text stack; text-only stand-in because the VLM wrapper is too large for a 3 GiB CPU preflight), the Mini chat template, LoRA on the same attention-linear suffixes as the pivot recipe (`language_model.layers` on Mini, `model.layers` on the text-only stand-in), and the real `HealthGateCallback`. It asserts loss is logged, `on_train_begin` / step / log hooks fire, the adapter reloads via `PeftModel`, and an injected failing gate returns **rc 2**.
* E0 CPU preflight loads that tiny model plus an adapter and runs the **frozen** ladder scorer on 2 real L3-full items.
* S2 literals tightened 1,720/1,708 → 1,656/1,644 so the retry worst case is ≤ $3.54 of the remaining $3.55.

# Preregistration: ckpt-40 against ckpt-50 (ckpt-30 dropped)

Written 2026-12-10 16:5x UK (Europe/London = UTC+0), **before any ckpt-40 output exists**. No ckpt-40 general or target result has been generated, scored or read. The git commit that first adds this file is the record. Nothing is launched by this task's phase 1.

## 1. Authority, scope, constraints

- Jerry, in his own words at 16:31 UK on 10 Dec 2026: "Yes, test ckpt-30/40 within the $110 cap." At 16:35 UK the decision was **option 1: ckpt-40 only, ckpt-30 dropped**. The read-only listing of the Modal volume and the data download of ckpt-40 were approved; no Modal function or compute was launched.
- `round2/COMPETITION_CONSTRAINTS.md` (official sources only): the competition does **not** fix the eval, the turn count or the token cap; the entrant's own `eval_command` does, and the judges run it on the base model and the entrant's model ("Your own numbers. Ours are the ones that count"). "Fresh items" and "a general check for regressions" are named in AGENTS.md:138. This test therefore only decides which of our two own adapters we would put forward; it changes no official number. Judged cap stays 2,048 new tokens per turn (our ex-ante choice, same file).
- HF Jobs only, private bucket `jerrydjin/halo-tl20-eval`, no Modal compute, no public-fork push, no submit.
- Money: cumulative cap $110 measured from baseline $156.6657; spent $77.4997 so $32.50 remains. Floor: HF balance $46.67, open caps counted. Balance checked before and after every job, every job has a timeout and runs detached. See `COST.md`.

## 2. ckpt-30 is missing (recorded, not evaluated)

The source run is the pivot offline GRPO run (`round2/pivot/configs/grpo-pivot-mini-lora.yaml`, Modal app ap-SxnXAV5D34gaskEeFlxUGR). It saved at steps 10, 20, 30, 40, 50 (`round2/pivot/grpo/run/grpo_stdout.txt`) with `save_steps: 10` and **`save_total_limit: 2`**, so the trainer rotated out everything but checkpoint-40 and checkpoint-50. The read-only listing of volume `halo-runs` (`checkpoints/interp-pivot-grpo-lora/`) at 16:3x UK shows only `checkpoint-40`, `checkpoint-50`, `log`. Nothing else on the box, in the bucket or on the HF account holds ckpt-30. Retraining to step 30 would not be the same artifact (bit-identity is not guaranteed) and is outside the approval. ckpt-30 is dropped; no claim about it is made.

## 3. The candidates (pinned)

| arm | adapter_model.safetensors sha256 | adapter_config.json sha256 | bucket path |
|---|---|---|---|
| ckpt-50 (current ship) | 11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598 | 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 | adapter/ckpt50 |
| ckpt-40 | cbba8c93e0d4c3d3d0c1592d1bef361057f6fa033432487a5e9e5320d52a19ea | 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 | adapter/ckpt40 |
| base | Inkling-2-Mini at the pinned revision (adapter disabled / released weights) | - | - |

Same config (r16, alpha 32, same targets, same base revision), same size, different weights. The job entries refuse to run unless these hashes match (`round2/hf_jobs/eff/adapter_select.sh`).

## 4. General check (regression)

- Same 624 items as the evidence add-on: ifeval 240, gsm8k 96, mmlu 192, tooluse 96; selection seed 20261210; TL-20 harness `general_check.py`; 48 rows per batch, batch seed 7000 + b, T=1.0, top_p 1.0, effort 0.1, 2,048 new tokens. The dry run shows items.json and plan.json byte-identical to the add-on's, so ckpt-40 pairs item by item with the stored base and ckpt-50 outputs.
- ckpt-40 runs **adapter arm only** (`--arms adapter`) in two jobs: A (ifeval+gsm8k) and B (mmlu+tooluse). **Base and ckpt-50 are not recomputed**; their stored outputs are `round2/hf_jobs/eff/evidence/general/scored_items_{A,B}_*.jsonl` (arm "adapter" = ckpt-50, arm "base" = base).
- ckpt-40 is scored inside the job (the IFEval scorer needs punkt_tab, which the job environment has) and written to `scored_items.jsonl`; `ckpt3040/analyze_general.py` pairs it offline.
- Reported per task and as macro: ckpt-40 minus base, and ckpt-40 minus ckpt-50, each with the harness's paired bootstrap 95% CI and exact McNemar p (`general_check.task_stats` / `macro_stats`).
- Flags, as in the TL-20 rule: a task is FLAGGED at -10 pp or worse; the macro is FLAGGED at -5 pp or worse. **Flag scope for the ship rule, strict reading (stated now):** a flag is raised if any task is at -10 pp or worse against base **or** against ckpt-50, or the macro is at -5 pp or worse against base.
- Context known before the run (from the add-on, ckpt-50 against base): macro -3.96 pp, tooluse -9.38 pp (0.62 pp from the task flag), ifeval -3.33, mmlu -3.12, gsm8k 0.00. ckpt-50 itself is therefore close to one flag; ckpt-40 inherits that proximity as a risk for the "no flagged task" condition.

## 5. Target check

- Stratum L3-full, single-step, **fresh seed block 440000-440299** (n=300), 2,048 new tokens, T=1.0, top_p 1.0, effort 0.1, k=1, request seed 10 x item seed, frozen scorer `pivot_filter.classify`, vLLM with merged weights (same engine and flags as the efficiency add-on's tokens job).
- The block is not 420000-420299 (confirm block) and no used block: `ckpt3040/seed_check.py` scanned a clean export of the committed tree against every ledger and found no hit (`seed_check_result.json`); the job refuses 420000-420299 and 430000-430029 itself. The 300 items share no id and no prompt with the 420000-420299 items.
- Arms, in order: **ckpt-50, ckpt-40** (both mandatory, same seeds, paired), then **base** only if at least 600 s of the job timeout remain after ckpt-40. Base is reported only if it ran.
- Statistics: success rate with Wilson 95% CI per arm; paired Newcombe 95% CI of the success difference; exact McNemar test ckpt-40 versus ckpt-50 on the discordant pairs; tokens per solved (total tokens over solved items) with a bootstrap 95% CI per arm and the ckpt-40 / ckpt-50 ratio with a bootstrap CI; mean tokens per item.
- "Not significantly worse" is defined now as: success difference ckpt-40 minus ckpt-50 greater than 0, **or** exact McNemar p >= 0.05.

## 6. Ship rule (applied to ckpt-40 alone)

**ckpt-50 stays unless all of these hold:**
1. the ckpt-40 minus ckpt-50 general macro 95% CI lies entirely above 0 (lower bound > 0, strictly);
2. no flag as defined in section 4;
3. the target success of ckpt-40 is not significantly worse than ckpt-50's (section 5 definition);
4. no general item is missing for ckpt-40 and the target job produced both mandatory arms for all 300 seeds.

Any missing result, cut job, or unavailable piece means **ckpt-50 stays**. Nothing is inferred from a partial run. The rule is deliberately conservative: it needs a measurable general gain over ckpt-50, so the expected outcome is that ckpt-50 stays unless ckpt-40 is clearly better on the general check. Reporting is unconditional: all numbers are reported whichever way the rule lands. A favourable ckpt-40 result would only be a recommendation; adopting it (the repointed repro run uses max_steps 50, `run.sh` f34af109) would be a separate decision and approval.

## 7. Order, limits, what is not allowed

1. ckpt-40 target job plus ckpt-50 on the same block (c40-target), then 2. ckpt-40 general A (c40-general-a), then 3. ckpt-40 general B (c40-general-b). Each launch needs: the code pack uploaded from a committed SHA, a balance read before and after, `--autorecharge-off-confirmed` citing the ckpt-40 approval and Jerry's confirmation that HF auto-recharge is off (the guard demands it and the billing API cannot show it), the guard's floor check, and a timeout.
2. **No resume job, no confirm run, no relaunch** of anything that already ran, no extra seeds, no second target block. A cut job is reported as cut.
3. Phase 1 (this commit) spends $0 and launches nothing. Launching needs the user's go after the cost table in `COST.md`.
4. Caveats stated up front: one sample per item at T=1.0; ckpt-40 shares item and batch seeds with the stored arms but not token-level randomness, so differences include sampling noise; the general check has n=624 (macro CI half-width about 2 pp); the target check has n=300 (a 5 pp success difference is not detectable with confidence).

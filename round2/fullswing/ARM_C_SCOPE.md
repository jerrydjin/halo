# Arm C scope: FULL curriculum (easy -> official) with GRPO stepping up the difficulty. SCOPE ONLY, $0, nothing launched.

Written 2026-12-08 ~16:50 UK. Arm C launches only if Jerry raises the $50 cap. Every number below is either measured (cited) or marked as an estimate.

## 1. What the FULL simulator exposes for difficulty (checked in code)
- `competition/interp_env/toy.py::make_target(seed)` takes ONLY a seed. No difficulty parameter. Network size is fixed by module
  constants (D = 8 features, H1 = H2 = 8 neurons, O = 3 outputs). Every target plants one 2-feature gate on L1.n -> L2.m -> y_k plus a
  same-gate distractor path at 2x scale (L1.d -> L2.e, no output effect).
- **Gate type is a deterministic function of the seed**: `g = GATES[seed % 3]` with GATES = [AND, OR, AND_NOT]. So a gate-mix curriculum
  is pure seed selection on the OFFICIAL generator: no simulator change, no prompt change, the eval scorer unchanged.
- Protocol knobs (eval_interp / loop.run flags): `--rounds` (tool rounds, official 4), `--limit` (tool calls, official 24), `--cap` (tokens
  per turn, judged 2048). More rounds and calls make the task easier but change the prompt's stated budget (iprotocol.first_prompt prints it).
- Not exposed (would need a variant generator, i.e. a training-only fork of make_target plus prompt text): fewer features or neurons, no
  distractor, a larger gate scale. These move training off the eval distribution, so they are a last resort.

## 2. Measured difficulty by gate (dev60, re-scored with eval_metrics, committed records)
| gate | n | base success | ckpt-50 success | base comps right | base fn right |
|---|---|---|---|---|---|
| OR (seed % 3 == 1) | 20 | **4 (20%)** | 3 (15%) | 11 | 4 |
| AND (seed % 3 == 0) | 20 | 0 | 0 | 9 | 0 |
| AND_NOT (seed % 3 == 2) | 20 | 0 | 0 | 11 | 0 |
OR-only is already in the 20-30% band asked for, but n = 20 (Wilson 95% CI about 8-42%), so stage 0 re-measures it on fresh seeds.

## 3. Proposed levels (official generator throughout; train seeds fresh and leak-checked, as arms a/b)
| level | seeds | protocol | expected base success | role |
|---|---|---|---|---|
| C0 calibration | 60 fresh OR seeds | official (4 rounds / 24 calls / 2048) | ~20% (measured 4/20) | confirm the band; if < 15%, fall back to C0-easy |
| C0-easy (fallback only) | OR | --rounds 6 --limit 36 | unmeasured (> C0) | only if C0 < 15%; the prompt states the larger budget |
| C1 | OR | official | ~20-30% | GRPO stage 1 (mixed groups at k=4: 1 - 0.8^4 - 0.2^4 = 59% at p = 0.2) |
| C2 | OR + AND (seed % 3 in {0, 1}) | official | ~10% now (4/40); target >= 20% after C1 | stage 2 |
| C3 | all gates (official mix) | official | 7% now (4/60) | stage 3 = the judged distribution |
Step-up rule (to preregister): move to the next level when the stage's level-dev success (30 fresh seeds of that level) beats ckpt-50 on that
level and stays at or above the CWF and finish floors of arm (b) amendment 2. Otherwise stop the curriculum at that stage.
Reward (as the brief for shaped GRPO): components + function + effect, each exactly per scorer.py, no distractor term. Truncation gets the
same zero as a wrong answer, and the CWF floor guards against early-stop collapse (round log 13.p HYPOTHESIS).

## 4. Measured rates used for costing (H200 $0.001414/s)
- FULL episode, HF + PEFT, batch 30: dev30new ran 60 episodes (2 arms x 30, one load) in 1,244 s, so ~20.7 s/episode = **$0.029/episode**
  (ap-CAAeyapSabniSdssEk3Jmj, $1.76). Degenerate long-turn model: 1,931 s / 30 = 64 s/episode (arm a sftdev60).
- vLLM on merged ckpt-50 weights (round 2 gate #3 STRENGTH_MATCH): 6.75M completion tokens in 1,326 s at 5,146 tok/s, $2.08 for 4,000 L3
  samples. A FULL episode is ~5 turns x ~500 generated tokens (estimate), so ~$0.0008/episode, about 35x cheaper. **Needs code**: a
  multi-turn loop.run driver on vLLM, plus a merge and strength gate per new adapter (merge $0.012 CPU, gate ~$0.30, measured round 2).
- GRPO training: grpo_r2 ran 50 steps x 8 rows in 595 s, $0.86 (L3 rows). FULL multi-turn rows are ~3-4x longer (estimate): ~35 s/step,
  so 30 steps ~ 1,050 s + load ~ $1.6. SFT reference: 45 s/step with 16 packed 8k rows (arm a).

## 5. Per-stage cost estimate
| item | vLLM-driver path | HF + PEFT path |
|---|---|---|
| C0 calibration: base on 60 fresh OR seeds | $1.90 (HF, one arm, measured rate + load) | $1.90 |
| per stage: sample 60 seeds x k=4 = 240 episodes | ~$0.45 (incl. ~150 s boot) | ~$7.0 |
| per stage: merge + strength gate | ~$0.31 | $0 |
| per stage: GRPO train, 30 steps | ~$1.6 | ~$1.6 |
| per stage: level dev, 30 fresh seeds, ckpt-50 + new (one load) | ~$1.9 | ~$1.9 |
| **per stage total** | **~$4.3** | **~$10.5** |
| 3 stages (C1-C3) | ~$12.8 | ~$31.5 |
| final FULL dev60 (new arm only; cap) | $4.25 | $4.25 |
| CPU preflights | ~$0.05 | ~$0.05 |
| **total to a dev60 verdict** | **~$19** | **~$38** |
| fresh-seed FULL screen (only on a dev win) | +$9.34 | +$9.34 |
| L3@2048 non-regression (only on a dev win) | +$3.24 | +$3.24 |
The vLLM path is the only one that fits a plausible raise. Each stage stays well under the $10/run cap. Code first ($0): the vLLM FULL driver
(through Claude Code, with an on/off log-prob gate against HF before any sampling), a seed-level selector with a leak check, and the shaped reward.

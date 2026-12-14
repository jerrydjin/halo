# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
<!-- Locked R1 fallback package, intended for the 10 Dec 22:59 UK cutoff. See competition/LOCK.md. Fields that
still need Jerry (HF ids, writeup, X post, team lead, final_review, Best-use Modal, agent model name) stay as TODO in the manifest. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (pinned revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, the same value as extra.model and extra.model_revision in submission.yaml)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none <!-- TODO(Jerry): modal? Same value as partner_tracks. -->
- Team lead: @TODO-github-handle
- Branch of the public fork that holds the final code: TODO-branch

## What changed and why

We post-train Inkling-2-Mini with Halo (LoRA r16 on the text tower's attention, one H200) on rows from a scripted solver working in a toy interpretability environment: small MLPs with a planted circuit and a distractor neuron, and tools to run, read activations, ablate, patch and steer. The solver reads only the tool outputs a model would see, and each trajectory ends in a CLAIM that the scorer verified. The idea is to teach evidence-first thinking and a strict tool-call format. This locked fallback is round 1: 2,322 per-turn rows from 552 trajectories, written only by the local scripted solver (`finetune.generated_with` is empty). It did not beat the base model (see Result). A later Small-teacher pilot is not part of this package.

## Result

Held-out targets, 30 per arm, base vs round-1 adapter, one H200, same harness, 512-token cap per turn, temperature 1.0, reasoning effort 0.1: solve rate 1 of 30 for the base and 0 of 30 for the trained model, so no demonstrated gain. Each side was measured once (`result.repeats` is null; a 3-repeat eval is not in this lock). The trained arm truncated 24 targets against 9 for the base, wrote 4 CLAIM blocks against 21, and none of its claims had the correct gate. Chat NLL went from 1.151 to 1.115 and MMLU from 78.5 to 77.0 percent.

Ladder (one greedy run, 512-token cap, 30 items per cell, base vs trained): the only cells that finish are the neuron-selection step, L2-full (21 vs 12 of 30) and L2-mid (14 vs 1 of 30). L1-full, L3-full, L3-mid, L3-mini and L4-full are 0 of 30 for both, almost all truncated. Every headline point is in `result.points` of the manifest. A separate 2048-cap base-only ladder (not `eval_command`, not in `result.value`) cut truncation on some cells; those counts are in competition/LOCK.md and `notes`.

## How to reproduce

`run.command`, `finetune.command` and `eval_command` are all invoked through an interpreter (`python -c ...`). The inlined script is `competition/repro/any_commit.sh`. On this checkout it execs `bash competition/repro/run.sh` (or `python competition/interp_env/eval_interp.py`). On the Halo base commit the same command is a no-op (the interp env exists only on the submission commit; for an ft-* track the score is base model vs adapter, both run on our commit). A `--dry-run` argument, appended to the written command, validates everything that needs no GPU.

```bash
bash competition/repro/run.sh --dry-run          # local equivalent of run.command --dry-run
bash competition/repro/run.sh --adapter <hf-id>  # eval only, skip retrain
```

`eval_command` scores the base model and the adapter in one run (one model load; base = adapter off). It loops 3 seeds itself (`--repeats 3 --seed 0`; pass 0 uses the round-1 sampling seeds). Judges do not have to pass a seed. If they do (environment variable `SEED`), it becomes the start of that 3-seed loop. If they loop seeds externally, they should also set `REPEATS=1`. GPUs: 1 (H200). Train logging is off (`report_to: none`); no tokens are used. The train stage goes through `competition/repro/train_with_gate.py` (same tip `scripts/training/sft.py` as `halo launch sft`, plus a fail-fast health gate). End-to-end minutes were not measured; `run.minutes` is null.

## What it builds on

<!-- TODO(Jerry): confirm builds_on. Candidates: whitecircle/halo (competition branch), thinkingmachines/Inkling-2-Mini. The manifest leaves builds_on empty until that confirmation. -->

## Limits

One run per side, so no repeat variance. The 512-token cap is the main limit: most failures are cut-off turns, not wrong answers. The trained model loops on repeated phrases. The environment is a toy and the solver is scripted, so the claim is about the tool-use format and thinking style, not general interpretability skill. The eval serves Mini plus the adapter with Transformers and PEFT, not vLLM, so it is slow (round 1: about 8 minutes per pass of 30 targets for base, 11 or more for the trained arm, which was cut at its deadline). The eval harness and training-data path are tested on CPU. A GPU PEFT load of checkpoint-52 changed logits versus adapter-off, and one held-out target was scored through `eval_interp.py` (0/1). The adapter and dataset still live off-GitHub (Modal volume / unpublished HF ids). Round-1 training rows were written by a local scripted solver, not by an API (`finetune.generated_with` is empty). The stopped round-2 OpenRouter teacher is not used.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- TODO(Jerry): @github-handle, YYYY-MM-DD -->

---
# DRAFT dataset card for the HF repo. TODO(Jerry): replace <hf-org>/<dataset-name> and confirm the license, then publish only on Jerry's word (public by the final submission).
license: apache-2.0   # TODO(Jerry): confirm
language:
  - en
task_categories:
  - text-generation
tags:
  - white-circle-halo-competition
  - interpretability
  - synthetic
  - sft
---

# <hf-org>/<dataset-name> (DRAFT)

Training data for the **White Circle Halo Competition**, track `ft-inkling` (model `thinkingmachines/Inkling-2-Mini`).

## What it is

Per-turn SFT rows from a toy interpretability environment: a small MLP (8 binary inputs, two ReLU layers of 8 neurons, 3 outputs) with a planted circuit and a distractor neuron. An agent finds the circuit that makes one output fire, using the tools `run`, `read_activations`, `ablate`, `patch` and `steer`, and ends with a CLAIM block naming the components and the boolean function.

- 2,322 rows from 552 trajectories. Every kept trajectory ended in a claim the scorer marked correct (right components, right function, reproduced ablation).
- Train seeds 100000 to 100559. The held-out eval targets use seeds 20000 to 20029, and the dataset has zero seed, exact or structural overlap with them (`split_check` in the build log).
- 38 rows are recovery turns that follow a malformed tool call. Malformed turns appear as history only, never as a training target.

## How it was made

No language model wrote the data. A scripted solver (`interp/solver_r1.py` in the submission repo) reads only the tool outputs visible in the transcript and writes each thinking line from a closed grammar (Plan, Seen, So, Table, Next, Claim). A leak check (`scripts/r1_leak_check.py`) found 0 violations: no thinking line names ground truth the transcript had not shown. `generated_with` in the manifest is empty.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `messages` | list of `{role, content, reasoning_content?}` | The conversation up to and including the target assistant turn. History turns carry no thinking, as at eval. The target turn carries `reasoning_content` and `content`. |
| `reasoning_effort` | string | `minimal` in every row (rendered at the eval's effort setting). |
| `seed` | int | Environment seed. |
| `turn` | int | Index of the target turn in the trajectory (0 to 4). |
| `recovery` | bool | True if the previous turn sent a malformed call. |

Some messages carry `reasoning_content` and others do not, so a JSON loader types `messages` as `List(Json)`. Halo handles this case (see its dataset-format docs, "Dataset maps").

## Limits

Toy tasks and a scripted solver: it teaches a tool-use format and a thinking style. In round 1 it produced no gain over the base model on held-out targets.

## Competition

For the White Circle Halo Competition. Code: TODO(Jerry): public fork URL.

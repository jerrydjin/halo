# interp_env: the interpretability-agent environment, its data generator and its eval

A toy task for a tool-using agent: find the circuit in a small seeded ReLU network (8 binary inputs, two hidden layers of 8, three outputs) that
makes one output fire, using `run`, `read_activations`, `ablate`, `patch` and `steer`, then write a `CLAIM` block. A claim scores only if its
components are exactly the planted path (a distractor neuron with the same on/off pattern fails), its boolean function is truth-table equivalent
to the planted gate, and the ablation drop it reports reproduces when the scorer re-runs the ablation. Everything is numpy on CPU.

| File | What |
|---|---|
| `toy.py` | `make_target(seed)`: the network and its ground truth, a pure function of the seed |
| `tools.py` | the five tools, strict (round 1) input parser, per-target call ledger and limit |
| `scorer.py` | `score(target, gt, record)` and its buckets |
| `iprotocol.py`, `protocol.py` | prompts, `CALL` / `CLAIM` parsing, splitting of Mini's thinking / answer / native tool-call formats |
| `loop.py` | multi-turn driver shared by data generation and eval |
| `solver_r1.py` | the scripted solver that wrote the training trajectories (reads only tool outputs, never the ground truth) |
| `build_round1.py`, `interp_splits.py` | regenerate `interp_round1.jsonl` (2,322 rows) from seeds, and check train / eval seeds are disjoint |
| `r1_leak_check.py` | checks every thinking line of every row is derivable from tool outputs shown so far (`--plant N` plants leaks to prove it catches them) |
| `eval_interp.py`, `eval_metrics.py` | **the eval command**, and the scoring / aggregation it uses |
| `tests/` | CPU tests; `tests/fixtures/` holds the stored round-1 eval records (gzipped) |

## Eval command

```bash
python competition/interp_env/eval_interp.py --adapter <hf-org>/<adapter> --repeats 3 --seed 0 --out /tmp/halo-interp-eval
# Official eval_command is that invocation, wrapped in competition/repro/any_commit.sh (inlined in submission.yaml).
# On Halo 12fac07e it is a no-op: the interp env exists only on the submission commit. It loops 3 seeds itself;
# env SEED overrides the starting seed, env REPEATS overrides the loop length.
```

One H200, bf16, eager attention, Transformers `generate` + PEFT (no vLLM). `base` is the same loaded model with the adapter switched off.
Protocol = round 1: held-out target seeds 20000-20029, 4 tool rounds, 24 calls, 512 new tokens per turn, T=1.0, top_p=1.0, reasoning effort 0.1,
batches stop once 90% of rows finish. Pass *i* samples with seed `--seed + i`; with `--seed 0`, pass 0 uses the sampling seeds round 1 used.
Differences from round 1: no 700 s deadline unless `--deadline-s` is given; the model revision is pinned (`fcd43a42...`); both arms share one model load.
`--arms base` (or no `--adapter`) scores the base model alone. `--backend stub` runs the whole harness with scripted generators and no model.

The competition documents fix no metrics format, so `metrics.json` is ours (`schema: halo-interp-eval/1`):

```json
{"schema": "...", "model": "...", "revision": "...", "adapter": "...", "seed": 0, "repeats": 3, "protocol": {...}, "complete": true,
 "arms": {"base":    {"score": 0.0333, "unit": "fraction of targets solved", "repeats": 3, "n_targets_per_repeat": 30, "solved_total": 3, "n_total": 90,
                      "rate_sd_across_repeats": 0.0, "wilson95_pooled": [..], "buckets_total": {...}, "per_repeat": [{"repeat": 0, "solved": 1, "n": 30, "rate": 0.0333, "buckets": {...}, ...}]},
          "trained": {...}},
 "difference": {"trained_minus_base": ..., "newcombe95": [..]}}
```

`score` is the mean solve rate over repeats. The command also prints `SCORE <arm> <value>` per arm. Per-repeat `records.json` (full transcripts and tool ledgers)
and `scored.json` are written beside it. Outputs must be outside the repo tree (the command refuses otherwise).

## Tests

```bash
python -m pytest -q competition/interp_env/tests          # ~35 s on CPU (the data regeneration test runs the solver 3 times)
MINI_TOK_DIR=<dir with Mini tokenizer files> python -m pytest -q competition/interp_env/tests   # adds the tiny-random-model HF/PEFT smoke
```

They cover the scorer on gold claims and on every corruption kind, the strict parsers, seed determinism, byte-identical regeneration of the training
file (sha256 `a61864e1...`), the leak check and its planted-leak control, re-scoring of the stored round-1 eval records to the published 1/30 and 0/30,
and the eval harness end to end.

## Provenance

Copied from `halo-staging` (the round-1 work area) on 5 Dec 2026. Files marked identical are byte-for-byte the code round 1 used.

| File here | Source | sha256[:12] source | sha256[:12] here | |
|---|---|---|---|---|
| `toy.py` | `interp/toy.py` | `74daf1fce152` | `74daf1fce152` | identical |
| `tools.py` | `interp/tools.py` | `34c8eafb3ed3` | `34c8eafb3ed3` | identical |
| `scorer.py` | `interp/scorer.py` | `4d4b77cac24a` | `4d4b77cac24a` | identical |
| `loop.py` | `interp/loop.py` | `8553b7ccce79` | `8553b7ccce79` | identical |
| `solver_r1.py` | `interp/solver_r1.py` | `e6a3f03fad52` | `e6a3f03fad52` | identical |
| `iprotocol.py` | `interp/iprotocol.py` | `022c56b7cc27` | `e2fcdc15905c` | import of `split_resp`, `parse_calls` now from `protocol.py` instead of `hcr/protocol.py` |
| `protocol.py` | `hcr/protocol.py` | `8accd00e878d` | `89356c95b569` | `split_resp`, `parse_calls` and their constants only, verbatim (the HCR environment is not part of this submission) |
| `r1_leak_check.py` | `scripts/r1_leak_check.py` | `e7ce0c4dda6e` | `5d23b4070e01` | sys.path line only |
| `interp_splits.py` | `scripts/interp_splits.py` | `9d1ce3fec5d0` | `4ce500d869ba` | output paths: `$OUT_DIR` (default under /tmp) instead of repo-relative |
| `build_round1.py` | `sft/build_round1.py` | `045a6b95d4c6` | `dc6de45ee5a9` | sys.path line and output paths (`$OUT_DIR`), same as above |
| `eval_interp.py`, `eval_metrics.py` | new; generation code adapted from `eval/run_eval.py` (`load_generate`, `make_frac_stop`) and `scripts/modal_r1.py` (`chunk`, round loop); scoring from `scripts/r1_score.py` | | | |

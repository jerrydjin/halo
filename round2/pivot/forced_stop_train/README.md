# Forced-stop training round (variant P) and combined arm: CPU-only prep

The goal is to make Inkling-2-Mini finish its reasoning within 2,048 tokens on the L3 task more often. This folder turns the finished forced-stop pilot into variant-P offline-GRPO groups, runs them through a thin wrapper around Halo's own offline-GRPO script, and adds a combined arm (frozen GRPO dataset plus forced-stop groups), prices for every launch, and a Modal CPU preflight. Nothing here was launched or spent. The design is in `../FORCED_STOP_DESIGN.md` §3.3, and the request is in `CLOUD_SPEC.md`.

## Files and how to run them

| file | what it does | run |
|---|---|---|
| `fs_common.py` | token ids, leak guard, the two wrapper patches as pure functions, advantages (Halo's function, or a local twin when torch is absent), I/O | library |
| `build_groups.py` | pilot → `data/groups.jsonl` + `groups_report.json` (one row per trace × cut); also `advantage_probe()` | `PIVOT_TOKDIR=... python build_groups.py --pilot-dir <pilot> --s1 <merged_samples.jsonl>` |
| `fs_offline_grpo.py` | wrapper: `python fs_offline_grpo.py CONFIG.yaml [--init-adapter DIR] [--key=value]`, same CLI as `scripts/training/grpo/offline.py` | from the repo / `/workspace` root |
| `configs/fs-reinforce-from-{base,grpo50}.yaml` | forced-only arm, from a fresh adapter or continuing GRPO checkpoint-50 | via the wrapper |
| `build_combined.py`, `configs/fs-combined-grpo-plus-forced.yaml` | GRPO rows pre-rendered to the str schema, mixed with forced groups at `--forced-row-fraction` (default 0.5 by rows) → `data/combined.jsonl` | `python build_combined.py --groups data/groups.jsonl` |
| `price.py`, `reprice.sh` | prices → `out/PRICE_TABLE.json` + markdown; `reprice.sh PILOT_RESULT [PILOT_SAMPLES]` swaps the assumed 15k tok/s prefill rate for the pilot's measured rate | `python price.py` |
| `run_tiny_fs_grpo.py`, `tiny_fs_body.py` | CPU dry run: Halo's real trainer through the wrapper on a tiny Inkling2Loop, 1 step, adapter save and reload. Checks no eos on natural rows and template-exact forced rows | `python run_tiny_fs_grpo.py --arm base\|grpo50\|combined` (Halo image) |
| `fs_stage.py` | stage body `run_fs` (pattern of `modal/pivot_stage_grpo.run_grpo`) and `stage_twin` (pure python, fake commands) | library / tests |
| `modal_preflight_train.py` | Modal CPU preflight `preflight_fs` plus the H200 stage **skeleton, not launched** (`FS_LAUNCH_APPROVED = False`) | `modal run modal_preflight_train.py::preflight_main --arm base` (only after approval) |
| `test_fs_train.py` | unit tests | `python -m pytest -q round2/pivot/forced_stop_train/test_fs_train.py -s` |

## Design decisions

- **Group = one row.** `prompt` = the rendered user turn, then `<|message_model|><|content_thinking|>`, then the prefix text. Completions are the finished forced answers, each closed exactly like the template (`[200010,200001,200004] … [200010,200006]`, asserted), plus one 64-token natural contrast tail from the S1 trace. Every id sequence is checked to round-trip. A prompt longer than `max_prompt_length` fails the build, so nothing is ever left-truncated.
- **Rewards.** A forced answer scores 1 if the frozen S1 scorer accepts it, else 0. The natural tail scores 0, because every pilot trace hit the 2,048 cap in S1. A group is kept only if at least one forced answer is correct. Forced samples that ran out of tokens (`length`) are dropped and counted.
- **Wrapper patches.**
  1. Pass-through render for str rows.
  2. `_close_completions` never appends an eos. It is patched on `halo.data.pipeline.prompt_completion`, where the tokenizer looks it up at call time, and `datasets` caching is turned off.
  - No other Halo helper needed a patch. `drop_empty_conversation_rows` only tests `len() > 0`. The image probe only parses str cells that open a JSON list, and the wrapper asserts no prompt starts with `[`.
- **init adapter.** `PeftModel.from_pretrained(is_trainable=True)` inside a wrapped `configure_adapter_training`. A trainer subclass then receives that PeftModel with `peft_config=None`, so `prepare_policy_model` keeps it as is. `FS_INIT_ADAPTER_MODE=load_state` is the fallback: Halo creates the adapter and `set_peft_model_state_dict` loads the weights right after construction. Both modes assert r, alpha and the matched target modules, and log a lora_B checksum (sha16 + abs-sum, which must be non-zero).
- **Combined mix by rows.** The reasons for 0.5 and the table for F = 0.25 / 0.5 / 0.75 are in `build_combined.py`'s docstring and the config header. At F = 0.5 forced rows carry about 2.5% of loss tokens.

## Deviations from the spec (data-driven)

1. **`max_prompt_length` is 3,712, not 3,456.** The 3,456 figure was sized for cuts ≤ 1,400. The pilot also cut at 1,600 and 1,800, so a prompt can reach 1,800 + 2 + 1,800 = 3,602 tokens (the fixtures reach 3,590). With 3,456, 8 of the 70 fixture trace-cuts, all at 1,800, would be left-truncated, and the builder's assertion caught exactly that. The longest row is ~3,666 tokens, still under the stand-alone GRPO run's ~3.85k.
2. **The zero-sum identity holds only for `z_norm`.** "Σ forced A = −A_natural" is true for z_norm. `quantile_norm` (the configs' method) ranks rewards, and with ties it is not zero-sum. Group sums are +0.268, +0.110 and −0.268 for [1,0,0,0,0], [1,1,0,0,0] and [1,1,1,1,0]. `advantage_probe` reports both the identity and the quantity that matters for any method: the reinforce gradient on the `<|end_message|>` logit, S_f·(1−π) − A_nat·π. That gradient is positive in all three cases (0.52, 0.63, 1.02 at π = 0.01). The test pins this instead of asserting a false identity. To get the exact identity, set `advantage_method: z_norm`.
3. **The screen seeds file `forced_stop/out/fresh_screen_seeds_400120.json` is not in this repo.** `price.py` falls back to the designed 34/33/33 chunks at L = 1,794 and says so. Pass `--seeds` to price the real chunk plan.

## Prices (`python price.py`, H200 $0.001414/s, +100 s per launch)

| launch | expected | cap |
|---|---|---|
| train P-from-base / P-from-grpo50 / combined (50 steps at 9.6 s, first step 35.6 s, fixed 98.7 s) | $1.00 each | $1.26 (timeout 790 s) |
| same at 12 s/step | $1.16 | $1.47 |
| screen (i) base + adapter, 100 new seeds, 34/33/33 | $4.43 | $5.10 |
| screen (ii) adapter only, base already run on the same seeds | $2.39 | $2.76 |
| one arm + screen (i) | $5.43 | $6.36 |

- Every single launch fits under $10.
- The base arm of the running 400000–400099 screen cannot be reused for seeds 400120+: the paired test needs both arms on the same items.
- Sampling repricing needs the pilot's `result.json`: run `bash reprice.sh <result.json> [samples.jsonl]`.

## Open risks

- **Not yet run on a real model.** The wrapper's end-to-end run through Halo's trainer is not verified (no torch here). `run_tiny_fs_grpo.py` is the $0 check.
- **The init-adapter path depends on Halo internals.** It relies on `prepare_policy_model` returning a PeftModel unchanged when `peft_config` is None, and on `requires_ref_model` / `_reference_mode` accepting that with `kl_beta: 0`. If the dry run shows otherwise, use `FS_INIT_ADAPTER_MODE=load_state`.
- **The combined pre-render is not yet proven equivalent to stock.** The equivalence test needs the Mini tokenizer and Halo, and is skipped here.
- **Row-length weighting in the combined arm.** GRPO groups have 4 rows and forced groups 5, so Halo's 1/group_size row weight differs slightly between the two kinds. dapo's token normaliser is dominated by GRPO rows (this is intended, see the mix rationale).
- **Rescue rates depend on the real scorer.** The tests use a fake scorer. The real rates come from `groups_report.json` once it is built with the frozen scorer on the staging tree.

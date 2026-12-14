# CLOUD SPEC: FULL swing arm (a) — scripted-expert SFT data, Halo SFT from ckpt-50 on Modal, FULL eval launcher

Hard rules: write code only. No network calls, no Modal runs, no GPU, no paid APIs, no PR, no secrets (none exist in this repo; never ask
for any, never print env). Only CREATE files under `round2/fullswing/` (subfolders allowed); modify no existing file anywhere. Commit on your
session branch. Do not touch `round2/pivot/` or `competition/` (read them freely). Python 3.12, pure-CPU tests.
Preregistration (binding, read it first): `round2/fullswing/PREREG_FULLSWING_SFT_20261208T1155Z.md` (incl. Amendment 1).

Read first (house style and the pieces you reuse):
- `competition/interp_env/{eval_interp.py, loop.py, iprotocol.py, protocol.py, tools.py, toy.py, scorer.py, eval_metrics.py, interp_splits.py,
  solver_r1.py, build_round1.py, r1_leak_check.py, sft_health_gate.py}`; `competition/configs/interp-round1-mini-lora.yaml`;
  `competition/repro/train_with_gate.py` (how Halo's own sft.py is resolved and run in-process with the gate).
- `round2/fullcap/{fullcap_lib.py, modal_fullcap_eval.py, test_fullcap.py}` (FULL eval wrapper: run_guarded, preflight, spawn entrypoints).
- `round2/pivot/forced_stop_train/{fs_offline_grpo.py (install_init_adapter, lora_b_checksum, check_adapter_config), modal_preflight_train.py,
  adapter_keycheck.py, run_tiny_fs_grpo.py, tiny_fs_body.py}` and `round2/pivot/modal/pivot_modal_lib.py` (training image = Halo image +
  this repo's `halo/`, `scripts/`, `competition/` at /workspace; Guard; preflight_report). The 1.3.0 image's installed Halo masks thinking
  in SFT rendering, so training MUST run this repo's `halo/` + `scripts/training/sft.py` (as round 1 did: "Launch from the private checkout").
- `scripts/training/sft.py` (where `configure_adapter_training` is imported and used, line ~68 and ~446).

## Part A — data: `round2/fullswing/build_sft_data.py` (CPU, no torch)

1. Seeds: `train_seeds(n)` from 600000 upward; skip any seed whose target collides by `interp_splits.exact_h` or `struct_h` with
   FROZEN 7700-7735, 20000-20099, 400000-400319, 500000-510099. Also assert no train seed lies in any of those ranges. Default n = 240.
   Write `round2/fullswing/data/train_seeds.json` + a leak report (`n`, skipped, overlaps by kind = 0, pass).
2. Guarded expert: wrap `solver_r1.SolverR1(4, 24, rng_seed=1)` so its `metas` carry `GuardedTarget` (a Mapping whose only readable key is
   `"seed"`; any other key — `params`, `target_output`, ... — raises `LeakError`) and `GuardedEnv` (an object whose only readable/writable
   attribute is `_r1`; `t`, `M`, `ledger`, `call`, `used`, or anything else raises `LeakError`). Run with `loop.run(targets, guarded_gen,
   caps=lambda r, n: 2048, rounds=4, limit=24)` so tool calls execute on the REAL InterpEnv, and only the generator is guarded. Implement
   the guard as a generator adapter around `loop.run`'s `gen(msgs_list, max_new, metas)` interface; do not edit solver_r1/loop.
   Unit test: the guarded SolverR1 runs a full episode; a deliberately cheating solver that reads `t["params"]` or `env.M` raises `LeakError`.
3. Score every trajectory with the official `scorer.score(t, gt, rec)`; keep `bucket == "success"` only. Report expert success rate and
   all buckets. Assert every kept record's first user message == `iprotocol.first_prompt(target, 24, 4)` (= what eval_interp sends).
4. Rows: reuse `build_round1.rows_from` (import it; per-turn rows, history eval-identical, target = reasoning_content + content, reasoning
   effort "minimal" = 0.1). Run the history-prefix assertion of build_round1.main. Run `r1_leak_check.py`'s checker on the rows (import its
   function; 0 violations required, else exit non-zero).
5. Outputs (commit them if < 10 MB total): `data/sft_rows.jsonl`, `data/kept_records.json` (or gz), `data/sft_stats.json` with: n seeds,
   expert success rate + buckets, kept, rows, rows per turn index, calls_used dist, claim round dist, per-input read_activations rate among
   kept (episodes with >= 1 per-input read; it should be 100% — the expert always probes), chars of reasoning_content per row (p10/50/90),
   sha256 of sft_rows.jsonl. Deterministic (fixed seeds): two runs give the same sha.

## Part B — Halo SFT from ckpt-50

1. `round2/fullswing/fsw_sft.py`: `python fsw_sft.py CONFIG.yaml --init-adapter DIR [--key=value ...]` from the repo root. Resolves Halo's own
   `scripts/training/sft.py` like `competition/repro/train_with_gate.py`, installs the health gate (`sft_health_gate.install`), installs an
   init adapter the way `fs_offline_grpo.install_init_adapter` does (patch the `configure_adapter_training` the sft script will call, so the
   model becomes `PeftModel.from_pretrained(model, DIR, is_trainable=True)` and the trainer gets `peft_config=None`; fallback mode
   `load_state` = let Halo create the LoRA, then `set_peft_model_state_dict`). Assert r=16, lora_alpha=32, target modules match the config
   regex, every saved key loads (no missing/unexpected lora keys), and log the live lora_B abs-sum == the file's (from safetensors) before
   step 1. Check whether sft.py's trainer path accepts a PeftModel with peft_config=None; if it does not, use `load_state` as the default
   and say so. `init_adapter` must be stripped from the YAML/argv before Halo's parser sees it.
2. Config `round2/fullswing/configs/fullswing-sft-from-ckpt50.yaml`: copy of `competition/configs/interp-round1-mini-lora.yaml` with
   `dataset` = the local jsonl path inside the container (/workspace/fsw_data/sft_rows.jsonl; check how a local JSONL is given to Halo's
   dataset loader — round 1 read a local file), `num_train_epochs: 1`, `max_steps: 30`, `warmup_steps: 2`, `output_dir:
   /mnt/halo/checkpoints/interp-fullswing-sft-lora`, `save_strategy: steps` + `save_steps` = max_steps (one final save), `eval_strategy: no`
   (or keep test_size small; your call, justify), `report_to: none`, `seed: 0`. Everything else unchanged (lr 1e-4, r16 attention regex,
   packing 8192, batch 1, accum 16, train_on_completions_only, train_on_last_assistant_only, reasoning_effort_field).
3. Rendering check (CPU, needs the Mini tokenizer, so it runs in the Modal CPU preflight, tokenizer from the HF cache on the volume,
   `/mnt/halo/hf`): tokenize 3 rows through Halo's real SFT data pipeline with this config and assert (a) the target turn's thinking tokens
   AND answer tokens are in the loss mask, (b) no history token is, (c) the rendered prompt part equals
   `tokenizer.apply_chat_template(history, add_generation_prompt=True, reasoning_effort=0.1)` (what eval_interp renders), (d) the trained
   completion text equals `<|message_model|><|content_thinking|>{reasoning}<|end_message|><|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>`.
   Report the row token lengths (p10/50/90/max) and the packed step count estimate for 1 epoch.
4. `round2/fullswing/modal_fullswing_train.py`, Modal app **`interp-fullswing-train`** (module-scope decorators, literal timeouts, no
   nested functions, no `modal.Secret`, same image construction style as pivot_modal_lib: Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
   + this repo's `halo/`, `scripts/`, `competition/`, `round2/fullswing/` copied into the image; volume `halo-runs` v2 at /mnt/halo):
   - `INIT = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"`, expected sha256 of its adapter_model.safetensors
     `11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598` (refuse before loading anything on mismatch).
   - GPU function `train(launch: float, expect_sha: str, expect_rows: int)`, `gpu="H200"`, `timeout=1950` (worst (1950+100) x 0.001414 =
     $2.90 <= $3.00 cap). Copies the data into the container, verifies sha + rows, runs fsw_sft.py with the guard (gate abort =>
     `modal app stop`), streams the log to the volume, commits the volume every 30 s, writes `/mnt/halo/fullswing/train_<launch>/result.json`
     (rc, steps done, train_loss, per-step loss lines, s/step mean, peak GiB, wall, adapter dir, adapter sha256, lora_B abs-sum vs ckpt-50's).
     Then, still inside the function (only if training succeeded), the **adapter on/off log-prob check**: load base Mini (bf16, eager,
     the same loader eval_interp uses) + the new adapter with PEFT, compute the mean per-token log-prob of 2 fixed completions (one SFT
     row's target turn) under (i) adapter enabled, (ii) `disable_adapter()`, (iii) ckpt-50 loaded as a second named adapter; record all
     three and require |(i)-(ii)| > 1e-3 and |(i)-(iii)| > 1e-3 (`adapter_effect_ok`). Budget this inside the 1,950 s timeout; skip it with
     a recorded reason if less than 300 s remain.
   - CPU function `preflight()` with EXACTLY the same image/volume/KW0 spec (no gpu, cpu=4, memory=32768, timeout=900): imports + versions;
     ckpt-50 sha on the volume; data sha/rows; leak report pass; config parsed by Halo's real parser after stripping init_adapter; adapter
     key check of ckpt-50 vs the config regex (reuse adapter_keycheck logic); the rendering check of B3; a tiny-model CPU dry run of the REAL
     Halo sft trainer through fsw_sft.py for 1 step with an init adapter (pattern of run_tiny_fs_grpo.py / tiny_fs_body.py; build a tiny
     Inkling2 model + a tiny adapter saved to /tmp, then train 1 step and check lora_B changed and the save reloads); echo literals.
     Prints `PREFLIGHT_JSON {...}` and `PREFLIGHT_OK`/`PREFLIGHT_FAIL` from `preflight_main()`.
   - `main(expect_sha: str, expect_rows: int)` local entrypoint: `train.spawn(...)` (never `.remote()`), prints the call id.

## Part C — FULL eval launcher: `round2/fullswing/full_eval_lib.py` (pure) + `round2/fullswing/modal_full_eval.py`, app **`interp-fullswing-eval`**

Same structure as `round2/fullcap/modal_fullcap_eval.py` (reuse `fullcap_lib.run_guarded` / commit thread / result.json pattern; import
fullcap_lib, do not copy it). The OFFICIAL `competition/interp_env/eval_interp.py` runs as a subprocess with every protocol flag explicit:
`--rounds 4 --limit 24 --cap 2048 --temperature 1.0 --top-p 1.0 --effort 0.1 --stop-frac 0.9 --attn eager --loader multimodal --repeats 1
--seed 0 --deadline-s 0 --backend hf`. Kinds (literal table; refuse anything else):

| kind | adapter | arms | seed blocks (start, n) | T_FN (s) | cap |
|---|---|---|---|---|---|
| `dev30new` | ckpt-50 (sha-checked as fullcap does) | base,trained | (20060, 30) | 2000 | $2.97 |
| `sftdev60` | SFT adapter (below) | trained | (20000, 30), then (20060, 30), sequential subprocesses | 3300 | $4.81 |
| `screen` | SFT adapter | base,trained | (510000, 100) via the seed-range launcher | 6500 | $9.33 |

- SFT adapter = the largest `checkpoint-N` under `/mnt/halo/checkpoints/interp-fullswing-sft-lora` with adapter_config.json (r16, alpha 32)
  + adapter_model.safetensors; its sha256 must equal the `--expect-sha` passed by the entrypoint (taken from the train result.json); refuse
  before loading otherwise.
- Seed-range launcher `round2/fullswing/eval_interp_anyseed.py` (screen only): imports the unmodified eval_interp module, replaces ONLY its
  held-out range check (wrap `normalise` so a target range inside 500000-510099 is accepted, every other check unchanged), then calls
  `eval_interp.main(argv)`. Test: for 510000/100 it parses to the same protocol dict as 20000/30 except target_seeds/n_targets; for 400000 it
  still refuses; `--backend stub` run of 2 targets at 510000 completes on CPU.
- Guard per kind: run_guarded trips at (cap - $0.30 - overhead)/RATE like fullcap; result.json written even if the child crashes;
  outputs under `/mnt/halo/fullswing/eval_<kind>_<launch>/` (per block out dirs, logs, turn_tokens, result.json with rc/tripped/elapsed/
  est_spend per block, adapter sha, eval_interp sha256).
- CPU `preflight(kind)` with the exact same image/volume/KW0 (no gpu): versions; eval_interp `--dry-run` with the EXACT argv of every block
  of the kind (screen: through the launcher); adapter checks (for sftdev60/screen the SFT adapter may not exist yet: report it, `ok` false
  only for dev30new's ckpt-50 checks or when `--require-adapter`); literals echo. Entrypoints `preflight_main(kind)` and `main(kind,
  expect_sha="")` (`.spawn()`).
- `round2/fullswing/summarize_dev60.py`: given the e6371479 run dir (`round2/fullcap/cap2048_20261208`, base+ckpt-50 on 20000-20029), the
  dev30new out dir and the sftdev60 out dir, re-score with `eval_metrics.score_records` and apply the prereg pick rule section 4 items 1-3
  exactly (strict beat over both, >= 8/60, finish >= base - 6, malformed <= max(base, ckpt-50)); print per-arm success/finish/malformed/
  buckets on dev60 and per block, paired exact McNemar (two-sided, report only), probing rate (episodes with >= 1 per-input
  read_activations call; and with any per-input call), fn_ok | comps_ok, and the evidence-determined rate via
  `round2/fullswing/evidence_check.py`'s functions; write `DEV60_VERDICT.json` + markdown. Unit-test the rule on synthetic counts
  (ties fail, 8/60 passes only with strict beats, collapse guard trips).

## Tests and finish
`round2/fullswing/test_fullswing.py` (pytest, CPU, no network, no modal import): guard/leak tests, seed leak report, Part A determinism on a
small n (e.g. 12 seeds), rows round-trip, fullswing config parses as YAML with the required keys, kind table literals ((T_FN+100) x 0.001414 <=
cap for every kind; caps <= $10), eval argv for each kind parsed by the REAL `eval_interp.build_parser()` + `normalise` (screen via the
launcher) equals the protocol above, summarize rule tests. Run `python -m pytest round2/fullswing -q` and `ast.parse` both modal files; fix
until green. Then RUN Part A for n = 240 and commit the data + stats. Finish with a summary: files, test output, expert success rate, rows,
sha256, open risks (especially the init-adapter path through sft.py and the thinking mask).

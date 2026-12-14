# CLOUD SPEC: multi-adapter eval stage (dev pick + preregistered screen) for the forced-stop round

Hard rules: CPU-only work. No network calls, no Modal runs, no GPU, no paid APIs, no PR, no secrets (there are none in this repo; never ask for any).
Only CREATE files under `round2/pivot/forced_stop_train/`; do not modify any existing file. Commit on your session branch.
Context: read `round2/pivot/modal/pivot_stage_screen.py`, `round2/pivot/modal/modal_pivot_screen.py`, `round2/pivot/modal/pivot_stage_eval.py`, `round2/pivot/modal/pivot_modal_lib.py`,
`round2/pivot/PREREG_FORCED_STOP_ROUND.md`, `round2/pivot/forced_stop_train/screen_gate.py`, `round2/pivot/forced_stop_train/out/fresh_screen_seeds_400120_n200.json`.
The ladder/eval/interp packages imported by `pivot_stage_eval` are NOT in this repo (they live in a staging tree mounted into the container at /code/{eval,ladder,interp,hcr,...}):
write code that imports them lazily and tests that use fakes (as `pivot_stage_screen.screen_twin` does).

## 1. `fs_eval_stage.py` (pure python, CPU-importable, no modal import)
`run_multi(launch, fn_timeout, dl, volume, items, arms, out_root, kind, max_b=34, loader=None, log=print, temp=1.0, seed_base=100) -> dict`
* `arms`: ordered list of `(name, adapter_dir)`; adapter_dir None = base (no adapter). At least one arm has an adapter.
* ONE model load: `generate, tok = loader(first_adapter_dir)`; `loader` default = `run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {"temperature": temp, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")`
  (signature `load_generate(model_id, adapter, sampling, attn_implementation)`; with an adapter it returns `generate` whose `.model` is a `peft.PeftModel` with adapter name `"default"` = first adapter).
  Every other adapter arm: `generate.model.load_adapter(adapter_dir, adapter_name=name)`. Before an adapter arm's pass: `generate.model.set_adapter("default" if it is the first adapter else name)`; a base arm runs inside `generate.model.disable_adapter()`.
* Adapter identity guard: after `set_adapter`, compute a fingerprint of the ACTIVE adapter (sum of abs of all `lora_B` params of that adapter name, via `named_parameters()` filtered on `.lora_B.<adapter_name>.`) and record it per arm; also record the fingerprint read from each adapter's `adapter_model.safetensors` (sum abs of lora_B tensors) and require they agree to rel 1e-3; require all adapter-arm fingerprints distinct. On failure: write `result.json` with `error` and return (no generation).
* Prompt lengths: `len(tok(generate.render(it["prompt"], {"reasoning_effort": 0.1}), add_special_tokens=False)["input_ids"])`; plan `E.chunk(lens, max_b=max_b)` (memory rule n*L^2 <= 140e6 inside).
* ARM-INTERLEAVED per chunk: for chunk k, run every arm in `arms` order; SAME sampling seed `seed_base + k` for all arms of a chunk. Sampling dict per pass exactly as the screen: `{"temperature": temp, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}, "max_time": left}`, NO `stop_frac`.
* Deadline: `deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)`; a pass with < 5 s left is skipped and recorded (`skipped_deadline`).
* Outputs under `Path(out_root)/kind/`: `records.json` = `{arm_name: {item_id: {"id","text","n_tokens","finished"}}}` and `result.json` (plan, per-chunk-per-arm secs/finished/time_cut/since_launch, fingerprints, done flag), written and `volume.commit()` after EVERY pass.
* Missing adapter dir (no `adapter_config.json`) -> `result.json` error, return before loading.
* `multi_twin()` -> dict with ok: runs the REAL `run_multi` with a fake loader/generate/model (fake PeftModel exposing load_adapter/set_adapter/disable_adapter/named_parameters and fake safetensors files written with `safetensors.torch.save_file`) and checks:
  3 arms x 2 chunks interleaving order, records complete for every arm, same seed per chunk across arms, T=1.0 and no stop_frac, set_adapter called with the right name before each pass, base arm inside disable_adapter,
  identical-fingerprint adapters refused, file/live fingerprint mismatch refused, missing adapter refused, deadline skip.

## 2. `modal_fs_eval.py` (Modal app `pivot-fs-eval`; mirror `modal/modal_pivot_screen.py` closely: same image ref, ENV, the same staging dirs added with the same ignores,
`STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))` instead of CODE_ROOT for interp/hcr/eval/ladder/round2/r2_second_pass.py/scripts/regress.py; repo files
`round2/pivot/modal/{pivot_stage_eval.py,pivot_modal_lib.py,import_closure (../import_closure.py),pivot_tiny_model.py,pivot_real_eval_preflight.py}` and `forced_stop_train/{fs_eval_stage.py,screen_gate.py}`,
`forced_stop_train/out/fresh_screen_seeds_400120_n200.json` -> `/code/fs_seeds.json`, and `forced_stop_train/out/DEV_PICK.json` -> `/code/dev_pick.json` ONLY IF that file exists locally; tokenizer dir `round2/pivot/tok` -> `/code/tok`). Module/global scope decorators (no nested functions).
* Adapters on the volume: `CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"`, `GRPO50 = "/mnt/halo/checkpoints/interp-pivot-fs-grpo50-lora"`, `COMB50 = "/mnt/halo/checkpoints/interp-pivot-fs-combined50-lora"`;
  for the two new ones resolve the LAST `checkpoint-*` subdir that has `adapter_config.json` (numeric sort).
* Kinds (one GPU function per kind, each with its OWN hard-coded timeout literal; deadline = timeout - 12):
  - `dev`: items = `E.l3_items()` (dev L3 seeds 20000-20029, 30 items); arms `[("ckpt50", CKPT50), ("grpo50", GRPO50), ("combined50", COMB50)]`; timeout **1810**, deadline 1798
    (screen fit: 30 items one chunk ~468 s/pass x 1.063 adapter = 498 s x 3 + 76 s load = 1,570 s x 1.15 = 1,805 -> 1,810; worst (1810+100) x 0.001414 = $2.70).
  - `screen1` / `screen2`: items = L3-full items for `launches["launch_1"]` / `launches["launch_2"]` of `/code/fs_seeds.json` (assert the file's `launch_sha256[i]` = sha256(json.dumps(list)) and seeds within 400120-400319 and disjoint from 400000-400119),
    built like `pivot_stage_screen.screen_items` (`build_ladder.l3_item(s, "full")`, id `f"L3-full-{s}"`); arms `[("ckpt50", CKPT50), (pick, PICK_DIR)]` where `/code/dev_pick.json` = `{"pick": "grpo50"|"combined50", "adapter_dir": ..., "rule_commit": ...}` (refuse if missing);
    timeout **3610**, deadline 3598 (2 adapter passes x 3 chunks <=34: model 1,534 s/pass x 2 + 76 = 3,144 x 1.15 = 3,616; the measured screen ran ~8% under the model (1,393 s/adapter pass), so 3,610 still leaves ~27% over the measured time; worst (3610+100) x 0.001414 = $5.2459 <= $5.25).
* `preflight(kind, dl)` CPU function (timeout 420, cpu 2, memory 8192, same image/volume/KW0 spec, no gpu): imports; deadline literal match; items build (+ seed asserts for screens); every arm's adapter dir resolves and has r=16/alpha=32 config + safetensors and the file fingerprints are distinct;
  `fs_eval_stage.multi_twin()`; `pivot_stage_eval.stage_twin()`; `pivot_real_eval_preflight.eval_real_preflight(tmp)` (the real scorer path, as the screen preflight does). Print `PREFLIGHT_JSON`/`PREFLIGHT_OK`/`PREFLIGHT_FAIL` exactly like modal_pivot_screen.preflight_main.
* Entrypoints: `preflight_main(kind: str = "dev")`, `main(kind: str = "dev")`; main asserts env `PIVOT_DEADLINE_S` == the kind's deadline literal, reads `PIVOT_LAUNCH_TS`, spawns the kind's function and prints `[pivot] spawned fs_eval kind=<kind> call_id <id>`.
  GPU function body: `pivot_modal_lib.Guard(volume, deadline_end).start()` around `fs_eval_stage.run_multi(..., out_root="/mnt/halo/pivot/fs_eval", kind=kind)`, like `remote_screen`.

## 3. `test_fs_eval.py` (pytest, CPU, no network): `multi_twin()["ok"]`; modal_fs_eval imports without modal installed (guard like modal_preflight_train.py: `app = None` when modal is missing or is the namespace package);
timeout/deadline/cap literals: (T+100) x 0.001414 <= 2.70 (dev) and <= 5.25 (screen); seeds-file launch sha checks pass on the committed file and fail on a tampered copy.

Final message: list files, what the tests cover, and anything you could not do.

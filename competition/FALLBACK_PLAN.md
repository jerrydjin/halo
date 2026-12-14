# Fallback package plan (ft-inkling, Inkling-2-Mini)

> **Update 10 Dec (option B, ckpt-50 candidate):** where this plan describes `run.sh` as data fetch + SFT (`train_with_gate.py`) + eval, that is the round-1 path. Now `run.command` = `any_commit.sh run --stage eval --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --repeats 3` (3-pass L3@2048 eval of the published ckpt-50 adapter versus base, no training), and `finetune.command` = `any_commit.sh run --stage all` (full GRPO repro of ckpt-50: config sha256 a56487d4..., 311-row data sha256 161305c0..., seed 42, max_steps 50, then the same eval).

> **SUPERSEDED (2026-12-09):** the official deadline is final: **Dec 13, 11:59 PM PT = 14 Dec 07:59 UK (07:59 UTC)**. Any Dec 10 date below is pre-move text and no longer applies. Push the final commit by T-12h, 13 Dec 19:59 UK.

DRAFT, local only. Written 5 Dec 2026, UK time (GMT). Cutoff (final): **Dec 13, 11:59 PM PT = 14 Dec 07:59 UK (07:59 UTC)**. The 10 Dec date in older text is pre-move text. All numbers below come from `halo-staging/proof/real/` or from the CPU dry-run on this branch. Dates in the checklist are proposals.

Tags: **[FREE]** local, no spend. **[GPU$]** needs Jerry's explicit spend go. **[JERRY]** only Jerry can do it (accounts, public actions). **[GO]** free, but touches Modal or another outside system, so it needs a go first.

## 1. What the minimum valid submission is

A valid package that reports round 1 as it is, a negative result: no demonstrated gain, 1 of 30 targets solved by base vs 0 of 30 by the adapter.

| Piece | Minimum |
|---|---|
| Adapter | Round-1 adapter `checkpoint-52` (52/52 steps, train loss 0.5797). It lives only on the Modal volume `halo-runs` at `/mnt/halo/checkpoints/interp-round1-mini-lora/checkpoint-52`. Needs pulling to the box [GO], then a private HF repo [JERRY]. |
| Data | `sft/interp_round1.jsonl`: 2,322 rows, 552 trajectories, train seeds 100000-100559, 14 MB, so it goes on HF, not in git. |
| `finetune.recipe` | `competition/configs/interp-round1-mini-lora.yaml` (dataset id = the HF dataset, once it exists). |
| `finetune.command` | `halo launch sft competition/configs/interp-round1-mini-lora.yaml` from the checkout. The 1.3.0 image's own Halo masks thinking, so launch from the checkout. |
| `eval_command` | **Written and CPU-tested 5 Dec.** **GPU 5 Dec (B2):** plain Transformers+PEFT load of checkpoint-52 on 1xH200 changed logits vs adapter-off (max_abs 16.895); optional `eval_interp.py` on 1 held-out target, 1 repeat, scored 0/1 (`wrong_circuit`, 220.9 s). Full 30-target 3-repeat eval is still not approved and has not been run. |
| `run.sh` | **Real as of 5 Dec**, updated later the same day: data fetch + sha check, then `train_with_gate.py` (same tip `scripts/training/sft.py` as `halo launch sft`, plus the fail-fast health gate; see section 2c), then eval. `--dry-run` passes on CPU. Data stage still needs the public dataset id [JERRY]. |
| Repeats | Manifest wants **at least 3** per side. We have **1** (one pass over 30 targets per arm). Closing the gap is [GPU$]; see section 3. If we skip it, `result.repeats` stays null, which is honest but weaker. |
| Writeup, X post, cards | Required for a post-training track, and only Jerry can publish them. |

Open weakness: the judges look for a measurable improvement, and round 1 has none. The ladder (single greedy run, 512-token cap) shows nearly every failure is a cut-off turn, not a wrong answer. The 2048-cap base-only rerun finished under its $6 cap (ap-S91pwVXS7DCFCgtCZjHS9X, billed **$4.7928**). If it ends up in the writeup, it adds context but not a gain for the adapter.

## 2. CPU dry-run at tip 12fac07e (done, free)

Venv `/workspace/halo-pkg/venv312` (Python 3.12.16, torch 2.11.0+cpu, transformers 5.24.1, trl 1.14.2). Mini's tokenizer and config files only, no weights.
- CPU tests, `pytest -m cpu tests/cpu/data tests/cpu/config`: **3605 passed, 1212 skipped, 0 failed**. Mini-specific: `test_inkling_support`, `test_inkling_packing_refusal`, `test_inkling2_loop`: 41 passed.
- Config parse of the competition yaml through the tip's `SFTScriptArguments`/`SFTConfig`/`ModelArguments`/`ParallelismArguments`: OK (needs `use_cpu: true` added, CPU only).
- Data path at tip vs `db5cca3f`: **identical**. Train 2,275 rows, eval 47, total 2,322, no row dropped. Token lengths min 912, median 2,927, p90 3,695, max 3,967. The sha256 over all input_ids and labels is the same for both commits. Packed at 8192: 826 rows, which at 16 accumulation steps is 52 optimizer steps, as in the real run.
- Loss-mask coverage (unpacked, train split, 584,173 trained tokens, 9.62 percent of all tokens): thinking 299,048, answer 269,200, structural markers 15,925. Every one of the 2,275 rows trains exactly two `<|message_model|>` segments (thinking, then answer) and nothing earlier. Same totals when packed.
- Result: `base_commit` stays at the tip. Evidence: `competition/repro/cpu_dryrun_results.json`, script `competition/repro/cpu_dryrun.py`.
- Not covered on CPU: model load, LoRA targets, memory, step time. Those were the B2 GPU test (section 2b).


## 2b. GPU tip test, 5 Dec (B2, cap $0.58) — done, one launch, no retry

Approved as Jerry's own choice in Andrej's transcript: "GPU test only, cap $0.58". Workspace `jerrydjin`, 1×H200, volume `halo-runs`, Halo tip `12fac07e` plus the submission-skeleton package. App `ap-k9oj2vy50pAk05MSVAcyUz`, call `fc-01M92M5KDZVCJMWMWXPDR8YCX9`. Spawn only; function timeout 380 s; in-container deadline ~370 s from launch; local watchdog 388 s. Entrypoint 08:12:15 Europe/London, done 08:17:22 (307.1 s since launch), app stopped 08:18. Billing read 08:19 Europe/London for the 08:00 hour (that hour closes 09:00 UTC, so treat as **possibly not closed**): **$0.4874** (H200 $0.4820 + CPU $0.0043 + Memory $0.0011), under the cap. checkpoint-52 was not overwritten. `ii-playground` was left running.

| Check | Result |
|---|---|
| LoRA targets | **PASS.** Pattern `.*language_model\.layers\.\d+\.self_attn\.(q_proj\|k_proj\|v_proj\|relative_position_bias\|o_proj)\.linear` matched **120** modules: 24 text layers (0–23) × 5 (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `relative_position_bias`), each ending in `.linear`. Example: `model.language_model.layers.0.self_attn.q_proj.linear`. Meta-device walk, 9.08 s, no weights. |
| SFT 3 steps (recipe accum 16, packing 8192) | **FAIL.** 0 optimizer steps, rc 1, 35 s, 0 GiB. The hopper-1.3.0 image's `/workspace/scripts/training/sft.py` called `resolve_vlm_run(..., vlm_checkpoint=)`. Tip `halo.entrypoints.data_setup.resolve_vlm_run` takes `checkpoint_probe=` instead (tip's own `scripts/training/sft.py` already does that). The test image overlaid only `halo/` and `competition/`, so this is a harness mismatch, not evidence that a full 12fac07e checkout cannot train. **Seconds per step were not measured.** Prior full-recipe figure still stands: ~47.6 s/step over 52 steps (sft_wall 2474 s). |
| Plain PEFT load of checkpoint-52 | **PASS.** Transformers + PEFT, no Halo. 240/240 `lora_*` tensors nonzero (e.g. layer-0 `q_proj.linear.lora_A` abs_sum 386.70). Load 26.2 s. |
| Logits vs adapter-off | **PASS.** One short prompt, shape `[1, 28, 200058]`: max_abs **16.895**, mean_abs 1.867, last-position max_abs **4.625**. Peak alloc 50.9 GiB, reserved 52.44 GiB. |
| Optional 1-target `eval_interp.py` | **Ran.** Trained arm, 1 target (seed 20000), 1 repeat, cap 512, 4+1 turns, 14 tool calls, 220.9 s, score 0/1, bucket `wrong_circuit`. Peak alloc after this 53.92 GiB. |

**Issue for a future 3-repeat eval (not approved, not run):** the R1 trained pass already hit a 700 s deadline (6 skipped, 16 cut mid-turn, billed $0.9989, peak ~110 GiB). This unbatched 1-target run took 220.9 s (turns 25.7 / 65.3 / 26.8 / 67.9 / 35.1 s, up to 362 new tokens, prompt length 3259). A 30-target pass is only feasible if `eval_interp.py` batches (it does; R1 used batching). Still, budget B1 with a longer per-pass deadline than 700 s, and do not assume vLLM (issue #332). Also: `modal app stop` now prompts unless `--yes` is passed; a watchdog must use `--yes`.


## 2c. Tip SFT entrypoint proof and fail-fast train gate (5 Dec, no spend)

The 5 Dec GPU tip test failed SFT because the Modal image overlaid only `halo/` and `competition/` on hopper-1.3.0, leaving the image's stale `scripts/training/sft.py`. A **full 12fac07e checkout** (worktree `halo-base-12fac07e` plus this branch's `competition/`) was assembled at `halo-staging/proof/real/tip_sft_path/checkout` and checked on CPU, no GPU, no launch:

- `python -m halo.cli launch sft <recipe> --dry_run` execs the checkout's `scripts/training/sft.py` (sha256 `77ce469efdbdd446…`, identical to 12fac07e).
- `train_with_gate.py --resolve-only` prints the same path.
- The tip `sft.py` calls `resolve_vlm_run(..., text_only_model=..., checkpoint_probe=...)` and does not pass `vlm_checkpoint=`.
- Config parse (use_cpu) and data load of the local round-1 jsonl: 2275 train / 47 test. No model weights loaded. Evidence: `halo-staging/proof/real/tip_sft_path/evidence.json`.

`run.sh` stage `train` now goes through `competition/repro/train_with_gate.py`, which resolves that same `sft.py` and installs a **fail-fast health gate** (`competition/interp_env/sft_health_gate.py`, thresholds in `competition/configs/sft_health_gate.yaml`). After the first 3 optimizer steps (configurable 3–5) it requires a finite, falling loss, peak GPU memory ≤ 64 GiB (R1 smoke 50.9 GiB + 25%, rounded up), and ≤ 72 s/step (R1 mean 47.6 s/step × 1.5, rounded up). A failed check aborts training (exit 2) and, if `MODAL_APP_ID` is set, runs `modal app stop --yes`. CPU unit tests: pass, NaN, rising loss, OOM-ish memory, slow step — 16 new tests, 190 passed / 1 skipped in `interp_env`. `run.sh --dry-run` passed. No Modal launch, no $0.35 smoke, no repeats.

## 3. Steps

### A. Package content
| # | Step | Tag |
|---|---|---|
| A1 | **DONE 5 Dec (commit below).** Import the interp environment into `competition/interp_env/` (`interp/{toy,tools,scorer,solver_r1,loop,iprotocol}.py`, `eval/run_eval.py`, `scripts/r1_score.py`, `scripts/r1_leak_check.py`, held-out targets), then check it has no secrets | FREE |
| A2 | **DONE 5 Dec:** eval is `competition/interp_env/eval_interp.py` (no separate eval.sh), `run.sh` is real with `--dry-run`. Original plan: Write `competition/repro/eval.sh` (one command, one GPU, base and adapter arms, 3 seeds) and the real `run.sh`; test the logic with the mock fixtures (`interp/mocks.py`) | FREE |
| A3 | Stage the dataset folder for HF (jsonl plus `cards/DATASET_CARD.md`) and the adapter folder (plus `cards/MODEL_CARD.md`), locally | FREE |
| A4 | Fill the manifest: title, description, notes, limitations, `builds_on`, `agents`, `extra`. Run `lint_submission.py` and `check_manifest.py` (in `/workspace/halo-pkg/tools`) | FREE (Jerry answers `builds_on`, partner tracks, agent disclosure) |
| A5 | Draft the writeup text (what, why, method, results, reproduce, third-party materials, team lead, "Platforms used": Modal for all GPU jobs) | FREE |
| A6 | Trajectories: decide whether to attach; if so, scan with `trufflehog filesystem`, then compress | FREE, Jerry decides |
| A7 | Pull the adapter off the Modal volume (`checkpoint-52`) to the box. No compute, but it is a Modal call | GO |

### B. GPU spend (nothing launches without Jerry's explicit go, verified in Andrej's transcript)
| # | Step | Cost, from real billing | Tag |
|---|---|---|---|
| B1 | **Repeats:** 2 more passes over the 30 held-out targets, both arms, to reach 3 per side | Still **not approved**. Prior estimate ~**$3.49** is low if the trained deadline is lengthened: R1 trained already missed 700 s (6 skipped). The 5 Dec 1-target unbatched eval took 220.9 s. Price a longer deadline before asking. | GPU$ |
| B2 | **GPU dry-run at the tip** | **DONE 5 Dec**, cap $0.58. Billed **$0.4874** (08:00 hour possibly not closed). LoRA targets and PEFT/logit checks passed; tip SFT steps did not run (section 2b). | done |
| B3 | 2048-cap base-only ladder (approved, cap $6) | **Finished.** v1 $2.9218; v2 ap-S91pwVXS7DCFCgtCZjHS9X billed **$4.7928**. | done |
| B4 | Retrain round 1 (only if the HF adapter can't be fetched, or the tip changes the result) | Round 1's SFT billed $3.5380 (2,474 s wall) | GPU$, not planned |
| B5 | Regression check (chat NLL, MMLU) is already done for round 1: NLL 1.151 to 1.115, MMLU 78.5 to 77.0. A rerun is not needed. | Billed $0.4115 | not planned |

Spend so far, from the ledger: round 1 $6.7338, ladder v1 $2.9218, ladder 2048 $4.7928, tip test B2 $0.4874 (hour possibly open). Halo GPU total about **$30.80** excluding 30 Nov. B1 (repeats) is still not approved.

### C. Jerry-owned
| # | Step | Tag |
|---|---|---|
| C1 | HF account or org name and a write token; pick the adapter and dataset repo names; dataset license | JERRY |
| C2 | GitHub: `gh` login with the `workflow` scope; run `competition/setup.sh` (private copy `halo-private`, public fork, install the `halo-competition` App with "Only select repositories") | JERRY |
| C3 | Push this branch to the private copy early; the App records the first sighting about every 30 minutes | JERRY |
| C4 | Upload the adapter and dataset to HF **private** first; make them **public before the cutoff**; cards must say they are for the White Circle Halo Competition | JERRY |
| C5 | Publish the writeup on an HF Space or Lovable, open without sign-in | JERRY |
| C6 | X post linking the writeup; the URL goes in `finetune.post` | JERRY |
| C7 | Acknowledgment line (handle, date) in `SUBMISSION.md`, team lead handle, partner tracks | JERRY |
| C8 | Set `final_review: true` in the last commit and push it to the public fork. Only on Jerry's word, after reading section 7 of the manifest | JERRY |

## 4. Dated checklist (UK time, proposed)

- **Sat 5 Dec (today):** CPU dry-run done. 2048 ladder billed $4.7928. B2 GPU tip test ran under a $0.58 cap (section 2b, $0.4874). B1 (3-repeat eval) is still not approved.
- **Sun 6 Dec:** C1 and C2 (accounts, `setup.sh`, App). A1 to A3 and A7 (after a go).
- **Mon 7 Dec:** A4, A5. B2 is done. If B1 is approved, run it alone with a stated cap and a longer trained-arm deadline than 700 s. C3: first push to the private copy. C4: upload to HF as private.
- **Tue 8 Dec:** Fold the B1 and 2048-ladder results into the manifest and writeup. Run the full `run.sh` and `eval.sh` once from a clean clone (after the spend go). A6 if wanted.
- **By Sun 13 Dec 19:59 UK (T-12h):** Freeze the content, C4 public, C5 writeup, C6 X post, and **push the final commit** with `final_review: true` (C8). Checks: `grep TODO` returns 0, both linters pass, no file over 10 MB, no secrets, HF repos public in a logged-out browser.
- **Sun 13 Dec 19:59 UK to Mon 14 Dec 07:59 UK:** Buffer only (12 h). Fixes only; push nothing new after the buffer starts.
- **Mon 14 Dec 07:59 UK:** final cutoff; nothing may be pushed to GitHub or HF after it.

## 5. Decisions needed from Jerry (via Andrej)
1. Ship round 1 as a negative result, or hold the package until there is something better.
2. B2 is done ($0.4874 of a $0.58 cap). B1 (repeats) is still open; do not treat the old $3.49 figure as a hard quote until the trained-arm deadline is re-priced.
3. C1 and C2 owners and timing.

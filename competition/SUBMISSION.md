# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->
<!-- DRAFT alternative candidate around GRPO checkpoint-50. The round-1 lock is intact (competition/LOCK.md,
competition/submission.r1.lock.yaml). Jerry-only fields (HF ids, public fork, writeup, X post, team lead,
final_review, Best-use Modal, agent model name) stay as TODO in the manifest. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (pinned revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, the same value as extra.model and extra.model_revision in submission.yaml)
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none <!-- TODO(Jerry): modal? Same value as partner_tracks. -->
- Team lead: @jerrydjin
- Branch of the public fork that holds the final code: submission

## What changed and why

We post-train Inkling-2-Mini with Halo offline GRPO (`scripts/training/grpo/offline.py`, LoRA r16/α32, 50 steps) on 311 non-degenerate groups (1,244 rows) taken from base-Mini S1 traces (`finetune.generated_with` lists thinkingmachines/Inkling-2-Mini). The candidate adapter is checkpoint-50 on volume halo-runs (`/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50`; file hashes in `competition/ckpt50/pins.json`). This is a draft alternative to the intact round-1 lock, not a replacement of it.

## Result

Headline, also `result.baseline` / `result.value`: 100 fresh L3-full items, seeds 400000–400099, one H200, 2048 new tokens, effort 0.1, T=1.0, frozen scorer, one sample per seed per arm. Success (finished and scorer-ok) 24 of 100 for the same-run base and 35 of 100 for the adapter. Finish 29 of 100 vs 46 of 100. Paired differences +17 and +11 percentage points. Median finished tokens 1564 vs 1221. Correct-when-finished counts 24 (of 29) vs 35 (of 46). McNemar exact two-sided p and Newcombe intervals are in `competition/ckpt50/FACTS.json` and in `notes` (finish p=0.002316, success p=0.043285).

Context only (not the headline): E0 greedy, 30 items, seeds 20000–20029, finish 11 vs 15 of 30 and success 8 vs 10 of 30.

Every headline point is in `result.points` of the manifest. CPU reproduction of the committed screen records: `python3 competition/ckpt50/reproduce_screen.py`.

## Results (honest summary; locked submission = checkpoint-50, L3@2048)

Decision: Jerry, 2026-12-08 23:41 UK: "Keep checkpoint-50, no more spend". The submission is the offline-GRPO adapter **checkpoint-50**, evaluated on the single-step L3 task at 2,048 new tokens (the target chosen on 2026-12-08 11:24 UK; see `round2/COMPETITION_CONSTRAINTS.md`, "Decision: the submission targets L3 single-turn at 2,048"). Later follow-on arms did not beat it on a confirmed fresh-seed test, and none replaces it.

| comparison | seeds | success | paired diff | McNemar exact p (two-sided) | outcome |
|---|---|---|---|---|---|
| ckpt-50 vs base, judged path (L3-full, 2,048 tokens, effort 0.1, T=1.0, 1 sample per seed) | screen 400000-400099, n=100 | 35/100 vs 24/100 | +11.0 pp, paired Newcombe 95% [1.38, 20.39] | 0.043 | headline; finish 46 vs 29 (p=0.002316) |
| FULL multi-turn tool task @2048, ckpt-50 vs base (official eval_interp) | 20000-20029, n=30 | 1/30 vs 1/30 | 0 | 1.000 | no measurable effect |
| FULL arm (a) scripted-expert SFT from ckpt-50 | 20000-20029, n=30 | 0/30 (base 1, ckpt-50 1) | - | - | negative |
| FULL arm (b) DAgger-1 | dev60, n=60 | 3/60 (base 4/60, ckpt-50 3/60) | - | 1.0 vs both | negative |
| FULL arm C curriculum GRPO (exploratory A3, ckpt-141) | FULL dev60, n=60 | 5/60 (base 4/60, ckpt-50 3/60) | - | 1.0 vs base, 0.69 vs ckpt-50 | negative: strict beat yes, minimum >= 8 no |
| L3 arm A (on-policy GRPO, grpo_r2) vs ckpt-50 | dev60, n=60 | 2/60 vs 23/60 | - | - | collapsed (truncated samples plus a brevity bonus taught early stopping) |
| L3 arm A2 (masked-truncation GRPO), a2_s40 vs ckpt-50 | dev60, n=60 | 25/60 vs 23/60 | - | - | dev-only pick |
| L3 arm A2 a2_s40 vs ckpt-50, fresh screen | 400120-400219, n=100 | 46/100 vs 41/100 (base 23/100) | +5.0 pp, 95% [-5.8, +15.6] | 0.473 | NOT confirmed |
| L3 arm A2 a2_s40 vs ckpt-50, 300-seed ship eval | 360000-360299, n=300 | 125/300 vs 118/300 (as observed) | +2.33 pp, 95% [-3.38, +8.02] | 0.494 | halted on budget: PARTIAL, no ship decision |

Notes on the last row: the preregistered decision script was never run. The first-run records cover all 300 seeds, but a2_s40's last 32-item chunk of block 1 was cut by the run's deadline (30 items time-cut and counted unfinished), which biases against a2_s40. On the 268 complete-case seeds the result is a2_s40 114 vs ckpt-50 108 (+2.24 pp, 95% [-3.67, +8.12], p 0.539). The pooled 400-seed analysis was not computed. Details: `round2/pivot/ship300/STATE.md`, `round2/pivot/ship300/PREREG_SHIP300.md` (Amendment 1), `round2/pivot/ship300/out/PARTIAL_ship300.json`. Sources for the other rows: `competition/ckpt50/FACTS.md`, `round2/fullcap/RESULT_FULL_2048.md`, `round2/fullswing/NEGATIVE_RESULT_FULLSWING.md`, `round2/pivot/FORCED_STOP_ROUND_LOG.md` (13.q, 13.m).

The judged path is `competition/l3_eval/l3_eval.py` (transformers + PEFT). A clean-checkout smoke of it reproduced the screen's adapter generations byte for byte (46 finished / 35 success, `round2/l3smoke/SMOKE_RESULT.md`).

### TL-20 follow-up: L3@2048 over 3 sampling passes, and a general-capability check (HF Jobs, 2026-12-09)

Same 100 items (seeds 400000-400099) and the same judged path (`competition/l3_eval/l3_eval.py`, unmodified; a seed-shift wrapper runs passes 1 and 2), 2,048 new tokens, effort 0.1, T=1.0. Pass 0 is the committed screen. Prereg: `round2/hf_jobs/PREREG_HF_JOBS.md` (commit `8dacdad4`, committed before any run). Results: `round2/hf_jobs/results/RESULTS_HF_JOBS.md` (commit `d612f938`).

| pass | ckpt-50 success | base success | diff | McNemar exact p (two-sided) |
|---|---|---|---|---|
| 0 (screen) | 35/100 | 24/100 | +11 pp | 0.043 |
| 1 | 42/100 | 22/100 | +20 pp | 0.0005 |
| 2 | 36/100 | 23/100 | +13 pp | 0.035 |
| mean over 3 passes | 37.67 (range 35-42, SD 3.79) | 23.0 (range 22-24, SD 1.0) | +14.67 pp | ckpt-50 ahead in 3 of 3 passes |

The preregistered claim rule holds: the mean difference is > 0 and ckpt-50 beats base in at least 2 of 3 passes, so "the gain holds across seeds".

General-capability check (our proxy for the judges' unknown general check), ckpt-50 vs base under identical settings, paired 95% bootstrap CI:

| task | n | ckpt-50 | base | diff | 95% CI |
|---|---|---|---|---|---|
| IFEval | 48 | 0.875 | 0.896 | -2.08 pp | [-12.5, 8.33] |
| GSM8K | 48 | 0.958 | 0.958 | 0.0 pp | [0.0, 0.0] |
| MMLU | 96 | 0.875 | 0.833 | +4.17 pp | [1.04, 8.33] |
| Tool use (BFCL) | 48 | 0.917 | 0.875 | +4.17 pp | [-6.25, 14.58] |
| Macro | | 0.906 | 0.891 | +1.56 pp | [-2.34, 5.47] |

Preregistered regression threshold: a task is FLAGGED if its paired difference is <= -10 pp; it is a CLEAR DROP if flagged and the 95% CI upper bound is < 0; the macro is FLAGGED if <= -5 pp. Result: **PASS**. No task is flagged, there is no clear drop, and the macro is not flagged.

Caveat: with only 48-96 items per task, this rules out a large regression, not a small one. The IFEval CI reaches -12.5 pp, so a drop of that size is not excluded.

HF Jobs spend for TL-20 (all jobs, including CPU preflights): $13.33 of the $25 cap (HF credit balance $170.00 -> $156.6657).

### Evidence add-on (HF Jobs, 2026-12-10): bigger general check, and tokens per solved task on vLLM (ckpt-50 vs base)

Source: `round2/hf_jobs/eff/evidence/EVIDENCE_ADDON_RESULTS.md`.

**Bigger general-capability check** (624 items: IFEval 240, GSM8K 96, MMLU 192, tool use 96; same harness and threshold as TL-20). ckpt-50 minus base, paired 95% bootstrap CI:

| task | n | ckpt-50 | base | diff | 95% CI |
|---|---|---|---|---|---|
| IFEval | 240 | 0.8875 | 0.9208 | -3.33 pp | [-7.08, +0.42] |
| GSM8K | 96 | 0.9896 | 0.9896 | 0.00 pp | [0.00, 0.00] |
| MMLU | 192 | 0.8594 | 0.8906 | -3.12 pp | [-6.25, -0.52] |
| Tool use (BFCL) | 96 | 0.8333 | 0.9271 | -9.38 pp | [-15.62, -4.17] |
| Macro | | 0.8924 | 0.9320 | -3.96 pp | [-5.89, -2.16] |

Against the TL-20 preregistered threshold (task flagged at <= -10 pp, clear drop if also CI upper < 0, macro flagged at <= -5 pp): **PASS**, no task flagged, no clear drop, macro not flagged. Plainly: the point estimates are negative on three of four tasks and the macro CI is entirely below 0, so there is a small general-capability cost relative to base, clearest on tool use (-9.38 pp, CI entirely below 0). This larger check supersedes the small TL-20 check above (macro +1.56 pp) as the better estimate.

**Tokens per solved task on vLLM** (base, then merged ckpt-50, one server at a time, same flags; L3-full seeds 420000-420299, 300 items, 2,048 max tokens, T 1.0, effort 0.1, one sample per item):

| | solved | total generated tokens | mean tokens per item | tokens per solved task |
|---|---|---|---|---|
| base | 70/300 | 564,196 | 1,880.7 | 8,059.9 |
| ckpt-50 | 120/300 | 496,958 | 1,656.5 | 4,141.3 |

Tokens per solved task ratio ckpt-50 / base 0.514 (95% CI 0.407-0.635); mean tokens per item ratio 0.881 (0.852-0.908); success +16.67 pp, paired Newcombe 95% [10.85, 22.33]; throughput about equal (3,973 vs 4,007 tok/s). What this supports: on this vLLM setup ckpt-50 solves more items and spends fewer generated tokens per solved task than base ("better and shorter"). It does not show "same accuracy, fewer tokens", and it is one engine and one sample per item. Note: seeds 420000-420299 were used for this ckpt-50 vs base measurement, so they are no longer untouched for any future confirm.

## Efficiency (candidate framing, not a claim yet; existing screen records only)

The track page says a win can be efficiency: "A good example: **train a model to use fewer or lighter tool calls.** Performance on the eval you chose stays the same, while the model uses fewer tokens and less compute" (`round2/official_sources/notion_ft_post_training/post_training_426c3dbe.md`:42), and "If you claim fewer tokens, fewer tool calls, or lower latency, we measure them on the same serving setup" (same file:103). From the committed n=100 screen records (`round2/pivot/screen100/out/records.json`), single-step L3, no tools:

| measure | ckpt-50 | base |
|---|---|---|
| finished within 2,048 tokens | 46/100 | 29/100 |
| truncated at 2,048 | 54/100 | 71/100 |
| mean generated tokens, all 100 items (truncated items count 2,048) | 1,690.8 | 1,887.3 |
| median generated tokens, finished items | 1,221 | 1,564 |
| median generated tokens, the 23 items both arms finished | 1,214 | 1,543 (ckpt-50 shorter on 16 of 23) |

Reading: ckpt-50 finishes more often and its finished answers are shorter, so it uses fewer generated tokens on average. But success is also higher (35 vs 24), so this is not the page's "same performance, fewer tokens" case; it is "better and shorter". Caveat: truncated items are counted at the 2,048 cap, and the latency or serving-setup measurement the judges would run has not been done. Whether to present this as an efficiency claim is Jerry's call.

## How to reproduce

`run.command`, `finetune.command` and `eval_command` are invoked through an interpreter (`python -c ...`). The inlined script is `competition/repro/any_commit.sh`, byte-identical in all three commands (checked by the dry run); only the arguments after it differ. `run.command` passes `run --stage eval --adapter jerrydjin/inkling-2-mini-halo-grpo-ckpt50 --repeats 3`: it execs `bash competition/repro/run.sh` in eval-only mode, the 3-pass L3@2048 eval (`competition/l3_eval/l3_eval.py`) of the published ckpt-50 adapter versus base. It does not train, so it fits the judges' 30-minute budget; the adapter is the public Hub repo jerrydjin/inkling-2-mini-halo-grpo-ckpt50. `finetune.command` passes `run --stage all`: the full GRPO repro of ckpt-50, which checks the committed GRPO data (round2/pivot/grpo/data/grpo_offline_dataset.jsonl, 311 groups, sha256 161305c0...) and config (round2/pivot/configs/grpo-pivot-mini-lora.yaml, sha256 a56487d4...), trains with Halo's offline GRPO entrypoint (seed 42, max_steps capped at 50, health gate on), then runs the same L3@2048 eval on the adapter it trained. The ckpt-50 training run took 514 s on one H200. `eval_command` passes `eval ...` and runs `python competition/l3_eval/l3_eval.py` directly. Both dry runs (`... run --dry-run`) need no GPU and import no torch, and write only under $OUT / $HALO_OUT (default /tmp/halo-grpo-ckpt50), outside the repository tree. On the Halo base commit the same command is a no-op (BASE_COMMIT_NOOP). The hooks are not the source of `result.value` in this draft.

The command that reproduces the cited screen numbers from committed `records.json` (CPU, no Modal) is:

```bash
python3 competition/ckpt50/reproduce_screen.py
```

GPUs: 1 (H200) for the original screen and for training, already run. Train logging is off (`report_to: none`). End-to-end minutes for a single official rerun were not measured; `run.minutes` is null.

## What it builds on

tolani007/halo branch `work` (https://github.com/tolani007/halo/tree/work): public read of Mini offline-GRPO knobs (offline GRPO, LoRA r16/α32). No code was copied. Same string as `builds_on` in the manifest.

## Limits

One sample per seed per pass, L3-full only (the headline screen is pass 0; two more sampling passes and a general-capability check were run afterwards, see the TL-20 section above), not the 30-target full-task eval used in the R1 lock. Correct-when-finished is slightly worse on the adapter (35/46 vs 24/29). The unpaired success interval includes 0; the cited interval is paired. E0 n=30 missed the prereg finished gate by one (15/30). A live GPU re-run of the screen is not in this package. The adapter is public at jerrydjin/inkling-2-mini-halo-grpo-ckpt50; the dataset repo is jerrydjin/inkling-2-mini-halo-grpo-groups, and the same training file is committed here at round2/pivot/grpo/data/grpo_offline_dataset.jsonl. Training rows are base Mini S1 traces, not a teacher API. The environment is a toy. Forced-stop follow-on work is a parallel worker and is not this candidate. Jerry decided on 2026-12-08 23:41 UK to keep checkpoint-50 as the submission (no more spend); the R1 lock snapshots stay intact for the record. The 300-seed ship eval of a2_s40 was halted on budget (partial, see Results).

- Efficiency shot (HF Jobs, 2026-12-09, preregistered `round2/PREREG_EFFICIENCY_SHOT_20261209T1635Z.md`): GRPO from ckpt-50 with a length-aware reward to cut tokens was a negative result: both trained checkpoints collapsed on dev60 (checkpoint-160 0/60, checkpoint-265 0/60 vs ckpt-50 23/60, degenerate non-terminating text), so no confirm ran and the submission stays ckpt-50; details in `round2/hf_jobs/eff/NEGATIVE_RESULT_EFFICIENCY_SHOT.md`.
- Short retry (HF Jobs, 2026-12-10, prereg amendment B): mixed-only A2 recipe, 60 steps, binned length reward. No collapse (no guard tripped), but every checkpoint used MORE mean tokens than ckpt-50 on the 30 fresh dev seeds (c40 +3.3%, c20 +9.6%, c60 +14.0%); no confirm run; see `round2/hf_jobs/eff/NEGATIVE_RESULT_EFFICIENCY_SHOT.md` section 9.
- Bigger general check (624 items): passes the preregistered regression threshold, but the macro is -3.96 pp, 95% CI [-5.89, -2.16], and tool use -9.38 pp [-15.62, -4.17]: a small general-capability cost relative to base.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @jerrydjin, 2026-12-13 <!-- TODO(Jerry): @github-handle, YYYY-MM-DD -->

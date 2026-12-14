# Competition constraints (official sources only)

Fetched **2026-12-06 16:25 UTC** (= 16:25 Europe/London) with curl. Copies and sha256s: `round2/official_sources/` (`SHA256SUMS.txt`).
Sources used (S-ids), nothing else:

| id | source | copy |
|---|---|---|
| P | Competition page, markdown: https://whitecircle.com/halo/competition.md (HTML https://whitecircle.com/halo/competition gives the same text) | `whitecircle_com_halo_competition.md`, `..._html_text.txt` |
| T | Terms (last updated Nov 26, 2026): https://whitecircle.com/halo/competition/terms.md | `whitecircle_com_halo_competition_terms.md` |
| R | `competition` branch README: https://github.com/whitecircle/halo/blob/competition/README.md (branch tip `70cd62be9e925056afac9b8fa005bb72573079f8`, committed 2026-12-06T02:58:32Z) | `upstream_competition_README.md` |
| A | same branch, `AGENTS.md` | `upstream_competition_AGENTS.md` |
| M | same branch, `competition/submission.yaml` (the manifest template) | `upstream_competition_submission.yaml` |
| D | same branch, `agent-docs/models/inkling2.md` | `upstream_agent-docs_models_inkling2.md` |

Not reachable / not fetched: Discord (Terms 12.1 says amendments may be published there; the FAQ says "You will find additional track-specific requirements if accepted"). No URL failed. **No judges' eval harness is published**: the branch's `competition/` folder holds only `SUBMISSION.md`, `relaxed_repeats.py`, `setup.sh`, `submission.yaml` (GitHub contents API, same date).


## Key question: who fixes the eval?

**The official sources do not fix the eval task, the number of turns, or the tokens per turn.** Each entrant defines those through their own `eval_command` (and states the measurement in `result.conditions`). Official quotes:

- Manifest template, line 112: `eval_command: ""      # ONE command that scores a model. We run it on the base model and on yours, 3 seeds.`
- Manifest template, lines 66–67: "Your own numbers. Ours are the ones that count; if they are far from yours, we ask you to fix the submission before we score it."
- Manifest template, line 77: `conditions: ""    # anything else that fixes the measurement: batch size, context length, sampling settings`
- AGENTS.md, line 136: "The eval is one command that scores a model, with numbers for the base model and for the trained one."
- Competition page: "Best Inkling post-training: Use Halo for post-training Inkling on a task of your choice."

No official text names a required task, turn count, or per-turn cap (searched P, T, R, A, M). Track-page "Track Rules" (Terms 2.4) were not published in any fetched file; if they exist only on Discord they are **UNKNOWN** here. A different entrant (e.g. tolani007) may therefore pick its own task and metric; that is consistent with the quotes above.

## Key constraints

| constraint | official text (exact) | source | status |
|---|---|---|---|
| Judged per-turn token cap | none | P, T, R, A, M | **UNKNOWN** (searched all six for "token", "512", "per turn", "max"; the only sampling wording is M `result.conditions`: "anything else that fixes the measurement: batch size, context length, sampling settings", i.e. the participant states it) |
| Judged total token cap | none | same | **UNKNOWN** |
| Number of turns | none | same | **UNKNOWN** |
| Reasoning effort / temperature at judging | none | same | **UNKNOWN** |
| Which eval the judges run | "`eval_command: ""      # ONE command that scores a model. We run it on the base model and on yours, 3 seeds.`" (M, line 112). "The eval is one command that scores a model, with numbers for the base model and for the trained one." (A:136). "`repeats: null     # how many times you measured each side. At least 3.`" (M:75). "Your own numbers. Ours are the ones that count; if they are far from yours, we ask you to fix the submission before we score it." (M:66-67) | M, A | **Ours, via our `eval_command`**, on base and on our model, 3 seeds. How the "3 seeds" are passed: UNKNOWN |
| Fresh / hidden items | "Training data must not overlap the eval: the judges check for exact and near duplicates, test on fresh items and run a general check for regressions." (A:138; R:117 says the same without "regressions"). "Final standings are determined by runs performed after the submission deadline, including runs on hidden data, and may differ from the leaderboard." (T 7.2) | A, R, T | Stated. What "fresh items" means for a custom env (new seeds? our eval_data?) and what the regression check is: **UNKNOWN** |
| Judging of ft tracks | "In other Tracks, White Circle and the relevant Partner assess Submissions against the criteria stated on the Track page, and White Circle reruns leading recipes to verify that they are reproducible." (T 7.1). "Each Track is subject to the technical rules published on its page, including the base model, hardware, metric, limits, submission format and validity criteria (the “Track Rules”)." (T 2.4) | T | The only ft-inkling text on the page is "Best Inkling post-training: Use Halo for post-training Inkling on a task of your choice" (P). Criteria and limits **UNKNOWN** |
| Allowed base model | Track `ft-inkling` = Thinking Machines / "Inkling" (R, Tracks table). "Whatever the track, write the model's Hub ID in the manifest as `model` under `extra`" (A:55). D documents `thinkingmachines/Inkling-2-Mini` as an Inkling family member trained on one card | R, A, D | Which Inkling variants count: **UNKNOWN** (no list). Halo version: "Use the version of Halo specified in the Track Rules" (T 4.2); R pins `pip install whitehalo==1.3.0` |
| Adapter format | "`checkpoint: ""        # HuggingFace repo with your checkpoint or adapter. Private while you work; make it public for your final submission.`" (M:105-106). "Nothing of ours can read a private HuggingFace repository, so a private model or dataset is judged as missing." (A:137) | M, A | Format beyond "checkpoint or adapter on HF": **UNKNOWN** |
| Size limits | "A file over 10 MB is left out of the copy, and the files you change should stay under 100 MB together. Link checkpoints and datasets; do not commit them." (R:243). "No secret is in the repository or its history, no file is over 10 MB, and the changed files stay under 100 MB together." (A:217). Trajectory archive "under 10 MB can be committed" (M:149) | R, A, M | Repo limits stated. Model/dataset size limits on HF: **UNKNOWN** |
| Allowed data and teachers | "You may build on existing open-source code, models and datasets and on your own prior work, provided that their licenses permit such use. You must attribute all third-party materials and list the models and datasets used, including their versions." (T 4.2). "You may use AI tools, including tools for which Partners provide Credits." (T 4.3). `generated_with: []    # models that generated the data, each as "<service>: <model>"` (M:111). "Credit other people's published work in `builds_on`. You are scored on what you add." (R:267) | T, M, R | No teacher/model is forbidden in any text found. Any track-specific data rule: **UNKNOWN** |
| Track rules, ft + partner | "**Post-training (`ft-*`):** post-train a model with Halo so it gets measurably better at something useful. Your code, data and model have to be public by the final submission. Your training data must not overlap your eval" (R:117). "A project of either kind can also win a best-use prize from a partner. If your project uses Modal, Baseten, Nebius Token Factory, OpenRouter, Firecrawl, Lovable or White Circle, list them in `partner_tracks` ... and in the "Platforms used" section of your writeup" (R:121). "A partner platform counts only if it is in `partner_tracks`, in section 6 of the manifest and in the writeup's "Platforms used" section, with what ran there and how much." (A:142) | R, A | Stated |
| Required artifacts | "Your submission is your final code in your public fork, with two files filled in: `competition/submission.yaml` ... `final_review: true` ... `competition/SUBMISSION.md`" (R:248-251). Before cutoff: writeup on HF Space or Lovable, open without sign-in, address in `writeup` (R:255); "make your HuggingFace model and datasets public, with cards that say they are for the White Circle Halo Competition. Post about the project on X with a link to your writeup ... `finetune.post`" (R:256). "Some tracks judge how you worked with agents ... `trajectories`" (R:277); "If you used agents and don't submit your trajectories, you're not in those tracks." (M:143). Full list A:210-218 | R, A, M | Stated |
| Deadline | **Official deadline: Dec 13, 11:59 PM PT = 14 Dec 07:59 UK (07:59 UTC).** This is final. Sources: Notion track page N-PT:148 (`round2/official_sources/notion_ft_post_training/post_training_426c3dbe.md`, archived with sha256 in that folder's `SHA256SUMS.txt`), the 3 Dec Discord move relayed by Jerry, and upstream PR #444. T 4.1: "before the submission deadline stated on the Competition Page. Late Submissions will not be accepted." | R, A:37, P, T | Recorded 2026-12-08 23:50 UK. The earlier README text "Dec 10, 11:59 PM CET" is pre-move text and is superseded. Push buffer: push the final commit by T-12h, i.e. **13 Dec 19:59 UK**. Finish Jerry's publish steps early anyway. Organisers: halo@whitecircle.ai (R:281). |
| Compute limits | "Credits are limited and are granted while supplies last." (T 3.1). "Credits may be used solely for work on the Competition." (T 3.2). Per-person amounts: "Credit amounts per person aren't published" is **not** official text; P only lists totals ("$5M total in compute and API credits") | T, P | Per-participant amount: **UNKNOWN**. No cap on our own spend is stated |
| Rerun budget / hardware | "We run this from a clean checkout on the public Halo image, on a single node ... Apart from retraining and evaluating a model, the whole rerun has 30 minutes. In that time your command runs at least twice on the base commit and twice on yours, so keep it to a few minutes." (M:47-49). `gpus: 1           # GPUs it needs, 1 to 8, on one node`; `hardware: ""      # GPU type you measured on: H100 | H200 | B200 | B300 | RTX 6000 PRO. You are ranked per type.` (M:59-60). "every result is rerun on the organizers' hardware" (P); which GPU: **UNKNOWN** | M, P | Time allowed for our `eval_command` itself ("retraining and evaluating a model" is excluded from the 30 minutes): **UNKNOWN** |
| Rerun environment | "The rerun has no tokens and installs nothing ... so download only public models and data and turn logging off (--report_to=none)." (M:51-52) | M | Stated |


## Our judged per-turn cap (ex ante; committed before any cap-curve result)

Written **2026-12-06 16:33 UK** (Europe/London = UTC+0), **before any FULL-eval cap-curve result was run or read**. The git commit that first adds this section is the record; its SHA is filled on that commit's first line in `round2/PREREG_FULL_CAP_CURVE_20261206T163317Z.md` immediately after the commit (same push, no curve work in between).

**The judged per-turn cap we will put in `eval_command` is 2,048 new tokens.** Chosen ex ante for continuity with the preregistered screen evidence (the n=100 L3-full screen and the GRPO E0 runs were at 2,048). This is our choice under `eval_command`, not an official competition number.

Caps **1,024** and **4,096** are a secondary sensitivity curve only. We will report whatever they show in the writeup. **They are never used to move the judged cap.**

Rationale (Andrej, 2026-12-06): a rule that picks the cap where the base model's finish rate (or correct-when-finished) plateaus would pick the cap where the budget stops binding, which defeats an efficiency framing by construction. That plateau rule was considered and is **not** adopted.

## What follows for the 512 / 2048 question

No official text sets 512 or 2048 tokens per turn, or any cap. 512 is the default of our own `eval_interp.py` (`--cap` default 512), reached through our own `eval_command`, which the judges say they run. So the judged cap is whatever our `eval_command` sets (plus UNKNOWN track-page criteria and the hidden "fresh items"). Source of the earlier statement "judged eval is 512/turn": repo-internal (prereg), not official. Source of "2048 is the requested fixed budget": **not found** in the repo, commit history or the session transcripts available to me.

## Mapping: past results vs the judged conditions

Reference for "judged": (J-doc) the official text above fixes only "our `eval_command` on base and trained model, 3 seeds, fresh items"; (J-manifest) what our manifest's `eval_command` actually runs today = `competition/interp_env/eval_interp.py`: FULL multi-turn tool task, 4 tool rounds + claim, 24 tool calls, 512 new tokens/turn, T=1.0, top_p 1.0, effort 0.1, `stop_frac` 0.9, `--repeats 3 --seed 0`, targets 20000-20029. Caps are not official rules, so "differs" means "differs from J-manifest".

| result | ran under J-manifest? | what differs |
|---|---|---|
| R1 lock eval (base 1/30, ckpt-52 0/30) | Closest (same protocol; round-1 script, not `eval_interp.py` end to end) | one pass per arm, not 3; trained arm hit a 700 s deadline (6 targets skipped, 16 cut mid-turn); `eval_interp.py` was only run on 1 target (0/1) |
| SFT E0 (S2 rerun, ckpt-42, 10/30 vs 11/30 finished) | No | single-step L3-full ladder item, not FULL; cap 2048; greedy T=0; one pass; no `stop_frac`; base row was the frozen greedy ladder row |
| Effort probe (base, effort 0.2, 0/30) | No | base only; effort 0.2; greedy; single-step L3-full; 2048 budget but cut by wall clock at 561 tokens (time-cuts, not a cap test) |
| Mistral probe (2/15 solved) | No (not an eval of our model) | OpenRouter `mistralai/mistral-large-4-0`, effort "high", FULL-style L4 claim assembly, max_tokens 2048 per call, train seeds 100700+, data-source probe |
| GRPO E0 n=30 (15/30 vs 11/30 finished; 10 vs 8 success) | No | single-step L3-full; 2048; greedy T=0; one pass; no `stop_frac`; seeds 20000-20029 (same as the R1 targets) |
| ckpt-50 100-seed screen (46 vs 29 finished; 35 vs 24 success) | **No** | single-step L3 ladder item, not FULL/tool protocol; 2048 not 512; 1 sample per seed not 3 repeats; no `stop_frac`; fresh seeds 400000-400099 (consistent with "fresh items"); same T=1.0, effort 0.1, base model, PEFT adapter. $0 re-read of its records: finished within **512** tokens 0/100 adapter and 0/100 base; within 1,024: adapter 10 (5 correct), base 3 (3 correct) |
| Forced-stop pilot | No | base-model sampling with a forced end-of-thinking after a 1,000-1,800 token prefix, max_tokens 64, T=1.0, k=4; a mechanism probe, not an eval protocol a judge could run |
| grpo50 / combined50 dev30 | No | E0 harness: single-step L3-full 2048, effort 0.1, T=1.0, 1 sample, seeds 20000-20029 (reused dev seeds, not fresh); three arms one load |
| fix50 stop-token probe | No | forward passes only (next-token P(end-of-thinking)), no sampling, no score |
| fix50 dev60 (fix50 9/60 vs ckpt-50 23/60 success) | No | same as dev30 but seeds 20000-20059, two arms |

Consequence: none of the ckpt-50 evidence was measured under what our manifest's `eval_command` executes. The manifest draft currently pairs `result.conditions` (L3-full, 2048) with an `eval_command` that runs the 512/turn FULL protocol; those two disagree and need one fix before any submission (Jerry's choice: change `eval_command` to the L3 screen at 2048, which is allowed because the cap is ours to set, or re-measure ckpt-50 under the FULL protocol).

## Judged-condition check (the $2 run): NOT run

There is no existing single-command script that runs `eval_interp.py` on Modal for base vs ckpt-50. R1's launchers (`/workspace/halo-staging/scripts/modal_r1.py` etc.) are R1-specific, so a run needs a new launcher and a CPU preflight, which the parent asked to skip under the usage limit. Cost estimate for one repeat, both arms, one load: about $1.7-2.0 (R1: ~8 min base + 11+ min trained per pass at 0.001414 $/s), which is at the $2 edge, and the 700 s R1 deadline shows the trained arm may not finish in time. Left as a next step. No Modal call was made; spend for this task: $0.

## Decision: the submission targets L3 single-turn at 2,048 (Jerry, 2026-12-08 11:24 UK)

**Jerry decided at 2026-12-08 11:24 UK** (card answer verified by the parent agent): the submission targets the **single-step L3 ladder item at 2,048 new tokens** (L3@2048), not the FULL multi-turn tool task.

Decision source: Jerry (owner), 2026-12-08 11:24 UK. This is our choice of what our `eval_command` runs; no official text fixes the eval task or cap (see "Key question" above). It matches the ex-ante judged cap of 2,048 recorded above.

Rationale:
- The confirmed fresh-seed screen (n=100, seeds 400000-400099, L3-full, 2,048 new tokens, effort 0.1, T=1.0) shows ckpt-50 ahead of base: success 35/100 vs 24/100 (Wilson 95% [26.4, 44.7] vs [16.7, 33.2]; paired exact McNemar p = 0.043285; paired Newcombe 95% [1.38, 20.39] pp) and finish 46/100 vs 29/100 (Wilson [36.6, 55.7] vs [21.0, 38.5]; p = 0.002316; paired Newcombe [6.84, 26.6] pp).
- The FULL@2048 run (2026-12-08, official `eval_interp`, seeds 20000-20029, 1 repeat) shows **no measurable effect**: success 1/30 vs 1/30, finish 27/30 vs 27/30, paired McNemar p = 1.000. The 2,048 cap never bound there (longest turn 762 base / 505 adapter tokens). Details: [`round2/fullcap/RESULT_FULL_2048.md`](fullcap/RESULT_FULL_2048.md), raw records in `round2/fullcap/cap2048_20261208/`.

Consequence for the manifest (`competition/submission.yaml`): `eval_command` now runs the L3@2048 eval, `competition/l3_eval/l3_eval.py --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --seeds 3` (the ckpt-50 screen harness, vendored and CPU-checked; 3 sampling passes, pass 0 = the screen). `result.conditions` declares the single-step L3 task, max 2,048 tokens, effort 0.1, T=1.0, 3 seeds. Result figures are the screen above. `limitations` records the FULL@2048 result. The R1 lock snapshots are untouched. Not proven: a GPU run of the new entrypoint (no GPU work in this task).

## "3 seeds": how the judges pass a seed or repeats (checked 2026-12-08, official sources in `round2/official_sources/`)

Official text, submission manifest template, `finetune.eval_command` comment (`upstream_competition_submission.yaml` line 112):
> `eval_command: ""      # ONE command that scores a model. We run it on the base model and on yours, 3 seeds.`

Other official mentions of seeds/repeats concern the `result` block the entrant fills in, not a mechanism the judges use to pass a seed:
- `upstream_competition_submission.yaml` lines 75-76: `repeats: null     # how many times you measured each side. At least 3.` and `seed: null`.
- `upstream_competition_AGENTS.md` line 78: "Measure the base commit and the change in the same job, with the same seed and data, at least three times each."
- README line 117 and AGENTS line 138: the judges "test on fresh items" (a separate fresh-item check).

**Verdict: no mechanism stated.** No official text says whether the judges pass a seed or a repeat count through a placeholder, an environment variable, or a `--seed`/`--repeats` argument. The `SEED`/`REPEATS` environment handling in our own `competition/interp_env/eval_interp.py` is our code, not an official statement.

**Consequence:** keep the current reading. `eval_command` runs `competition/l3_eval/l3_eval.py --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --seeds 3`: the same 100 L3-full items (seeds 400000-400099) with 3 sampling passes (pass 0 = the screen's generation seeds 100, 101, 102; later passes offset by 1,000). The judges' fresh-item check is separate. No code change.

## Judge inference path for a submitted checkpoint (checked 2026-12-08 12:30 UK)

Question: which engine do the judges use to run a submitted checkpoint/adapter (HF/peft, or vLLM)?

- Official sources in `round2/official_sources/` (competition README, AGENTS, submission template, terms, page) say the judges rerun `eval_command`: template `finetune.eval_command` comment, "ONE command that scores a model. We run it on the base model and on yours, 3 seeds." They do not name an inference engine.
- The `whitecircle/halo` `competition` branch (`origin/competition`) holds only `competition/{SUBMISSION.md, relaxed_repeats.py, setup.sh, submission.yaml}`; no judge eval harness.
- The Inkling 2 model page (`upstream_agent-docs_models_inkling2.md`, "Serving a saved adapter") describes vLLM serving of saved adapters for training rollouts, and says a saved adapter "is not the form the server loads": it keys modules by the live tree (`model.language_model.layers.N.self_attn.q_proj.linear`) where vLLM reads release names (`model.llm.layers.N.attn.wq_du`), and `export_engine_adapter.py` converts it. That is about rollout serving, not a statement about judging.

**Verdict: UNKNOWN.** No official text states the judge inference path.

Evidence from the other worker (grpo_r2, local commit `047a44b3`/`ad83563f`): vLLM 0.35 refuses the ckpt-50 LoRA: "expected target modules in {'wo_ud', 'wk_dv', 'wv_dv', 'wr_du', 'wq_du', 'attn_sink_proj', 'gate_attn'} but received ['model.language_model.layers.0.self_attn.k_proj.linear', ...]". HF/peft applies it: ckpt-50 vs base mean |dlp| 0.138 per token (`grpo_r2/out/hfscore/hf_score.json`).

Our `eval_command` (`competition/l3_eval/l3_eval.py`) serves through `run_eval.load_generate` = transformers + PEFT (`PeftModel.from_pretrained`, base arm = `disable_adapter()`), not vLLM. It therefore applies the adapter, and its clean-checkout smoke reproduced the screen exactly (see below). If the judges instead load the submitted adapter in vLLM, the shipped Halo-keyed adapter would be refused. Because the path is UNKNOWN, a release-named (engine) export of ckpt-50, or merged weights, is the mitigation; **not yet produced**: `export_engine_adapter.py` needs `triton` and a base-config read, not available in the local CPU venv, and no on/off log-prob gate through vLLM has been run. Not done in this task.

## Official Notion track pages (archived 2026-12-08 23:46-23:48 UTC = 23:46-23:48 UK)

Source folder: `official_sources/notion_ft_post_training/` (see its `ARCHIVE.md`). Pages: **N-PT** = Post-training track page (`post_training_426c3dbe.md`, sha256 `9b1b45d3ad37d2612abd03b4780ad0af0cb8b4463755fd2656123bd5a6ce36f0`); **N-HS** = How to submit (`how_to_submit_81f7.md`, sha256 `137651f169a9fd8f1c4e6da6f17cc7d507ec2390339b02a52bf0a6ec29af9707`); **N-PR** = Prizes (`prizes_81ed.md`, sha256 `77eaa4ebc87c4cc65143ef82bcbee578193ea3537fa916bde3a443bbabd373b5`). All three are complete (0 unloaded blocks; the last section of each is present). Quotes below are exact text of the markdown rendering; Notion page mentions render as ‣. Line numbers refer to the markdown files.

This replaces the earlier "track-page criteria ... UNKNOWN" (top of this file): the track page exists and is archived.

### Goal and what is judged

| item | exact quote | source |
|---|---|---|
| Goal | "**Goal:** post-train a model with Halo so it gets **measurably better at something useful**. The task, data, and evals are up to you." | N-PT:3 |
| Judge the result | "In similar competitions built around a single fixed private eval, we've seen a lot of cheating and hacking, and modern coding agents make a fixed benchmark easy to game. So **we judge the result itself.**" | N-PT:40 |
| Efficiency as a valid win | "A good example: **train a model to use fewer or lighter tool calls.** Performance on the eval you chose stays the same, while the model uses fewer tokens and less compute, and anyone can check that." | N-PT:42 |
| Efficiency claims are measured | "1. **Efficiency claims.** If you claim fewer tokens, fewer tool calls, or lower latency, we measure them on the same serving setup for the base model and yours." | N-PT:103 |

### What a submission includes (N-PT:51-60)

"A fine-tune submission includes:"
- "**The checkpoint or adapter**. **Make it public for your final submission.**" (N-PT:55)
- "**The training recipe:** Halo config, seed, and the command you ran + any modifications you have made." (N-PT:56)
- "**The full training dataset and the code that generated it**, including which models generated it or harnesses." (N-PT:57)
- "**Trajectories of your agent** if you were using one." (N-PT:58)
- "**Your eval:** code, data, and **one command that scores a model**, plus your numbers for the base model and for yours." (N-PT:59)
- "**The writeup**, public on your HuggingFace Space or on Lovable, plus a **post on X** linking to it. See What goes in your writeup in ‣." (N-PT:60)

"You submit your final code with `competition/submission.yaml` and `competition/SUBMISSION.md` in your public fork before the cutoff." (N-PT:51)

Open source: "By your final submission, everything is public:" training code/configs/data generation code/trajectories/eval code -> public fork; datasets and model -> HuggingFace Hub, "public at your final submission"; writeup -> HF Space or Lovable, no sign-in; post -> X (N-PT:64-70). "Write a proper model card and dataset card: what the data or model is, how it was made, the license, and a link to your writeup." (N-PT:87)

### What the judges do with a submission (N-PT, "What we do with your submission", in this order)

1. "**Rerun your eval.** We run your command on the base model and on your checkpoint, with the same sampling settings and 3 seeds. The numbers have to match what you reported, within noise." (N-PT:98)
2. "**Fresh items.** We make new eval items of the same kind that nobody has seen, from your eval's generator if it has one, and otherwise we write them ourselves. We rerun the base model and yours on them. The gain has to hold there too. This catches a model fit to its own eval." (N-PT:99)
3. "**Contamination check.** We look for exact and near-duplicate overlap between your training data and both your eval and the fresh items." (N-PT:100)
4. "**General check.** We run a short fixed set on the base model and yours: instruction following, general knowledge, math, and tool use. A clear drop in any of them costs points. A large drop disqualifies." (N-PT:101)
5. "**Data review.** We read a random sample of 100 training rows and check that the data is what the writeup says it is, and where it came from." (N-PT:102)
6. "**Efficiency claims.** If you claim fewer tokens, fewer tool calls, or lower latency, we measure them on the same serving setup for the base model and yours." (N-PT:103)
7. "**Retrain.** For the **top 5 in each track**, we retrain from your recipe and seed on our compute, then rerun steps 1 and 2. The result has to reproduce." (N-PT:104)

"How we run your eval": "**Everything must work on the public Halo image.**" ... "**The limit for everything except retraining and evaluating the model is 30 minutes**, then it's a hard cut." (N-PT:109-110)

### Scoring (N-PT, "How we score")

| Criterion | Points |
|---|---|
| **Objective result** on your eval and on the fresh items, as we measured it | 35 |
| **Usefulness** | 20 |
| **Data and evals** make sense and drive the result | 20 |
| **Writeup** | 25 |

"Rankings are based on the overall quality of the submission." Usefulness: "does the model get measurably better at something people care about?" (N-PT:121-128)

### Deadline

- N-PT:148: "**Deadline:** Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)."
- N-HS deadline table: PT Dec 13, 11:59 PM; UTC Dec 14, 7:59 AM; CET Dec 14, 8:59 AM.
- **Official deadline: Dec 13, 11:59 PM PT = Dec 14, 07:59 UK (07:59 UTC).** Sources: Notion track page N-PT:148 (`round2/official_sources/notion_ft_post_training/post_training_426c3dbe.md`, archived with sha256 in that folder's `SHA256SUMS.txt`), the 3 Dec Discord move relayed by Jerry, and upstream PR #444. The README's Dec 10, 11:59 PM CET is pre-move text and is superseded. Finish Jerry's publish steps early anyway.

### Submission mechanics (N-HS)

- "Before the cutoff, **push your final code to your public fork, with `competition/submission.yaml` and `competition/SUBMISSION.md` filled in** and `final_review: true` set." (N-HS:26)
- "If you forget to push to your public fork, we judge the latest commit on any branch of your private repo, from our logs, but it gets **no writeup points**." (N-HS:75)
- "**Public code and a public writeup are strict conditions for a prize.** Winners pass an ID check before payout." (N-HS:213)
- Checklist: "**It uses Halo.** No Halo, no prizes." (N-HS:219); "**Your trajectories are attached**, with secrets removed." (N-HS:226); "**No secrets in the repo,** including in the commit history." (N-HS:228)
- Writeup must cover: what you did and why; method; results; how to reproduce; third-party materials; "Team lead: @your-github-handle"; Platforms used (N-HS:129-137). "**Every writeup must have a “Platforms used” section.**" (N-HS:145)

### Prizes (N-PR)

"Every one of the 22 tracks pays:" 1st **$5,000**, 2nd **$3,000**, 3rd **$1,000**; partner special prize for Thinking Machines: "$7k, $5k, $3k in Tinker credits". Best projects overall: $30,000 / $15,000 / $10,000. "**Winners have 14 days** after we ask to:" confirm eligibility and complete identity verification; send tax forms (W-9 or W-8BEN) and payment details; make the winning submission public and publish a short write-up of the approach (N-PR:78-81). "**Ties:** the earlier submission wins. In judged tracks, the prize may be split instead." (N-PR:82)

### Requested quotes: found or not

| requested | found? |
|---|---|
| "post-train a model with Halo so it gets measurably better at something useful" | yes, N-PT:3 (the page bolds "measurably better at something useful") |
| "we judge the result itself" | yes, N-PT:40 |
| efficiency (fewer tokens or tool calls) as a valid win | yes, N-PT:42 and N-PT:103 |
| "What a submission includes" requirements | yes, N-PT:53-60 |
| deadline, judging criteria, prize terms | yes, N-PT:148 / N-HS; N-PT "What we do..." and "How we score"; N-PR |

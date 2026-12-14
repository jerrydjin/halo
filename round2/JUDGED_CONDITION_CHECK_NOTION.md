# Judged-condition check against the official Notion track pages (package ad96ab01), 2026-12-08 ~23:55 UK, $0

> **Deadline update (2026-12-08 23:50 UK):** Official deadline: **Dec 13, 11:59 PM PT = Dec 14, 07:59 UK (07:59 UTC)** (Notion track page N-PT:148, the 3 Dec Discord move relayed by Jerry, upstream PR #444). The Dec 10, 11:59 PM CET dates below are pre-move text and are superseded. Finish Jerry's publish steps early anyway.

Sources: `round2/official_sources/notion_ft_post_training/` (Post-training N-PT, How to submit N-HS, Prizes N-PR) and the new section of `round2/COMPETITION_CONSTRAINTS.md`. The earlier `round2/JUDGED_CONDITION_CHECK.md` is kept as it was (it predates the L3@2048 switch).
Checked: `competition/submission.yaml`, `competition/SUBMISSION.md`, `competition/cards/*`, `eval_command`, `competition/PUBLISH_CHECKLIST.md`. The locked choice (checkpoint-50, L3@2048) and all results are unchanged.

## Requirement by requirement

| # | official requirement (source) | our package | status |
|---|---|---|---|
| 1 | checkpoint or adapter, public for the final submission (N-PT:55) | adapter ckpt-50 on the Modal volume; HF id is a placeholder; vLLM export in git | **needs Jerry** (HF publish) |
| 2 | training recipe: Halo config, seed, command + modifications (N-PT:56) | `finetune.recipe` / `run.config` = `round2/pivot/configs/grpo-pivot-mini-lora.yaml` (seed 42 in it); `finetune.command` inlined | met (seed is in the config, not a separate manifest field) |
| 3 | full training dataset and the code that generated it, incl. generating models (N-PT:57) | `finetune.dataset` placeholder; `dataset_code: round2/pivot/`; `generated_with` = Inkling-2-Mini; dataset file in git | **partly**: dataset HF publish needs Jerry |
| 4 | trajectories of your agent if you were using one (N-PT:58; N-HS Trajectories) | `trajectories: []`; agents used (Grok Bot, Claude Code) | **gap**: N-HS says if agents were used and no trajectories are submitted, "we ask you to clarify this in the submission". No clarification text exists. Jerry decides whether to attach trajectories or add a clarification. |
| 5 | eval: code, data, one command that scores a model, numbers for base and ours (N-PT:59) | `eval_command` = l3_eval.py --seeds 3; `eval_data` = screen seeds; result baseline 0.24 / value 0.35 | met |
| 6 | writeup public on HF Space or Lovable + post on X (N-PT:60) | `writeup: ""`, `finetune.post` TODO | **needs Jerry** |
| 7 | model card and dataset card: what it is, how made, license, link to writeup (N-PT:87) | drafts exist; license unconfirmed; writeup link was missing | **partly**: writeup-link placeholder added now ($0); license and URLs need Jerry |
| 8 | rerun your eval, 3 seeds, numbers match within noise (N-PT:98) | reported repeats: 1 (one sample per item). Clean-checkout smoke reproduced pass 0 adapter generations byte for byte; passes 1-2 never ran (smoke was cut by its $4 cap) | **risk**: our numbers are one sampling pass; the judges run 3 passes. Documented in `result.conditions`. No fix at $0 except stating it; a 3-pass run costs GPU money (not allowed now). |
| 9 | fresh items: the gain has to hold there too (N-PT:99) | ckpt-50 vs base on other fresh seeds exists in later runs (e.g. the A2 fresh screen 400120-400219: ckpt-50 41/100 vs base 23/100; the 300 ship seeds 360000-360299 include ckpt-50 118/300) | supportive evidence, not a judges' fresh set; see note below |
| 10 | contamination check (N-PT:100) | training seeds 300005-300939, asserted disjoint from E0/HELDOUT/FROZEN/ladder items; ship/screen seed reports exist | met for our records |
| 11 | general check: instruction following, general knowledge, math, tool use; a large drop disqualifies (N-PT:101) | no general-capability check was run for ckpt-50 | **gap / risk**, cannot be fixed at $0 without GPU |
| 12 | data review of 100 training rows (N-PT:102) | dataset card describes provenance (base-Mini S1 traces) | met in docs |
| 13 | efficiency claims measured on the same serving setup (N-PT:103) | we make no efficiency claim; token data exists (see SUBMISSION.md "Efficiency") | optional framing, Jerry's call |
| 14 | retrain top 5 from recipe and seed (N-PT:104) | recipe + seed 42 available | met |
| 15 | everything works on the public Halo image (N-PT:109) | clean-checkout smoke of eval_command ran (pass 0) | met for the eval path as far as tested |
| 16 | public fork with manifest and SUBMISSION.md, final_review true (N-HS:26) | not pushed to a public fork; final_review false | **needs Jerry** |
| 17 | deadline (N-PT:148) | checklist said "Dec 10, 11:59 PM CET" | **fixed**: checklist now gives the Notion deadline Dec 13, 11:59 PM PT = Dec 14, 07:59 UK, the earlier README date is superseded |

## Fresh-seed evidence for ckpt-50 vs base (existing records, $0)
- A2 fresh screen, seeds 400120-400219, n=100: ckpt-50 41/100 vs base 23/100 success (`round2/pivot/FORCED_STOP_ROUND_LOG.md` 13.m).
- Ship seeds 360000-360299, n=300, as observed: ckpt-50 118/300 (`round2/pivot/ship300/out/PARTIAL_ship300.json`; base was not run there).
These are our own fresh-seed checks, not the judges' fresh items.

## Efficiency: candidate framing (existing records only)
Screen records `round2/pivot/screen100/out/records.json`: mean generated tokens over all 100 items ckpt-50 1,690.8 vs base 1,887.3; median finished tokens 1,221 vs 1,564; on the 23 items both finished, median 1,214 vs 1,543 (ckpt-50 shorter on 16/23); truncated at 2,048: 54 vs 71. Success is also higher (35 vs 24), so it is "better and shorter", not the page's "same performance, fewer tokens". No claim is made in the manifest.

## Fixes made at $0 in this task
- SUBMISSION.md: "How to reproduce" no longer says the eval hook runs `eval_interp.py`; it names `l3_eval.py` and flags the stale on-disk `any_commit.sh`.
- SUBMISSION.md: new "Efficiency (candidate framing)" section with the numbers above.
- Cards: writeup-link placeholder added to the model and dataset cards.
- PUBLISH_CHECKLIST.md: deadline corrected/annotated; new Jerry items (trajectories clarification, card license + writeup link, efficiency framing decision, general-check risk).

## Not fixed (needs Jerry or money)
- HF publish of adapter and dataset, writeup URL, X post, public fork, final_review, agents[0].model, team lead.
- Trajectories or a clarification statement.
- 3-pass rerun and general-capability check (GPU cost).

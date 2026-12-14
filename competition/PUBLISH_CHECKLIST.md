# Publish checklist (TL-2, $0 packaging). Locked submission: checkpoint-50, L3@2048

Jerry, 2026-12-08 23:41 UK: "Keep checkpoint-50, no more spend". Nothing on this list has been done by the agents. Cutoff: **Official deadline: Dec 13, 11:59 PM PT = Dec 14, 07:59 UK (07:59 UTC).** Sources: Notion track page N-PT:148 (`round2/official_sources/notion_ft_post_training/post_training_426c3dbe.md`, archived with sha256 in that folder's `SHA256SUMS.txt`), the 3 Dec Discord move relayed by Jerry, and upstream PR #444. The README's Dec 10, 11:59 PM CET is pre-move text and is superseded. Finish Jerry's publish steps early anyway. Push nothing after it, to GitHub or to Hugging Face.

## Already prepared (in the private repo, branch `submission-skeleton`)

- Manifest `competition/submission.yaml` and `eval_command` point at the checkpoint-50 adapter. The adapter's HF id is the placeholder `TODO-HF-ORG/TODO-ADAPTER-NAME` (in the `eval_command` arguments and in `finetune.checkpoint`).
- Results and limitations text in `competition/SUBMISSION.md` (section "Results") and in the manifest `limitations`.
- Card drafts: `competition/cards/MODEL_CARD.md` (checkpoint-50), `competition/cards/DATASET_CARD.md` (offline-GRPO groups), `competition/cards/DATASET_CARD.round1.md` (round-1 SFT data, for the record).
- Export note: `competition/EXPORT_NOTE.md` (PEFT adapter plus the vLLM release-name export).

## Jerry's remaining TODOs

1. **HF model repo (adapter).** Create `<hf-org>/<adapter-name>`, upload the PEFT adapter (`adapter_model.safetensors` sha256 `11c18727...2598`, `adapter_config.json`) and, in a subfolder `vllm_release_names/`, the vLLM export (sha256 `493f037c...b10a`). Add `README.md` from `cards/MODEL_CARD.md`. Make it **public**. A private repo is judged as missing.
2. **HF dataset repo.** Upload `round2/pivot/grpo/data/grpo_offline_dataset.jsonl` (sha256 `161305c0...d6935e8a`) with `cards/DATASET_CARD.md`. Make it public. Confirm the license line in both cards.
3. **Swap the adapter placeholder.** Replace `TODO-HF-ORG/TODO-ADAPTER-NAME` in `eval_command` (and in `competition/l3_eval/README.md`), `finetune.checkpoint`, and `<hf-org>/<dataset-name>` in `finetune.dataset`. Replace nothing else inside the base64 blobs.
4. **Public fork, GitHub App, branch.** Push the final code and the filled manifest to the public fork (`git push public <branch>`), install/enable the competition GitHub App, and name the branch in `competition/SUBMISSION.md` ("Branch of the public fork that holds the final code"). The judged version is the last commit the public fork holds at the cutoff on that branch.
5. **Writeup URL.** Publish the writeup (HF Space or Lovable, open without sign-in) and put its address in `writeup`. It must cover what you did and why, method, results, reproduction, third-party materials, "Team lead: @handle" and "Platforms used".
6. **X post.** Post about the project with a link to the writeup; put the post address in `finetune.post`.
7. **Manifest fields only you can fill:** `agents[0].model` (the model name to disclose), `partner_tracks` / section 6 (only if entering Best-use Modal; Modal ran every GPU job), team-lead GitHub handle and acknowledgment date (`SUBMISSION.md`, "Acknowledgment").
8. **`final_review: true`** in the final submitted commit, only on your word.
9. Decide whether the merged-weights artifact (Modal volume only) is also uploaded; it is not needed for the judged transformers + PEFT path.

## Checks to rerun after the swap (local, CPU only)

```bash
python3 competition/ckpt50/reproduce_screen.py                 # screen numbers, byte-identical
python3 competition/l3_eval/l3_eval.py --adapter TODO-HF-ORG/TODO-ADAPTER-NAME --seeds 3 --dry-run   # CPU re-score of the committed screen records; prints DRYRUN_OK even with the placeholder (a real GPU run refuses it)
python3 -m pytest competition/l3_eval/test_l3_eval.py
```

## New items from the official Notion track pages (added 2026-12-08, see `round2/JUDGED_CONDITION_CHECK_NOTION.md`)

10. **Trajectories.** `trajectories: []` although coding agents were used. Either attach agent trajectories (secrets removed, uploaded to a public HF repo, listed in `trajectories`) or add a clarification in the submission, as How to submit asks.
11. **Cards.** Confirm the license line and add the writeup URL to both cards (placeholder added).
12. **Efficiency framing.** Decide whether to present ckpt-50's token/finish data as an efficiency gain (numbers in `SUBMISSION.md`, "Efficiency"). It is "better and shorter", not "same performance, fewer tokens".
13. **Risks we cannot remove at $0.** The judges rerun the eval with 3 seeds (our reported numbers are 1 sampling pass) and run a general-capability check (instruction following, general knowledge, math, tool use) that we never ran for ckpt-50.

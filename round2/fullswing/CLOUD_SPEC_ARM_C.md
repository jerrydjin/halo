# Cloud spec: FULL arm C (curriculum GRPO). Code + CPU tests only: no secrets, no Modal launches, no spend.

Rules: round2/fullswing/PREREG_ARM_C_CURRICULUM_20261208T1715Z.md (read it first); scope round2/fullswing/ARM_C_SCOPE.md.
Reuse, do not fork: round2/pivot/grpo_r2/{modal_r2_sample.py, r2_sample_stage.py, convert_adapter.py, merge_adapter.py, modal_r2_merge.py,
modal_r2_hfscore.py, compare_lp.py, build_r2_groups.py}, round2/pivot/forced_stop_train/{fs_offline_grpo.py, fs_stage.py, configs/fs-grpo-r2-from-ckpt50.yaml},
competition/interp_env/{loop.py, eval_interp.py, scorer.py, eval_metrics.py, toy.py}, round2/fullswing/{full_eval_lib.py, modal_full_eval.py,
summarize_dagger_dev60.py, build_sft_data.py (RESERVED, leak check)}. Do not change any existing kind, literal or behaviour (arms a/b, grpo_r2).
New files go under round2/fullswing/armc/ (package dir with __init__.py), with tests round2/fullswing/armc/test_*.py.

## Part 1: seeds + levels (armc/seeds.py)
Level gate sets: C1 {OR}, C2 {OR, AND}, C3 {AND, OR, AND_NOT}, gate = toy.GATES[seed % 3]. Train pool 620000-620599, level-dev pool
630000-630299, both minus the collisions listed in the prereg (recompute with build_sft_data's reserved_hashes plus (600000,600243),
(610013,610073); assert the lists equal the prereg's). stage_seeds(stage, used) -> first 60 unused train seeds of the level; levdev_seeds(stage, used)
-> first 30 unused level-dev seeds. Persist used seeds in armc/out/seeds_used.json. Tests.

## Part 2: vLLM FULL multi-turn rollout stage (armc/rollout_stage.py + armc/modal_armc_rollout.py)
- A loop.run-compatible gen backed by a vLLM OpenAI server serving MERGED weights (reuse r2_sample_stage's launch_vllm_merged/complete). Prompt
  rendering MUST be byte-identical to eval_interp's HF path at --effort 0.1 (use eval_interp's own render/chat-template code and the staging
  tokenizer; send token ids). Sampling T 1.0, top_p 1.0, max_tokens 2048 per turn, the same stop as eval_interp. Test (CPU, tokenizer-only):
  rendered ids for a 3-turn transcript equal eval_interp's rendering.
- Modes: `trunk` (one official episode per seed), `branch` (for each trunk state r: k = 4 next-turn samples, each rolled out to the end by the same
  policy), `levdev` (trunk only, for TWO merged weight dirs in sequence, one server each). Outputs on the volume /mnt/halo/fullswing/armc/<stage>/<mode>/:
  records.json (loop.run records), result.json (counts, tokens, wall, est spend).
- Modal: one GPU function per mode with literal timeouts: trunk+branch fused in one function `rollout` (T_FN 1,300 s, H200, cap (1300+100) x
  0.001414 = $1.98), `levdev` (T_FN 450 s, cap $0.78). Spend guard like run_guarded: stop at (cap - $0.36) / rate, write result.json first.
  CPU `preflight` on the same image: imports, render-equality check, seeds, literals. --merged-dir and --expect-merge-sha arguments (refuse unless
  MERGE_DONE.json names the adapter sha). The pi_1 merged dir = /mnt/halo/pivot/r2_merged/ckpt50 (adapter sha 493f037c...).

## Part 3: groups + reward (armc/build_groups.py, CPU)
From branch records: group = (state prefix pre-rendered as the prompt string, 4 next-turn texts as completions, 4 rewards). Reward per prereg
section 3.3, with scorer.score on each rollout's final claim: R = (comps_ok + fn_ok + reproduced) / 3; no claim, truncated or malformed = 0;
no distractor term. Drop all-equal groups. Write rows in exactly the pre-rendered format fs_offline_grpo / build_r2_groups use (same columns),
plus stats.json (mixed fraction, groups per turn, reward histogram, trunk success = calibration for the C0-easy switch). Tests incl. reward on
crafted claims and format equality with an r2 group row.

## Part 4: train + merge wiring (armc/modal_armc_train.py, armc/configs/armc-grpo.yaml)
- Train: fs_offline_grpo with --init-adapter = the stage's policy adapter (stage 1: ckpt-50 path + sha; later: the previous stage's output dir,
  sha passed and checked), config = copy of fs-grpo-r2-from-ckpt50.yaml with dataset = the stage's rows, max_steps <= 30 (min(30, groups / 8)),
  output_dir /mnt/halo/checkpoints/interp-armc-s<stage>-lora. Same health gate as grpo_r2. T_FN 1,300 s, cap $1.98. After training: HF on/off
  log-prob gate (fsw_train_lib.logprob_check with effect_min 0.02, against the stage's init adapter) on 2 fixed completions from the rows.
- Merge for the next stage: reuse convert_adapter.py + merge_adapter.py via modal_r2_merge's function body (CPU), parametrized by adapter dir/sha and
  output dir /mnt/halo/fullswing/armc/merged_s<stage>/; and the strength gate (modal_r2_hfscore + the vLLM 1,024-token score + compare_lp strength
  ratio, rule r in [0.8, 1.2] and CI contains 1). Parametrize, don't copy, and keep grpo_r2's literals and tests unchanged.
- CPU preflights for every new entrypoint. Tests for literals.

## Part 5: final dev60 + verdict
- Eval kind `cdev60` in full_eval_lib.DAGGER_KINDS-style table (new ARMC_KINDS): adapter root = the final stage adapter dir passed by --adapter-root
  among an allowed list (/mnt/halo/checkpoints/interp-armc-s{1,2,3}-lora), --expect-sha required, arms trained, blocks dev60, T_FN 2900, cap $4.25.
- summarize_armc_dev60.py = summarize_dagger_dev60.py with arm name "curric" (reuse by parametrizing; same rule items 1-3e), plus success by gate.

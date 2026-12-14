# ckpt-30 / ckpt-40 evaluation: STATE

16:3x UK 10 Dec 2026. Approval: Jerry, own words, 16:31 UK: "Yes, test ckpt-30/40 within the $110 cap." Cost to be quoted before launch. Phase 1 is $0.
State at start: tip 0b55cf91 = halo-private/submission-skeleton; hf jobs ps: nothing running; balance $79.16603, spent $77.4997 of $110, open caps 0.

## Step 1: existence proof -> ckpt-30 DOES NOT EXIST. STOPPED, nothing launched, $0 spent.
Source run: pivot offline GRPO (round2/pivot/configs/grpo-pivot-mini-lora.yaml, Modal app ap-SxnXAV5D34gaskEeFlxUGR), 50 steps, saves every 10 steps with save_total_limit: 2. The run log (round2/pivot/grpo/run/grpo_stdout.txt) shows saves at checkpoint-10, -20, -30, -40, -50; the trainer's rotation then kept only the last two.
Read-only listing (modal volume ls, no compute) of volume halo-runs, checkpoints/interp-pivot-grpo-lora/ at 16:3x UK:
  checkpoint-40, checkpoint-50, log      <- no checkpoint-10, -20 or -30
Other places checked: HF bucket jerrydjin/halo-tl20-eval (adapter/ has only ckpt50), HF account (no other adapter repos), the box (only /workspace/halo-staging/proof/real/ckpt50/checkpoint-50 and an unrelated s2 checkpoint-42), the other checkpoints/interp-* dirs on halo-runs (different runs).

ckpt-40 exists (halo-runs:checkpoints/interp-pivot-grpo-lora/checkpoint-40):
  README.md 5,244 | adapter_config.json 1,249 | adapter_model.safetensors 15,471,984 | chat_template.jinja 6,868 | processor_config.json 461 | scheduler.pt 1,465 | tokenizer.json 26,178,777 | tokenizer_config.json 2,924 | trainer_state.json 70,723 (global_step 40 of 50, epoch 0.2572)
  adapter_config.json sha256 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 = byte-identical to ckpt-50's (r16, alpha32, same targets, base revision fcd43a42...).
  adapter_model.safetensors sha256 cbba8c93e0d4c3d3d0c1592d1bef361057f6fa033432487a5e9e5320d52a19ea (same size as ckpt-50's, different weights; ckpt-50 is 11c18727...).
  Not yet in the HF bucket (only on the Modal volume): to use it, it must be copied to the bucket at $0 (CPU download, 15 MB upload).
Retrievable only for ckpt-40. ckpt-30 would need the 50-step run retrained to step 30 (not the same artifact; a retrain with the same seed is not guaranteed bit-identical) and is out of scope of the approval.
Per the brief ("If either is missing, stop and report"): no dry run, no prereg, no cost table were written; reported to the parent for a decision.

## Decision (Jerry/parent, 16:35 UK): option 1, ckpt-40 only; ckpt-30 DROPPED (missing, rotated out by save_total_limit 2). Read-only Modal listing and a data download approved. No launch in this task: phase 1 only, then STOP.

## Step 2: ckpt-40 copied to the private bucket at $0 (CPU download from the Modal volume, upload via hf buckets cp), sha256 verified by downloading it back
jerrydjin/halo-tl20-eval  adapter/ckpt40/adapter_config.json 1,249 B   sha256 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 (= ckpt-50's)
jerrydjin/halo-tl20-eval  adapter/ckpt40/adapter_model.safetensors 15,471,984 B   sha256 cbba8c93e0d4c3d3d0c1592d1bef361057f6fa033432487a5e9e5320d52a19ea
(volume copy, local copy and bucket round trip all give these hashes). ckpt-50 at adapter/ckpt50 untouched.

## Step 3: code, pack, dry run, prereg, cost table (16:5x UK 10 Dec). Nothing launched, $0 spent. STOP after phase 1.
Code (ab7b5d62, 5cf24dbe): adapter_select.sh (sha pins for ckpt50 and ckpt40; refuses anything else, incl. ckpt30), job_entry.sh / eff_job_entry.sh use it, eff_target_job.py (arms ckpt50, ckpt40, base-if-time; refuses used seed blocks), eff_c3040_stats.py, launcher presets c40-general-a / c40-general-b / c40-target (need --autorecharge-off-confirmed citing "ckpt-40"), general_check.py one-arm branch now also writes scored_items.jsonl, analyze_general.py, tests (eff/tests: 22 pass).
Code pack built by eff_pack.py from 5cf24dbe, NOT uploaded: 300 files, PACK_MANIFEST.json sha256 86576274068bc551132ce16e8fa4e4216f6a0160cdcab07c2a6a863e1f079ac1.
DRYRUN_OUTPUT.txt: all sections pass (pins, launcher argv and guard verdicts, general_check --dry-run A and B, real_run replay one-arm with exact output files, analyzer stand-in reproduces macro -3.96 vs base and exactly 0 vs ckpt-50, target items + twin, ship rule cases).
PREREG.md and COST.md written. Caps $17.3264 total; worst case cumulative $94.8261 of $110; balance after caps $61.8396 vs floor $46.67.
Spend unchanged: $77.4997 of $110, balance $79.16603, open caps 0, hf jobs: nothing launched by this task.
Gate: guard refuses launch until --autorecharge-off-confirmed is given (Jerry must confirm HF auto-recharge is OFF).

## Step 4: LAUNCHES (Jerry 17:57 UK 10 Dec: "Go, auto-recharge is still off"; launched with --autorecharge-off-confirmed "ckpt-40 go per Jerry 17:57 UK 10 Dec ...")
Code pack uploaded to bucket code/5cf24dbe3a75e53f80275715a0dfab9d541fffc3 (PACK_MANIFEST sha256 86576274...ac1; 5 key files re-downloaded and hashes match). Launch order: target, general-a, general-b. NEVER relaunch an existing job.
- c40-target  job 6b1ae8751d2c2e31c0b1a62f  launched 17:59 UK, COMPLETED in 8m48s. balance before 79.16603, after 78.416033 (real cost $0.7500; ledger books the cap $3.4153). arms ckpt50 and ckpt40 DONE (300/300). Base arm: verdict STOP_server_not_ready (vllm.log empty, base never started; optional arm; NOT retried, no retry authorised). Outputs: bucket out/eff/eff-c40-target_6b1ae8751d2c2e31c0b1a62f/, local /workspace/eff_work/ckpt3040/results/target.
  ckpt50 121/300 solved, ckpt40 118/300, McNemar p 0.8043, rule target_ok true.
- c40-general-a job 6b1aeb317e960a4a6333b04d  launched 18:11 UK, running (batches of ~525 s, 7 batches expected, ends about 19:10 UK). balance before 78.416033. Timeout 6300 s, cap $8.8298.
- c40-general-b NOT launched yet (launch only after general-a finishes and balance is read; then collect out/general_<jobid>/).
Resume recipe: hf jobs ps -a; eff_launch.py balance/status/settle; collect with hf buckets sync out/general_<job id>; analyze with ckpt3040/analyze_general.py (--new-a, --new-b dirs from the jobs, --ref-dir round2/hf_jobs/eff/evidence/general, --data-dir /tmp/hfdata_c3040, --target results/target/target_result.json); write RESULTS.md; push with /workspace/eff_work/push_ff.sh.
- c40-general-a job 6b1aeb317e960a4a6333b04d COMPLETED 57m58s (18:11 to 19:09 UK); GENERAL_ONE_ARM_DONE, 336 rows scored in the job. balance before 78.416033, after 73.499386 (real cost $4.9166; ledger books cap $8.8298). Output bucket out/general_6b1aeb317e960a4a6333b04d/, local results/general_a.
- c40-general-b job 6b1af9c47e960a4a6333f868 launched 19:14 UK 10 Dec (balance before 73.499386; timeout 3600 s, cap $5.0813). Do NOT relaunch. Collect out/general_6b1af9c47e960a4a6333f868/ when COMPLETED, then analyze + RESULTS.md.

## Step 5: all three jobs COMPLETED, analysis done ($0), 19:4x UK 10 Dec. LAUNCH NOTHING MORE.
- c40-general-b job 6b1af9c47e960a4a6333f868 COMPLETED 21m16s. balance before 73.499386, after 71.66606 (real $1.8333).
- Real spend: target $0.7500 + general-a $4.9166 + general-b $1.8333 = $7.49997 (balance 79.16603 -> 71.66606). Cumulative $84.9996 of $110; floor $46.67 is $25.0 below balance.
- General analysis (results/general_analysis.json): macro ckpt40 0.9052 vs base 0.9320 (-2.68 pp, CI [-4.45,-1.09]); vs ckpt50 0.8924 (+1.28 pp, CI [-0.39,+3.02]). No flags. Target: ckpt50 121/300, ckpt40 118/300, McNemar p 0.8043; base arm of the target job did not run (STOP_server_not_ready), optional, no retry.
- SHIP RULE: condition 1 FAILS (macro CI vs ckpt-50 lower bound -0.39), conditions 2-4 hold -> ckpt-50 STAYS. See RESULTS.md.

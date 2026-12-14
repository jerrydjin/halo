# STATE: TL-20 HF Jobs (L3 passes 1-2 + general check)

Updated 2026-12-09 02:56 UK. Approved by Jerry 23:50 UK ("Yes, auto-recharge is off, go (cap $25)"), verified by the parent in Andrej's transcript.

- [x] ckpt-50 adapter on the box, shas match (11c18727... / 878cb94d...). No Modal pull.
- [x] HF balance baseline $170.00 (2026-12-08 23:57:56 UK; re-read 2026-12-09 00:41 UK: still $170, `hf jobs ps -a`: no jobs).
- [x] Prereg + CLOUD_SPEC + ifeval_vendor pushed: 8dacdad4 (halo-private submission-skeleton).
- [x] ONE private bucket created: hf://buckets/jerrydjin/halo-tl20-eval (private=true confirmed, anonymous GET 401). adapter/ckpt50/{adapter_model.safetensors,adapter_config.json} uploaded, round-trip sha256 verified.
- [ ] Claude Code cloud session building the launcher: session_013XaANcyPFmDu6o7teKtDLw launched 2026-12-09 00:02 UK, nothing pushed after ~60 min; relaunched with push-early instruction as session_013XaANcN8TQzGDmYXjk7Y83 at 01:04 UK, nothing pushed after ~25 min. Attach is not enabled for this account, so status is invisible. Poll: git fetch origin; look for a new claude/* branch.
- [ ] review + CPU dry-runs
- [ ] CPU preflight job, L3 pass 1, L3 pass 2, general check (NONE launched; $0 spent)
- [ ] analysis + report

Do not relaunch any HF job without checking `hf jobs ps -a` and state.json first.

## 2026-12-09 01:35 UK: BLOCKER, Claude Code usage limit
Local 'claude -p' returns "You've hit your 5-hour limit, resets 2:20am (Europe/London)". That is the likely reason both cloud sessions pushed nothing. Plan: after 02:20 UK, re-test 'claude -p', then relaunch the cloud session (tmux, /workspace/hfjobs_launch.sh from /workspace/hfjobs-cloud, trust already accepted) and poll origin for a new claude/* branch. No HF job exists (hf jobs ps -a empty), HF balance $170.00, spend $0.
Resume checklist: 1) hf jobs ps -a and balance; 2) look for the claude/* branch; 3) review + CPU dry-runs; 4) preflight job; 5) L3 pass 1/2 + general jobs; update this file after every step and push.

## 2026-12-09 02:43 UK: code in, preflight launched
- Cloud session (claude/hf-jobs-implementation-r6v7re) delivered the code; ff-merged to submission-skeleton as dc4d6a1b (code commit). 101 offline tests: 100 pass on the box, 1 fails only because the box blocks the nltk punkt_tab download (SSRF filter); the job installs it. Box needs PYTHONPATH=/tmp/cpu-sp (symlink to cpu-venv site-packages) because l3_eval purges /workspace/halo-staging paths.
- Code pack (full sha) dc4d6a1bedf32368a9aab25a5938aa94084a729a uploaded to hf://buckets/jerrydjin/halo-tl20-eval/code/<sha>/ (private bucket).
- Guard state: round2/hf_jobs/state.json (baseline $170.00, cap $25). One launch per tag; never relaunch a tag that is in state.json.
- LAUNCHED tl20-preflight job_id=6b18c017126924c4c852006f flavor cpu-upgrade timeout 1800s cap $0.0155 at 02:42:31 UK; balance before $170.00.
- Next: poll "hf jobs inspect 6b18c017126924c4c852006f"; if PREFLIGHT_JOB_OK in bucket out/preflight_<id>/, launch tl20-l3-pass1, tl20-l3-pass2 (h200, 4680s, cap $6.58 each) and tl20-general (h200, 6300s, cap $8.83); total caps $22.0 <= $25.
  Command: python3 round2/hf_jobs/hf_launch.py {l3 --pass 1|l3 --pass 2|general} --bucket jerrydjin/halo-tl20-eval --code-sha dc4d6a1bedf32368a9aab25a5938aa94084a729a --state round2/hf_jobs/state.json --launch --autorecharge-off-confirmed "Jerry 2026-12-08 23:50 UK via parent"
- Then: hf_launch.py status / settle, analyze.py.

## 2026-12-09 02:46 UK: preflight OK, L3 pass 1 + general launched
- Preflight attempt 1 (6b18c017126924c4c852006f) failed in 8 s: job_entry.sh brace bug in the KIND usage message; fixed in d1fb384e. Attempt 2 (6b18c057126924c4c85200b9, code d1fb384e578ca68db13d4d3f8d48ec3cc32912b5) COMPLETED in 48 s, PREFLIGHT_JOB_OK: image pulled, bucket mount rw OK, adapter shas verified in job, l3_eval/l3_passes/general_check dry runs OK with real datasets (IFEval 541, GSM8K 1319, MMLU 14042, BFCL 600), job libs torch 2.11.0+cu130 / transformers 5.24.1 / peft 0.22.0.
- Balance after both preflights: $169.999 (spent $0.001).
- LAUNCHED 02:44:56 UK (code d1fb384e578ca68db13d4d3f8d48ec3cc32912b5, bucket jerrydjin/halo-tl20-eval, all balance_before $169.999):
  - tl20-l3-pass1  job 6b18c0a76c85904311530f5e  h200  timeout 4680s  cap $6.5807  expected ~$4.6
  - tl20-general   job 6b18c0a86c85904311530f60  h200  timeout 6300s  cap $8.8298  expected ~$6.7
- NOT yet launched: tl20-l3-pass2 (h200, 4680s, cap $6.5807); launch after pass1/general get through model load. Caps if all launched: $22.0 of $25.
- Poll: hf jobs inspect <id>; hf jobs logs <id> | tail; outputs mirror to hf://buckets/jerrydjin/halo-tl20-eval/out/<run>/. Then hf_launch.py settle, analyze.py.

## 2026-12-09 02:56 UK: all three GPU jobs running
- Both jobs loaded the base + adapter and are generating: L3 pass 1 chunk 0 adapter arm done (seed 1100 = shifted seed OK, n=34, 471.7 s, 16 finished); general check produced items/plan and started batch 0.
- LAUNCHED tl20-l3-pass2 02:54:49 UK, job 6b18c2f9126924c4c85203c0, h200, timeout 4680s, cap $6.5807, balance_before $168.3323.
- Spend at 02:54 UK: $1.6677 (balance $168.3323; two H200 jobs ~10 min).
- Job ids: l3-pass1 6b18c0a76c85904311530f5e | general 6b18c0a86c85904311530f60 | l3-pass2 6b18c2f9126924c4c85203c0. Guard reports $1.34 headroom because it counts spent + full open caps (conservative); the caps themselves total $22.0 over all jobs.
- Resume: hf jobs inspect <id>; when stage COMPLETED/ERROR/TIMEOUT: python3 round2/hf_jobs/hf_launch.py settle ...; read the balance; python3 round2/hf_jobs/analyze.py on the outputs pulled from out/<run>/ in the bucket. DO NOT relaunch any of these three tags.

## 2026-12-09 03:17 UK: monitoring, all 3 GPU jobs RUNNING (nothing new launched)
- L3 pass1 (6b18c0a76c85904311530f5e): chunk0 adapter+base done, chunk1 adapter done (3 chunks x 2 arms total); ~465 s per arm-chunk; est. finish ~03:40 UK.
- L3 pass2 (6b18c2f9126924c4c85203c0): chunk0 adapter+base done; est. finish ~03:50 UK.
- general (6b18c0a86c85904311530f60): batch 0 adapter+base, batch 1 adapter done (5 batches x 2 arms); ~500 s per arm-batch; est. finish ~04:15 UK (timeout 6300 s = 105 min from 02:45, ~04:30 UK).
- Recreated round2/hf_jobs/SPEND_LEDGER_HF_JOBS.md (was not in pushed tree), commit 50658661.

## 2026-12-09 03:36 UK: L3 pass 1 COMPLETED
- tl20-l3-pass1 (6b18c0a76c85904311530f5e) COMPLETED (running 2831 s, ended 03:32 UK). WRAPPER_META: first_pass 1, seeds 1100-1102, exit 0.
- Actual pass 1 (L3@2048, 100 items): ckpt-50 42/100 success (finished 51); base 22/100 (finished 28); paired diff +20.0 pp, McNemar exact p 0.000535.
- HF balance 03:33 UK: $158.6657 (includes the two still-running H200 jobs; not per-job). Cumulative spend from baseline $170: $11.3343. settle wrote est_cost = cap for this job because inspect lacks start/end fields; use the balance delta.
- Still running: general 6b18c0a86c85904311530f60, l3-pass2 6b18c2f9126924c4c85203c0. Outputs of pass1 in bucket out/l3_p1_6b18c0a76c85904311530f5e/ (pulled to /workspace/tl20-out/l3_p1).

## 2026-12-09 03:46 UK: L3 pass 2 COMPLETED
- tl20-l3-pass2 (6b18c2f9126924c4c85203c0) COMPLETED (running 2817 s). WRAPPER_META first_pass 2, seeds 2100-2102, exit 0.
- Actual pass 2 (L3@2048): ckpt-50 36/100 (finished 44); base 23/100 (finished 28); paired diff +13.0 pp, McNemar exact p 0.035.
- HF balance 03:45 UK: $157.0824 (general job still running). Cumulative spend from baseline $170: $12.9176.
- Still running: general 6b18c0a86c85904311530f60 (batch 4 adapter done, batch 4 base left).

## 2026-12-09 03:53 UK: ALL JOBS DONE, analysis committed
- general (6b18c0a86c85904311530f60) COMPLETED (running 3837 s, GENERAL_CHECK_DONE).
- HF balance after all jobs: $156.6657; total HF spend = 170.00 - 156.6657 = $13.3343 of $25.
- L3@2048 pass@1: ckpt-50 35/42/36 (passes 0/1/2), mean 37.67, range 35-42, SD 3.79; base 24/22/23, mean 23.0, range 22-24, SD 1.0. Claim rule: the gain holds across seeds (3/3 passes).
- General check: ifeval -2.08 pp [-12.5, 8.33], gsm8k 0.0, mmlu +4.17 [1.04, 8.33], tooluse +4.17 [-6.25, 14.58], macro +1.56 [-2.34, 5.47]. No task flagged, no clear drop, macro not flagged => PASS (no regression detected at this n).
- Results: round2/hf_jobs/results/RESULTS_HF_JOBS.md (+ summaries). Nothing more to launch.

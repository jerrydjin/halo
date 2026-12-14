# RETRY: ready to launch on Jerry's approval (nothing launched; written 2026-12-09, Europe/London)

Prereg: round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md (committed and pushed before the first command below). Proof: RETRY_DRYRUN_OUTPUT.txt (EFF_RETRY_DRYRUN_OK).
Box python: export PATH=/workspace/halo-staging/cpu-venv/bin:$PATH PYTHONPATH=/tmp/cpu-sp:/workspace/altcompute/pylib:/workspace/altcompute/pylib-eff
Approval string for the launcher must contain the word "retry", e.g. APPROVAL="Jerry <date time> UK via parent; retry spend approval: train cap 2.58 + eval cap 5.08".
Caps: train 1,800 s / 2.58 dollars, eval 3,600 s / 5.08 dollars; floor 46.67 counts open caps. Never relaunch a job listed in eff_state.json (check "eff_launch.py status" first).

## 0. Once, on the box (no spend)
  cd /workspace/r2push && git pull --ff-only halo-private submission-skeleton     # the SHA reported to Jerry or later
  python3 round2/hf_jobs/eff/eff_retry_dryrun.py | tail -3                          # EFF_RETRY_DRYRUN_OK
  python3 round2/hf_jobs/eff/eff_pack.py --out /tmp/effpack                         # prints the code dir and its upload line (FULL_SHA = the 40-char sha it prints)
  hf buckets sync /tmp/effpack/code/<FULL_SHA> hf://buckets/jerrydjin/halo-tl20-eval/code/<FULL_SHA>
  hf buckets sync /workspace/eff_work/retry/groups hf://buckets/jerrydjin/halo-tl20-eval/groups/eff_retry        # the 480-row file + expect (sha256 4bf4836a...)
  (rebuild if /workspace/eff_work/retry/groups is missing: python3 round2/hf_jobs/eff/eff_retry.py build --rendered /workspace/eff_work/main/rendered/eff_groups.jsonl --meta /workspace/eff_work/main/groups/eff_groups_meta.jsonl --out /workspace/eff_work/retry/groups)

## 1. Train (cap 2.58)
  python3 round2/hf_jobs/eff/eff_launch.py balance
  python3 round2/hf_jobs/eff/eff_launch.py launch retry-train --code-sha <FULL_SHA>                                      # dry: prints argv and the guard verdict
  python3 round2/hf_jobs/eff/eff_launch.py launch retry-train --code-sha <FULL_SHA> --launch --autorecharge-off-confirmed "$APPROVAL"
  Poll: hf jobs ps -a ; python3 round2/hf_jobs/eff/eff_launch.py status.  When it ends: python3 round2/hf_jobs/eff/eff_launch.py settle ; balance.
  STOP signals: verdict LOGP_GUARD_STOP (evaluate only the surviving pre-filtered checkpoints, if retry_prefilter.json lists some), FAILED or GATE_ABORT (stop, report, no re-launch).

## 2. Pre-filter on the box (no spend)
  RUN=eff-retry-train_<JOB_ID>
  hf buckets cp hf://buckets/jerrydjin/halo-tl20-eval/out/eff/$RUN/train_main/grpo_metrics.json /tmp/retry_metrics.json
  hf buckets ls jerrydjin/halo-tl20-eval/out/eff/$RUN/ckpt      # which checkpoint-N exist
  python3 round2/hf_jobs/eff/eff_retry.py prefilter --metrics /tmp/retry_metrics.json --steps 20,40,60 --out-remote /bucket/out/eff/$RUN
  -> prints "EVAL_ARGS --arm ckpt50=... --arm c20=..."; exit 3 + "NO_EVAL" means launch nothing (negative result). (retry_prefilter.json in the run folder has the same arm list.)

## 3. Eval (cap 5.08), arms exactly as printed above
  python3 round2/hf_jobs/eff/eff_launch.py launch retry-eval --code-sha <FULL_SHA> --args "<the EVAL_ARGS line without the word EVAL_ARGS>"
  python3 round2/hf_jobs/eff/eff_launch.py launch retry-eval --code-sha <FULL_SHA> --args "<same>" --launch --autorecharge-off-confirmed "$APPROVAL"
  Result: out/eff/eff-retry-eval_<JOB_ID>/summary.json (per-arm success/CWF/tokens, early_stop, dev_pick), records.json, log.json. Then settle + balance. A guard trip = STOP. A pick = collapse check only; ckpt-50 stays.

#!/usr/bin/env bash
# Phase-1 dry run, zero spend, nothing launched. Usage: dryrun_all.sh PACKROOT CODE_SHA > DRYRUN_OUTPUT.txt
# Runs everything from the PACK tree (the exact code a job would execute), except the launcher/analysis scripts, which are never in a job pack.
set -uo pipefail
P="$1"; SHA="$2"; R=/workspace/r2push; W=/workspace/eff_work/ckpt3040
export PATH=/workspace/halo-staging/cpu-venv/bin:$PATH PYTHONPATH=/tmp/cpu-sp:/workspace/altcompute/pylib:/workspace/altcompute/pylib-eff
F='nltk_data|Downloaded punkt_tab'
sec() { printf '\n######## %s ########\n' "$1"; }
sec "0 code pack identity (built by eff_pack.py from commit $SHA; nothing uploaded)"
echo "commit: $SHA"; python3 - "$P" <<'PY'
import hashlib, json, sys
P = sys.argv[1]; raw = open(P + "/PACK_MANIFEST.json", "rb").read(); m = json.loads(raw)["files"]
print("files in pack:", len(m), "| PACK_MANIFEST.json sha256", hashlib.sha256(raw).hexdigest())
for f in ("round2/hf_jobs/general_check.py", "round2/hf_jobs/job_entry.sh", "round2/hf_jobs/eff/eff_job_entry.sh", "round2/hf_jobs/eff/eff_target_job.py", "round2/hf_jobs/eff/eff_c3040_stats.py", "round2/hf_jobs/eff/adapter_select.sh"):
    print(f"  {f}  {m[f]}")
print("ckpt3040 docs/analysis scripts in pack:", [f for f in m if "ckpt3040" in f])
PY
sec "1 unit tests from the pack tree (eff/tests: stats, McNemar, target-job guards, adapter pins, entries, launcher presets, ship rule)"
( cd "$P" && python3 -m pytest round2/hf_jobs/eff/tests -q 2>&1 | grep -Ev "$F" | tail -5 )
echo "-- from the repo tree (analysis scripts are not in a pack): the same tests plus the ship-rule test, and the general_check tests. One environment-only failure is excluded: test_cli_dry_run_on_fixtures runs with a stripped env and no punkt_tab, and fails identically on the unmodified file."
( cd $R && python3 -m pytest round2/hf_jobs/eff/tests round2/hf_jobs/tests/test_general_check.py -q -k "not test_cli_dry_run_on_fixtures" 2>&1 | grep -Ev "$F" | tail -3 )
sec "2 adapter pins (adapter_select.sh from the pack, bucket root = sandbox holding the real bucket copies)"
SB=$W/sandbox_bucket; rm -rf $SB; mkdir -p $SB/adapter/ckpt40 $SB/adapter/ckpt50 $SB/adapter/ckpt30
cp $W/verify40/* $SB/adapter/ckpt40/; cp /workspace/halo-staging/proof/real/ckpt50/checkpoint-50/adapter_config.json /workspace/halo-staging/proof/real/ckpt50/checkpoint-50/adapter_model.safetensors $SB/adapter/ckpt50/
export EFF_BUCKET_ROOT=$SB
for n in ckpt50 ckpt40 ckpt30; do echo "-- eff_verify_adapter $n"; ( source $P/round2/hf_jobs/eff/adapter_select.sh; eff_verify_adapter $n; echo "exit $?" ) 2>&1 | grep -v "^+"; done
echo "-- tampered ckpt40 weights (one byte appended in the sandbox copy)"; printf x >> $SB/adapter/ckpt40/adapter_model.safetensors
( source $P/round2/hf_jobs/eff/adapter_select.sh; eff_verify_adapter ckpt40; echo "exit $?" ) 2>&1 | grep -v "^+"
unset EFF_BUCKET_ROOT
sec "3 launcher: argv, timeout, cap, guard verdict (dry; launch() is not called). The REFUSED line is the guard's own gate for the autorecharge confirmation."
python3 $R/round2/hf_jobs/ckpt3040/launcher_dryrun.py $SHA 2>&1 | grep -Ev "$F"
sec "4 general_check.py --dry-run, one-arm presets, full n, real datasets, real tokenizer (job A then job B)"
for J in "ifeval,gsm8k ifeval=240,gsm8k=96" "mmlu,tooluse mmlu=192,tooluse=96"; do set -- $J
  echo "-- --tasks $1 --n $2 --select-seed 20261210 --arms adapter"
  python3 $P/round2/hf_jobs/general_check.py --adapter x --out $W/dry_$$ --dry-run --data-dir /tmp/hfdata_c3040 --tokenizer-dir /workspace/halo-staging/round2/pivot/tok --tasks $1 --n $2 --select-seed 20261210 --arms adapter 2>&1 | grep -Ev "$F" | cut -c1-330; rm -rf $W/dry_$$
done
sec "5 general_check.real_run, one arm (adapter), replaying stored ckpt-50 texts: the exact job output files, then the analyzer on them (ckpt-50 standing in for ckpt-40)"
python3 $R/round2/hf_jobs/ckpt3040/dryrun_replay.py --pack $P --evidence /workspace/eff_work/evidence/general --data-dir /tmp/hfdata_c3040 --tok /workspace/halo-staging/round2/pivot/tok --work $W/replay --repo $R 2>&1 | grep -Ev "$F|^\[general\] batch [1-9]" | cut -c1-700
echo; echo "-- analyze_general.py on the stand-in dirs (expect: vs ckpt-50 exactly 0; vs base reproduces the add-on's macro -3.96 pp)"
python3 $R/round2/hf_jobs/ckpt3040/analyze_general.py --new-a $W/replay/job_A --new-b $W/replay/job_B --ref-dir $R/round2/hf_jobs/eff/evidence/general --data-dir /tmp/hfdata_c3040 --out $W/replay/analysis_standin.json 2>&1 | grep -Ev "$F" | cut -c1-300
sec "6 target job: items check (pack code), seed-block check, then the twin (real arm loop, merge skipped, fake server, 8 items)"
python3 $R/round2/hf_jobs/ckpt3040/target_items_check.py $P 2>&1 | grep -Ev "$F" | cut -c1-500
echo "-- seed-block check, committed result of seed_check.py (clean export of the committed tree against every ledger):"; python3 - <<'PY2'
import json
d = json.load(open("/workspace/r2push/round2/hf_jobs/ckpt3040/seed_check_result.json")); print(json.dumps(d)[:600])
PY2
rm -rf /tmp/c40twin; ( cd $P && python3 round2/hf_jobs/eff/eff_target_job.py --twin --out /tmp/c40twin --timeout-s 2400 --twin-items 8 2>&1 | cut -c1-420 | tail -5 )
echo "-- refusal of a used seed block"; ( cd $P && python3 round2/hf_jobs/eff/eff_target_job.py --out /tmp/c40twin_refuse --seeds 420000-420299 --timeout-s 2400 2>&1 | tail -2 | cut -c1-300 )
sec "7 ship rule on synthetic inputs (analyze_general.decide)"
python3 - <<'PY' 2>&1 | grep -Ev "$F"
import sys; sys.path[:0] = ["/workspace/r2push/round2/hf_jobs/ckpt3040"]
import analyze_general as AG
cmp = lambda lo, diff=1.0, tasks=None: {"tasks": {t: {"diff_pp": d} for t, d in (tasks or {"mmlu": 1.0}).items()}, "macro": {"ci95_pp": [lo, lo + 2], "diff_pp": diff}}
cases = [("macro CI vs ckpt50 above 0, no flags, target ok", cmp(-3, -2), cmp(0.5), 0, {"target_ok": True}), ("same, target significantly worse", cmp(-3, -2), cmp(0.5), 0, {"target_ok": False}),
         ("macro CI lower bound exactly 0", cmp(-3, -2), cmp(0.0), 0, {"target_ok": True}), ("a task at -10.0 pp vs base", cmp(0, -1, {"tooluse": -10.0}), cmp(0.5), 0, {"target_ok": True}),
         ("a task at -11 pp vs ckpt-50", cmp(-3, -2), cmp(0.5, 1, {"gsm8k": -11.0}), 0, {"target_ok": True}), ("macro -5.0 vs base", cmp(0, -5.0), cmp(0.5), 0, {"target_ok": True}),
         ("3 items missing", cmp(-3, -2), cmp(0.5), 3, {"target_ok": True}), ("target job missing", cmp(-3, -2), cmp(0.5), 0, None)]
for name, vb, vc, miss, tg in cases: d = AG.decide(vb, vc, miss, tg); print(f"{name:55s} -> ship {d['ship']:24s} flags {d['flags']}")
PY
printf '\nDRYRUN_C3040_DONE\n'

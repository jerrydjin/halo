#!/usr/bin/env bash
# Forced-stop PILOT launcher (Jerry approved 6 Dec 2026, "Both: 100-task screen $5.08 + pilot $0.99"; HARD CAP $0.99 for THIS app only).
# Usage: bash run_forced_pilot.sh [--preflight-only | --launch]    (default: dry plan).  One launch only (SPAWNED marker); never retried here.
# Spend model: worst billed H200 = (fn_timeout 570 + 100 s measured overhead) * 0.001414 = $0.9474; +~2% CPU/mem = $0.966; + CPU preflight (< $0.005) < $0.99.
# Watchdog (setsid) stops ONLY the app id parsed from THIS launch's log, at spawn + 570 s.
set -u
MODE=${1:-dry}; CAP=0.99; RATE=0.001414; OVH=100; T=570; DL=558; W=$(( DL + 12 ))
MODAL=${PIVOT_MODAL_BIN:-/workspace/modal-venv/bin/modal}
HERE="$(cd "$(dirname "$0")" && pwd)"; D=${FP_PROOF_DIR:-/workspace/halo-staging/proof/real/pivot/forced_pilot}; mkdir -p $D; LOG=$D/modal_launch.log
WORST=$(python3 -c "print(round(($T+$OVH)*$RATE*1.02,4))")
echo "forced_pilot fn_timeout $T deadline_s $DL watchdog_s $W worst_case_usd(h200*1.02) $WORST cap $CAP"
python3 -c "import sys; sys.exit(0 if $WORST + 0.005 <= $CAP else 1)" || { echo "REFUSED: worst case exceeds cap" >&2; exit 3; }
[ -f "$D/SPAWNED" ] && { echo "REFUSED: SPAWNED exists (one launch only)" >&2; exit 2; }
PFH=$( (cat $HERE/*.py $HERE/data/render_checks.json; sha256sum $HERE/data/pilot_data.json; cat $HERE/../../modal/pivot_modal_lib.py) | sha256sum | cut -c1-16); PFMARK=$D/PREFLIGHT_OK_$PFH
run_preflight() {
  PIVOT_DEADLINE_S=$DL timeout -s INT 1200 $MODAL run $HERE/modal_forced_pilot.py::preflight_main > $D/preflight.log 2>&1 < /dev/null
  if grep -q '^PREFLIGHT_OK' $D/preflight.log; then touch $PFMARK; echo "preflight OK code_hash $PFH"; return 0; fi
  echo "PREFLIGHT FAILED (no GPU spawned); see $D/preflight.log" >&2; tail -8 $D/preflight.log >&2; return 1
}
if [ "$MODE" = --preflight-only ]; then run_preflight; exit $(( $? == 0 ? 0 : 4 )); fi
if [ "$MODE" != --launch ]; then echo "DRY (add --launch)"; exit 0; fi
[ -f "$PFMARK" ] && echo "preflight marker present ($PFMARK)" || { run_preflight || exit 4; }
export PIVOT_DEADLINE_S=$DL
echo "launch_utc $(date -u +%FT%TZ) forced_pilot deadline_s $DL watchdog_s $W cap $CAP" | tee -a $D/launches.txt
setsid nohup timeout -s INT 1500 $MODAL run --detach $HERE/modal_forced_pilot.py::main > $LOG 2>&1 < /dev/null &
CLIENT=$!
setsid nohup bash -c "for i in \$(seq 1 1500); do APP=\$(grep -o 'ap-[A-Za-z0-9]*' $LOG | head -1); grep -q '\[pivot\] spawned' $LOG && break; kill -0 $CLIENT 2>/dev/null || break; sleep 1; done; echo \"app \$APP \$(date -u +%FT%TZ) spawned=\$(grep -c '\[pivot\] spawned' $LOG)\" >> $D/launches.txt; if grep -q '\[pivot\] spawned' $LOG; then sleep $W; else echo no-spawn >> $D/launches.txt; fi; [ -n \"\$APP\" ] && $MODAL app stop --yes \$APP && echo \"watchdog stop issued for \$APP at \$(date -u +%FT%TZ)\" >> $D/launches.txt" > /dev/null 2>&1 < /dev/null &
echo "watchdog pid $!"
for i in $(seq 1 90); do
  if grep -qE 'ap-[A-Za-z0-9]+|call_id' "$LOG" 2>/dev/null; then cp "$LOG" "$D/SPAWNED"; break; fi
  if ! kill -0 $CLIENT 2>/dev/null && [ $i -gt 8 ]; then break; fi
  sleep 1
done
cat "$LOG"
grep -qE 'ap-[A-Za-z0-9]+|call_id' "$LOG" || { echo "SPAWN_FAILED (no retry)" | tee -a $D/launches.txt; exit 1; }
echo spawn_ok

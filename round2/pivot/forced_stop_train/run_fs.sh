#!/usr/bin/env bash
# Forced-stop round launcher (modelled on modal/run_pivot.sh). DRY by default; --launch runs the CPU preflight (unless a marker for the current code hash exists) then spawns.
# --preflight-only runs just the CPU preflight. Guards: stage worst case = (min(timeout, watchdog) + 100 s) x $0.001414 must be <= the stage cap <= $10 (Jerry: $10/run),
# and FS_CUM_SPENT_USD (spend since 13:23 UK 6 Dec, from SPEND_LEDGER.md; REQUIRED for --launch) + worst <= $50. One launch per stage tag (SPAWNED marker); never retried by this script.
# Watchdog: `modal app stop` at spawn + deadline + 12 s. Usage: bash run_fs.sh <grpo50|combined50|dev|screen1|screen2> [--launch|--preflight-only]
set -u
LAUNCH=0; PFONLY=0; ARGS=()
for a in "$@"; do if [ "$a" = "--launch" ]; then LAUNCH=1; elif [ "$a" = "--preflight-only" ]; then PFONLY=1; else ARGS+=("$a"); fi; done
set -- "${ARGS[@]:-}"
MODAL=${PIVOT_MODAL_BIN:-/workspace/modal-venv/bin/modal}
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE"
STAGE=${1:?stage}; RATE=0.001414; OVH=100
case $STAGE in      # file, entry args, timeout, deadline (must equal the modal file's literals), stage cap
  grpo50)     F=modal_preflight_train.py; EA="--arm grpo50";     T=980;  DL=968;  CAP=1.53;;
  combined50) F=modal_preflight_train.py; EA="--arm combined50"; T=890;  DL=878;  CAP=1.40;;
  fix50)      F=modal_preflight_train.py; EA="--arm fix50";      T=980;  DL=968;  CAP=1.53;;
  ansstop50)  F=modal_preflight_train.py; EA="--arm ansstop50";  T=980;  DL=968;  CAP=1.53;;
  grpo_r2)    F=modal_preflight_train.py; EA="--arm grpo_r2";    T=980;  DL=968;  CAP=1.53;;   # round-2 arm A (on-policy)
  grpo_a2)    F=modal_preflight_train.py; EA="--arm grpo_a2";    T=1200; DL=1188; CAP=1.84;;   # A2 train, lr 5e-5, 40 steps, ckpts 20/40
  r2smoke)    F=../grpo_r2/modal_r2_sample.py; EA="--kind smoke";  T=330;  DL=318;  CAP=0.30; RATE=0.000694;;   # A100-80GB (retry; H100 170 s too short for vLLM+LoRA startup)
  r2hfscore)  F=../grpo_r2/modal_r2_hfscore.py; EA="--kind hfscore"; T=170;  DL=158;  CAP=0.30; RATE=0.001097;;   # H100
  r2merge)    F=../grpo_r2/modal_r2_merge.py; EA="--kind merge"; T=1500; DL=1488; CAP=0.30; RATE=0.00012344;;   # CPU 4 cores / 32 GiB
  r2sample)   F=../grpo_r2/modal_r2_sample.py; EA="--kind sample"; T=2700; DL=2688; CAP=3.96; RATE=0.001414;;   # H200 merged ckpt50, k=4, 1000 fresh seeds
  a2sample)   F=../grpo_r2/modal_r2_sample.py; EA="--kind a2sample"; T=2200; DL=2188; CAP=3.26; RATE=0.001414;;   # A2: H200 merged ckpt50, k=4, 600 fresh seeds, max_tokens 4096
  a2sample2)  F=../grpo_r2/modal_r2_sample.py; EA="--kind a2sample2"; T=2200; DL=2188; CAP=3.26; RATE=0.001414;;   # A2 amendment 2: next 600 seeds
  probe)      F=modal_fs_probe.py;        EA="--kind probe";     T=170;  DL=158;  CAP=0.30; RATE=0.001097;;   # H100
  dev3)       F=modal_fs_eval.py;         EA="--kind dev3";      T=3040; DL=3028; CAP=4.44;;
  dev60)      F=modal_fs_eval.py;         EA="--kind dev60";     T=2190; DL=2178; CAP=3.24;;
  dev60r2)    F=modal_fs_eval.py;         EA="--kind dev60r2";   T=2190; DL=2178; CAP=3.24;;   # ckpt50 vs grpo_r2, one load
  screen_a2)  F=modal_fs_eval.py;         EA="--kind screen_a2"; T=5410; DL=5398; CAP=7.80;;   # A2 confirmation: base vs ckpt50 vs pick, 400120-400219
  ship300_1r)  F=modal_fs_eval.py; EA="--kind ship300_1r"; T=4000; DL=3988; CAP=5.80;;   # TL-18 Amendment 1: block 1 re-run, own out dir
  ship300_3) F=modal_fs_eval.py;         EA="--kind ship300_3"; T=3300; DL=3288; CAP=4.81;;   # TL-18 ship: ckpt50 vs a2_s40, block 3 of 300 fresh seeds
  ship300_2) F=modal_fs_eval.py;         EA="--kind ship300_2"; T=3300; DL=3288; CAP=4.81;;   # TL-18 ship: ckpt50 vs a2_s40, block 2 of 300 fresh seeds
  ship300_1) F=modal_fs_eval.py;         EA="--kind ship300_1"; T=3300; DL=3288; CAP=4.81;;   # TL-18 ship: ckpt50 vs a2_s40, block 1 of 300 fresh seeds
  dev60a2)    F=modal_fs_eval.py;         EA="--kind dev60a2";   T=3040; DL=3028; CAP=4.44;;   # A2: ckpt50 vs a2_s20 vs a2_s40, one load
  dev)        F=modal_fs_eval.py;         EA="--kind dev";       T=1810; DL=1798; CAP=2.71;;
  screen1)    F=modal_fs_eval.py;         EA="--kind screen1";   T=3610; DL=3598; CAP=5.25;;
  screen2)    F=modal_fs_eval.py;         EA="--kind screen2";   T=3610; DL=3598; CAP=5.25;;
  *) echo "unknown stage $STAGE" >&2; exit 64;;
esac
D=$HERE/run; mkdir -p $D; LOG=$D/modal_$STAGE.log; W=$(( DL + 12 ))
WORST=$(python3 -c "print(round((min($T,$W)+$OVH)*$RATE,4))")
CUM=${FS_CUM_SPENT_USD:-}
echo "stage $STAGE file $F timeout $T deadline $DL watchdog $W worst_usd $WORST stage_cap $CAP cumulative_spent ${CUM:-unset}"
[ "$T" -gt 0 ] || { echo "REFUSED: timeout not set for $STAGE" >&2; exit 3; }
python3 -c "import sys; sys.exit(0 if $WORST <= $CAP <= 15.0 else 1)" || { echo "REFUSED: worst \$$WORST > stage cap \$$CAP or cap > \$15" >&2; exit 3; }
PFH=$( (cat $HERE/*.py $HERE/configs/* $HERE/data/groups.jsonl $HERE/../modal/pivot_modal_lib.py $HERE/../grpo_r2/*.py $HERE/../grpo_r2/out/*.json 2>/dev/null; echo "$STAGE") | sha256sum | cut -c1-16)
PFMARK=$D/PREFLIGHT_OK_${STAGE}_$PFH
run_preflight() {
  PIVOT_DEADLINE_S=$DL timeout -s INT 1200 $MODAL run $HERE/$F::preflight_main $EA > $D/preflight_$STAGE.log 2>&1 < /dev/null
  if grep -q '^PREFLIGHT_OK' $D/preflight_$STAGE.log; then touch $PFMARK; echo "preflight OK $STAGE code_hash $PFH"; return 0; fi
  echo "PREFLIGHT FAILED for $STAGE (no GPU spawned); see $D/preflight_$STAGE.log" >&2; tail -5 $D/preflight_$STAGE.log >&2; return 1
}
if [ "$PFONLY" = 1 ]; then run_preflight; exit $(( $? == 0 ? 0 : 4 )); fi
if [ "$LAUNCH" != 1 ]; then echo "DRY RUN: would preflight (unless $PFMARK) then PIVOT_DEADLINE_S=$DL modal run --detach $F::main $EA (+ watchdog at spawn+$W s)"; exit 0; fi
[ -n "$CUM" ] || { echo "REFUSED: set FS_CUM_SPENT_USD from SPEND_LEDGER.md" >&2; exit 3; }
# Jerry 8 Dec 16:27 UK ("feel free to use like 90% of that"): replaces the $50 ledger ceiling. Abort if workspace credits used + stage cap > $194; <= $15 per run.
CRED=$(python3 $HERE/credits_used.py) || { echo "REFUSED: cannot read modal billing summary" >&2; exit 3; }
echo "credits_used $CRED + cap $CAP (limit 194); ledger cumulative $CUM"
python3 -c "import sys; sys.exit(0 if $CRED + $CAP <= 194.0 else 1)" || { echo "REFUSED: credits used \$$CRED + cap \$$CAP > \$194" >&2; exit 3; }
[ -f "$D/SPAWNED_$STAGE" ] && { echo "REFUSED: $D/SPAWNED_$STAGE exists (one launch per stage)" >&2; exit 2; }
if [ -f "$PFMARK" ]; then echo "preflight marker present ($PFMARK)"; else run_preflight || exit 4; fi
export PIVOT_DEADLINE_S=$DL PIVOT_LAUNCH_TS=$(date +%s.%N)
echo "launch_utc $(date -u +%FT%TZ) $STAGE deadline $DL watchdog $W cap $CAP worst $WORST cum_before $CUM" | tee -a $D/launches.txt
setsid nohup timeout -s INT 1500 $MODAL run --detach $HERE/$F::main $EA > $LOG 2>&1 < /dev/null &
CLIENT=$!
setsid nohup bash -c "for i in \$(seq 1 1500); do APP=\$(grep -o 'ap-[A-Za-z0-9]*' $LOG | head -1); grep -q '\[pivot\] spawned' $LOG && break; kill -0 $CLIENT 2>/dev/null || break; sleep 1; done; echo \"app-$STAGE \$APP \$(date -u +%FT%TZ) spawned=\$(grep -c '\[pivot\] spawned' $LOG)\" >> $D/launches.txt; if grep -q '\[pivot\] spawned' $LOG; then sleep $W; else echo no-spawn-$STAGE >> $D/launches.txt; fi; [ -n \"\$APP\" ] && $MODAL app stop --yes \$APP >/dev/null 2>&1 && echo \"watchdog stop issued for \$APP at \$(date -u +%FT%TZ)\" >> $D/launches.txt" > /dev/null 2>&1 < /dev/null &
echo "watchdog pid $!"
for i in $(seq 1 120); do
  if grep -qE '\[pivot\] spawned' "$LOG" 2>/dev/null; then cp "$LOG" "$D/SPAWNED_$STAGE"; break; fi
  if ! kill -0 $CLIENT 2>/dev/null && [ $i -gt 8 ]; then break; fi
  sleep 2
done
cat "$LOG" | tail -20
grep -qE '\[pivot\] spawned' "$LOG" || { echo "SPAWN_NOT_CONFIRMED_YET (client still running? check $LOG)" | tee -a $D/launches.txt; exit 1; }

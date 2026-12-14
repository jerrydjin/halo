#!/usr/bin/env bash
# NOT RUN. DRY BY DEFAULT: it only prints the plan unless --launch is given (a 14:53 GMT 5 Dec test with an earlier, flag-less version of this script
# started 5 Modal apps by mistake; all were stopped within 25 s while still building images, 0 tasks ever ran; see proof/real/pivot/ACCIDENTAL_LAUNCH_*).
# Usage: bash run_pivot.sh <probe|sample|train|e0|e0_effort|grpo|e0g|screen|e1|e2|e3> <APPROVED_CAP_USD> [arm seed] [--launch | --preflight-only]   (arm/seed for e2 only)
# STANDING RULE (Jerry, 5 Dec): every image/entrypoint gets a CPU PREFLIGHT before any GPU spawn. `--launch` runs `modal run <file>::preflight_main` first (CPU twin: same image,
#   same volumes/retries/startup spec, no GPU, <= 240 s, well under $0.01) unless a PREFLIGHT_OK marker for the CURRENT code hash already exists; a failed preflight aborts (exit 4), no GPU.
#   `--preflight-only` runs just the preflight (forced) and exits. Env PIVOT_SPENT_USD (default 0) = already-spent pivot money; worst case + spent must be <= the approved cap.
# Env PIVOT_MODAL_BIN overrides the modal binary (tests use a stub). One launch per stage tag; refuses to launch if the stage's worst-case billed cost exceeds the approved cap, or if SPAWNED exists.
# Detached `modal run` client is SIGINT-killed after 240 s (the entrypoint only spawns); a setsid watchdog runs `modal app stop --yes`
# at launch + deadline + 12 s. Never retry a failed launch.
set -u
# S2 (train) is pending approval. Set by the S2 amendment (Jerry, 20:56 UTC 5 Dec, cap $3.64 for S2+E0+preflights). --launch is refused while 0.
TRAIN_LAUNCH_APPROVED=${TRAIN_LAUNCH_APPROVED:-1}
LAUNCH=0; PFONLY=0; ARGS=()
for a in "$@"; do if [ "$a" = "--launch" ]; then LAUNCH=1; elif [ "$a" = "--preflight-only" ]; then PFONLY=1; else ARGS+=("$a"); fi; done
set -- "${ARGS[@]:-}"
MODAL=${PIVOT_MODAL_BIN:-/workspace/modal-venv/bin/modal}
HERE="$(cd "$(dirname "$0")" && pwd)"; STG="$(cd "$HERE/../../.." && pwd)"; cd "$STG"
STAGE=${1:?stage}; CAP=${2:?approved cap in USD}; ARM=${3:-base}; SEED=${4:-0}; DRY=$(( 1 - LAUNCH ))
RATE=0.001414; OVH=100
case $STAGE in            # file, function timeout, deadline (must equal the literals in the modal file; the entrypoint asserts the deadline)
  probe)  F=modal_pivot_vllm.py;  T=710;  DL=690;;
  sample) F=modal_pivot_vllm.py;  T=3005; DL=2993;;
  train)  F=modal_pivot_train.py; T=1440; DL=1428;;  # amendment 5: S2 worst $2.1776, S2+E0 $3.2126
  e0)     F=modal_pivot_eval.py;  T=640;  DL=620;;
  e0_effort) F=modal_pivot_eval.py; T=238;  DL=226;;
  grpo)   F=modal_pivot_grpo.py;  T=1040; DL=1028;;  # GRPO worst (1040+100)*0.001414=$1.6120; + e0g worst $1.8382 = $3.4502 <= $3.50
  screen) F=modal_pivot_screen.py; T=3490; DL=3478;;  # 100-seed paired screen (Jerry 6 Dec, cap $5.08): worst (3490+100)*0.001414=$5.0763
  e0g)    F=modal_pivot_eval.py;  T=1200; DL=1188;;  # E0 for the GRPO adapter, both arms, full 2,048-token passes; worst (1200+100)*0.001414=$1.8382  # $0.50 hard cap: worst (238+100)*0.001414=$0.4779; reserve for preflight+CPU/mem
  e1)     F=modal_pivot_eval.py;  T=3000; DL=2980;;
  e2)     F=modal_pivot_eval.py;  T=3300; DL=3280;;
  e3)     F=modal_pivot_eval.py;  T=300;  DL=280;;
  *) echo "unknown stage $STAGE" >&2; exit 64;;
esac
TAG=$STAGE; [ "$STAGE" = e2 ] && TAG=e2_${ARM}_${SEED}
ENTRY=$F::main
D=${PIVOT_PROOF_DIR:-$STG/proof/real/pivot}; mkdir -p $D; LOG=$D/modal_$TAG.log; W=$(( DL + 12 ))
# worst case billed = min(function timeout, watchdog) + 100 s overhead (S0 measured ~90 s billed beyond the function wall: start-up + idle tail); both clocks start at SPAWN (see entrypoint), not at image build
SPENT=${PIVOT_SPENT_USD:-0}
WORST=$(python3 -c "print(round((min($T,$W)+$OVH)*$RATE,4))")
echo "stage $TAG file $F fn_timeout $T deadline_s $DL watchdog_s $W worst_case_usd $WORST already_spent_usd $SPENT approved_cap_usd $CAP"
python3 -c "import sys; sys.exit(0 if $WORST + $SPENT <= $CAP else 1)" || { echo "REFUSED: worst case \$$WORST + already spent \$$SPENT exceeds approved cap \$$CAP" >&2; exit 3; }
[ -f "$D/SPAWNED_$TAG" ] && { echo "REFUSED: $D/SPAWNED_$TAG exists (one launch only)" >&2; exit 2; }
# ---- CPU preflight (standing rule) ----
PIV="$(cd "$HERE/.." && pwd)"
PFH=$( (cat $HERE/*.py $PIV/*.py $PIV/configs/* $PIV/grpo/*.py $PIV/screen100/*.json $PIV/grpo/data/grpo_offline_dataset.jsonl $STG/interp/*.py $STG/hcr/*.py $STG/ladder/*.py $STG/round2/r2_second_pass.py 2>/dev/null; echo "${PIVOT_PREFLIGHT_SALT:-} $TAG") | sha256sum | cut -c1-16)
PFMARK=$D/PREFLIGHT_OK_${TAG}_$PFH
run_preflight() {
  PIVOT_STAGE=$STAGE PIVOT_DEADLINE_S=$DL PIVOT_ARM=$ARM PIVOT_SEED=$SEED timeout -s INT 1200 $MODAL run $HERE/$F::preflight_main > $D/preflight_$TAG.log 2>&1 < /dev/null
  if grep -q '^PREFLIGHT_OK' $D/preflight_$TAG.log; then touch $PFMARK; echo "preflight OK $TAG code_hash $PFH (log $D/preflight_$TAG.log)"; return 0; fi
  echo "PREFLIGHT FAILED for $TAG (no GPU spawned); see $D/preflight_$TAG.log" >&2; tail -5 $D/preflight_$TAG.log >&2; return 1
}
# E1/E2/E3 are PENDING APPROVAL (prepared 5 Dec after S2/E0 approval; amendment 6 draft). Neither --launch nor --preflight-only (both are Modal runs) is allowed until E12_LAUNCH_APPROVED=1.
case $STAGE in e1|e2|e3) if { [ "$LAUNCH" = 1 ] || [ "$PFONLY" = 1 ]; } && [ "${E12_LAUNCH_APPROVED:-0}" != 1 ]; then echo "REFUSED: $STAGE is pending approval (E12_LAUNCH_APPROVED!=1; see PIVOT_E1_E2_READINESS.md). No Modal run made." >&2; exit 6; fi;; esac
# e0_effort (low-effort base probe). Jerry approved 5 Dec 23:15 UTC, card "Yes, run the effort probe, cap $0.50". Guard still required so a typo cannot spend.
case $STAGE in e0_effort) if { [ "$LAUNCH" = 1 ] || [ "$PFONLY" = 1 ]; } && [ "${EFFORT_PROBE_LAUNCH_APPROVED:-0}" != 1 ]; then echo "REFUSED: e0_effort needs EFFORT_PROBE_LAUNCH_APPROVED=1 (see PIVOT_PREREG_AMENDMENT_E0_EFFORT). No Modal run made." >&2; exit 7; fi;; esac
# GRPO (approved by Jerry 5 Dec 2026, "Yes, offline GRPO then E0, cap $3.50"): typo guards. e0g additionally needs a GRPO_HEALTH_PASS marker written only after the training health gate passed.
case $STAGE in grpo) if { [ "$LAUNCH" = 1 ] || [ "$PFONLY" = 1 ]; } && [ "${GRPO_LAUNCH_APPROVED:-0}" != 1 ]; then echo "REFUSED: grpo needs GRPO_LAUNCH_APPROVED=1. No Modal run made." >&2; exit 8; fi;; esac
case $STAGE in e0g) if { [ "$LAUNCH" = 1 ] || [ "$PFONLY" = 1 ]; } && [ "${E0G_LAUNCH_APPROVED:-0}" != 1 ]; then echo "REFUSED: e0g needs E0G_LAUNCH_APPROVED=1. No Modal run made." >&2; exit 9; fi
  if [ "$LAUNCH" = 1 ] && [ ! -f "$D/GRPO_HEALTH_PASS" ]; then echo "REFUSED: e0g only runs after the GRPO health gate passed (marker $D/GRPO_HEALTH_PASS missing). No Modal run made." >&2; exit 10; fi;; esac
case $STAGE in screen) if { [ "$LAUNCH" = 1 ] || [ "$PFONLY" = 1 ]; } && [ "${SCREEN_LAUNCH_APPROVED:-0}" != 1 ]; then echo "REFUSED: screen needs SCREEN_LAUNCH_APPROVED=1. No Modal run made." >&2; exit 11; fi;; esac
if [ "$PFONLY" = 1 ]; then run_preflight; exit $(( $? == 0 ? 0 : 4 )); fi
if [ "$STAGE" = train ] && [ "$LAUNCH" = 1 ] && [ "$TRAIN_LAUNCH_APPROVED" != 1 ]; then echo "REFUSED: S2 is pending approval (TRAIN_LAUNCH_APPROVED!=1; see PIVOT_PREREG_AMENDMENT_S2). Not launching." >&2; exit 5; fi
if [ "$DRY" = 1 ]; then echo "DRY RUN (add --launch to launch): would run CPU preflight (unless marker $PFMARK exists) then: PIVOT_STAGE=$STAGE PIVOT_DEADLINE_S=$DL modal run --detach $HERE/$F::main  (+ watchdog at +$W s)"; exit 0; fi
if [ -f "$PFMARK" ]; then echo "preflight marker present for current code ($PFMARK)"; else run_preflight || exit 4; fi
export PIVOT_STAGE=$STAGE PIVOT_ARM=$ARM PIVOT_SEED=$SEED PIVOT_DEADLINE_S=$DL PIVOT_LAUNCH_TS=$(date +%s.%N)
echo "launch_utc $(date -u +%FT%TZ) $TAG deadline_s $DL watchdog_s $W cap $CAP" | tee -a $D/launches.txt
# client may spend minutes building/pulling the image BEFORE the entrypoint spawns the GPU function; kill it after 1500 s at the latest
setsid nohup timeout -s INT 1500 $MODAL run --detach $HERE/$ENTRY > $LOG 2>&1 < /dev/null &
CLIENT=$!
# watchdog: wait for the entrypoint to print "[pivot] spawned" (GPU clock starts there), then stop the app at spawn + W. No spawn (build failed / client died) -> stop the app.
setsid nohup bash -c "for i in \$(seq 1 1500); do APP=\$(grep -o 'ap-[A-Za-z0-9]*' $LOG | head -1); grep -q '\[pivot\] spawned' $LOG && break; kill -0 $CLIENT 2>/dev/null || break; sleep 1; done; echo \"app-$TAG \$APP \$(date -u +%FT%TZ) spawned=\$(grep -c '\[pivot\] spawned' $LOG)\" >> $D/launches.txt; if grep -q '\[pivot\] spawned' $LOG; then sleep $W; else echo no-spawn >> $D/launches.txt; fi; [ -n \"\$APP\" ] && $MODAL app stop --yes \$APP && echo \"watchdog stop issued for \$APP at \$(date -u +%FT%TZ)\" >> $D/launches.txt" > /dev/null 2>&1 < /dev/null &
echo "watchdog pid $!"
for i in $(seq 1 90); do
  if grep -qE 'ap-[A-Za-z0-9]+|call_id' "$LOG" 2>/dev/null; then cp "$LOG" "$D/SPAWNED_$TAG"; break; fi
  if ! kill -0 $CLIENT 2>/dev/null && [ $i -gt 8 ]; then break; fi
  sleep 1
done
cat "$LOG"
grep -qE 'ap-[A-Za-z0-9]+|call_id' "$LOG" || { echo "SPAWN_FAILED (no retry)" | tee -a $D/launches.txt; exit 1; }
echo spawn_ok

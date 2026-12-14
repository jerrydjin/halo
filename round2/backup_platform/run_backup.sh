#!/usr/bin/env bash
# Backup-platform eval launcher (Baseten Training Jobs). DRY BY DEFAULT: prints the plan
# unless --launch is given. --launch is NOT used in the prep commit; it would submit a paid
# job and needs Jerry's go plus a passing local preflight.
# Usage: bash run_backup.sh <e0|e1|e2|e3> <APPROVED_CAP_USD> [arm seed] [--launch | --preflight-only | --pack-only]
# STANDING RULE: every new image/entrypoint gets a local CPU preflight (exact entrypoint:
# imports, static import-closure, fake-run, arg parsing) before any GPU launch. A failed
# preflight aborts (exit 4). A cloud CPU job is itself spend and is not started here.
# One launch per stage tag; refuses if worst-case billed + already-spent exceeds the cap.
# Watchdog: `baseten train job stop --yes` at launch + deadline + 12 s. Never retry.
set -u
# Pins (must match pins.json): image public.ecr.aws/whitecircle/halo:hopper-1.3.0
# halo_base_commit 12fac07e14228bdd873c2dd06283f4f0325bb36f
# inkling revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
LAUNCH=0; PFONLY=0; PACKONLY=0; ARGS=()
for a in "$@"; do
  if [ "$a" = "--launch" ]; then LAUNCH=1
  elif [ "$a" = "--preflight-only" ]; then PFONLY=1
  elif [ "$a" = "--pack-only" ]; then PACKONLY=1
  else ARGS+=("$a"); fi
done
set -- "${ARGS[@]:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
STAGE=${1:?stage}; CAP=${2:?approved cap in USD}; ARM=${3:-base}; SEED=${4:-0}; DRY=$(( 1 - LAUNCH ))
RATE=${BASETEN_H200_USD_PER_MIN:-0.125}
# pins (must match backup_eval.STAGES / modal_pivot_eval.STAGES)
case $STAGE in
  e0) T=640;  DL=620;;
  e1) T=3000; DL=2980;;
  e2) T=3300; DL=3280;;
  e3) T=300;  DL=280;;
  *) echo "unknown stage $STAGE" >&2; exit 64;;
esac
TAG=$STAGE; [ "$STAGE" = e2 ] && TAG=e2_${ARM}_${SEED}
# worst case = (ceil(timeout/60)+1) minutes, partial minutes round up, +1 min slack after cancel
WORST=$(python3 -c "import math; print(round((math.ceil($T/60)+1)*$RATE, 4))")
SPENT=${BACKUP_SPENT_USD:-0}
D=${BACKUP_PROOF_DIR:-/workspace/halo-staging/proof/real/backup}
mkdir -p "$D"
echo "stage $TAG platform baseten_training_jobs gpu H200 image public.ecr.aws/whitecircle/halo:hopper-1.3.0 fn_timeout $T deadline_s $DL worst_case_usd $WORST already_spent_usd $SPENT approved_cap_usd $CAP"
python3 -c "import sys; sys.exit(0 if $WORST + $SPENT <= $CAP else 1)" || { echo "REFUSED: worst case \$$WORST + already spent \$$SPENT exceeds approved cap \$$CAP" >&2; exit 3; }
[ -f "$D/SPAWNED_$TAG" ] && { echo "REFUSED: $D/SPAWNED_$TAG exists (one launch only)" >&2; exit 2; }

pack_job() {
  # Assemble a Training Job directory. Does not upload. Excludes tok/, __pycache__, logs.
  local PACK="$1"
  local STAGING="${HALO_STAGING:-/workspace/halo-staging}"
  rm -rf "$PACK"; mkdir -p "$PACK/scripts" "$PACK/round2" "$PACK/data"
  python3 - "$REPO" "$STAGING" "$HERE" "$PACK" <<'PY'
import os, shutil, sys
repo, staging, here, pack = sys.argv[1:5]
ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tok", "*.md", "*.txt", "*.sh", "*.json", "gt_*.json")
# Modal add_local_dir ignores for interp/hcr/eval/ladder (see modal_pivot_eval.py).
pairs = [
    (os.path.join(repo, "interp") if os.path.isdir(os.path.join(repo, "interp")) else os.path.join(staging, "interp"), "interp",
     shutil.ignore_patterns("__pycache__", "*.pyc", "gt_*.json", "tools_r0.py")),
    (os.path.join(repo, "hcr") if os.path.isdir(os.path.join(repo, "hcr")) else os.path.join(staging, "hcr"), "hcr",
     shutil.ignore_patterns("__pycache__", "*.json")),
    (os.path.join(repo, "eval") if os.path.isdir(os.path.join(repo, "eval")) else os.path.join(staging, "eval"), "eval",
     shutil.ignore_patterns("__pycache__")),
    (os.path.join(repo, "ladder") if os.path.isdir(os.path.join(repo, "ladder")) else os.path.join(staging, "ladder"), "ladder",
     shutil.ignore_patterns("__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh")),
]
for src, name, ign in pairs:
    if not os.path.isdir(src):
        raise SystemExit(f"pack: missing {src}")
    shutil.copytree(src, os.path.join(pack, name), ignore=ign)
# r2_second_pass + regress + entrypoints
r2 = os.path.join(repo, "round2", "r2_second_pass.py")
if not os.path.isfile(r2):
    raise SystemExit("pack: missing round2/r2_second_pass.py")
shutil.copy2(r2, os.path.join(pack, "round2", "r2_second_pass.py"))
reg = os.path.join(repo, "scripts", "regress.py")
if not os.path.isfile(reg):
    reg = os.path.join(staging, "scripts", "regress.py")
shutil.copy2(reg, os.path.join(pack, "scripts", "regress.py"))
for fn in ("backup_eval.py", "config.py", "pins.json", "run_container.sh", "Dockerfile"):
    shutil.copy2(os.path.join(here, fn), os.path.join(pack, fn))
shutil.copy2(os.path.join(here, "..", "pivot", "modal", "pivot_stage_eval.py"), os.path.join(pack, "pivot_stage_eval.py"))
# Optional local data (adapter + HF snapshot) — never copied unless BACKUP_DATA_SRC is set.
src_data = os.environ.get("BACKUP_DATA_SRC", "")
if src_data:
    for n in ("checkpoints", "hf"):
        p = os.path.join(src_data, n)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(pack, "data", n), symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
print("packed", pack)
PY
  chmod +x "$PACK/run_container.sh"
}

run_preflight() {
  python3 "$HERE/preflight.py" > "$D/preflight_$TAG.log" 2>&1
  if grep -q '^PREFLIGHT_OK' "$D/preflight_$TAG.log"; then
    echo "preflight OK $TAG (log $D/preflight_$TAG.log)"; return 0
  fi
  echo "PREFLIGHT FAILED for $TAG (no GPU spawned); see $D/preflight_$TAG.log" >&2
  tail -20 "$D/preflight_$TAG.log" >&2
  return 1
}

if [ "$PFONLY" = 1 ]; then run_preflight; exit $(( $? == 0 ? 0 : 4 )); fi

if [ "$PACKONLY" = 1 ]; then
  pack_job "$D/pack_$TAG"
  echo "PACK_ONLY $D/pack_$TAG (not uploaded)"
  exit 0
fi

PLAN="would: (1) local CPU preflight (2) pack job dir (3) baseten train push --config config.py --accelerator H200 --output json  (4) watchdog: baseten train job stop --job-id <id> --yes at +$((DL+12))s"
if [ "$DRY" = 1 ]; then
  echo "DRY RUN (add --launch to launch): $PLAN"
  exit 0
fi

# ---- --launch path (not taken in this prep; kept so the script is complete) ----
# Auth must already be in the environment (name BASETEN_API_KEY). Never print its value.
if [ -z "${BASETEN_API_KEY:-}" ]; then echo "REFUSED: BASETEN_API_KEY is not set" >&2; exit 5; fi
if [ -z "${BASETEN_BIN:-}" ] && ! command -v baseten >/dev/null 2>&1; then
  echo "REFUSED: baseten CLI not on PATH (set BASETEN_BIN)" >&2; exit 5
fi
BASETEN=${BASETEN_BIN:-baseten}
run_preflight || exit 4
PACK="$D/pack_$TAG"
pack_job "$PACK"
export PIVOT_STAGE=$STAGE PIVOT_ARM=$ARM PIVOT_SEED=$SEED PIVOT_DEADLINE_S=$DL PIVOT_LAUNCH_TS=$(date +%s.%N)
echo "launch_utc $(date -u +%FT%TZ) $TAG deadline_s $DL cap $CAP" | tee -a "$D/launches.txt"
# Submit from the pack so uploaded source matches the image layout. timeout the client, not the job.
LOG="$D/baseten_$TAG.log"
timeout -s INT 180 "$BASETEN" train push --config "$PACK/config.py" --accelerator H200 --output json > "$LOG" 2>&1 < /dev/null || {
  echo "SPAWN_FAILED (no retry)" | tee -a "$D/launches.txt"; tail -20 "$LOG"; exit 1
}
# job id is opaque; never print secrets that might appear in the log
JOB=$(python3 - "$LOG" <<'PY2'
import json, re, sys
text = open(sys.argv[1]).read()
job = ""
try:
    d = json.loads(text)
    job = d.get("job_id") or d.get("id") or (d.get("training_job") or {}).get("id") or ""
except Exception:
    pass
if not job:
    m = re.search(r"job[_-]?id[^A-Za-z0-9_-]+([A-Za-z0-9_-]{6,})", text, re.I)
    job = m.group(1) if m else ""
print(job)
PY2
)
if [ -z "$JOB" ]; then echo "SPAWN_FAILED (no job id, no retry)" | tee -a "$D/launches.txt"; cat "$LOG"; exit 1; fi
echo "$JOB" > "$D/SPAWNED_$TAG"
echo "spawned $TAG job $JOB"
# watchdog: stop the job at deadline+12 s, then exit. Never retry.
W=$(( DL + 12 ))
setsid nohup bash -c "sleep $W; $BASETEN train job stop --job-id $JOB --yes && echo \"watchdog stop issued for $JOB at \$(date -u +%FT%TZ)\" >> $D/launches.txt" >/dev/null 2>&1 < /dev/null &
echo "watchdog pid $! stop_at +${W}s"
echo spawn_ok

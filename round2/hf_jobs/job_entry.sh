#!/usr/bin/env bash
# TL-20 job entry, run inside the HF job: bash /bucket/code/$CODE_SHA/round2/hf_jobs/job_entry.sh KIND [args]
#   KIND l3 N        L3 pass N (l3_passes.py --first-pass N --passes 1), outputs mirrored to /bucket/out/l3_pN_$HF_JOB_ID/
#   KIND general ... general_check.py (extra args passed through), outputs mirrored to /bucket/out/general_$HF_JOB_ID/
#   KIND preflight   CPU twin: dry runs of l3_eval, l3_passes and general_check (real dataset download), bucket write/read check
# Prints environment variable NAMES only, never values (HF_JOB_FLAVOR and HF_JOB_ID aside).
set -euo pipefail

KIND="${1:?usage: job_entry.sh KIND [args]; KIND is l3, general or preflight}"
shift
: "${CODE_SHA:?CODE_SHA is not set}"
JOB_ID="${HF_JOB_ID:-nojobid-$(date -u +%Y%m%dT%H%M%SZ)}"
# which adapter this job loads: EFF_ADAPTER=ckpt50 (default, every earlier job) or ckpt40 (round2/hf_jobs/ckpt3040); pins in eff/adapter_select.sh
source "$(dirname "$0")/eff/adapter_select.sh"
eff_adapter_vars "${EFF_ADAPTER:-ckpt50}"

die() { echo "FATAL: $*" >&2; exit 2; }

case "$KIND" in
  l3)
    PASS="${1:?l3 needs the pass index}"
    shift
    [[ "$PASS" =~ ^[0-9]+$ ]] || die "pass index must be a non-negative integer"
    RUN="l3_p${PASS}_${JOB_ID}" ;;
  general) RUN="general_${JOB_ID}" ;;
  preflight) RUN="preflight_${JOB_ID}" ;;
  *) die "unknown kind $KIND (l3|general|preflight)" ;;
esac
OUT_REMOTE="/bucket/out/$RUN"
echo "[entry] kind=$KIND run=$RUN code=$CODE_SHA start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# 1. Code from the bucket pack.
SRC="/bucket/code/$CODE_SHA"
[ -d "$SRC" ] || die "code pack $SRC not found in the bucket"
rm -rf /tmp/code
cp -r "$SRC" /tmp/code
cd /tmp/code
export PYTHONPATH="/tmp/code${PYTHONPATH:+:$PYTHONPATH}:/tmp/pylib"   # pylib last: the image's packages win
export NLTK_DATA=/tmp/nltk_data

# 2. IFEval scoring dependencies (fail the job clearly: the scorer cannot run without them).
installed=0
for attempt in 1 2 3; do
  if python3 -m pip install --quiet --no-deps --target /tmp/pylib langdetect immutabledict nltk; then installed=1; break; fi
  echo "[entry] pip install attempt $attempt failed" >&2
  sleep $((attempt * 5))
done
[ "$installed" = 1 ] || die "pip install langdetect immutabledict nltk failed 3 times; IFEval scoring needs them"
if ! python3 -c "import nltk, langdetect, immutabledict" 2>/dev/null; then
  # --no-deps: add only nltk's pure-python dependencies the image lacks (still last on PYTHONPATH)
  python3 -m pip install --quiet --no-deps --target /tmp/pylib click defusedxml joblib regex tqdm || die "nltk dependency install failed"
  python3 -c "import nltk, langdetect, immutabledict" || die "nltk/langdetect/immutabledict do not import"
fi
python3 -c "import nltk, sys; sys.exit(0 if nltk.download('punkt_tab', download_dir='/tmp/nltk_data', quiet=True) else 1)" \
  || die "nltk punkt_tab download failed; IFEval scoring needs it"

# 3. Adapter integrity.
eff_verify_adapter "${EFF_ADAPTER:-ckpt50}"

# 4. Environment report.
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || echo "[entry] nvidia-smi not present"
df -h /tmp /bucket 2>/dev/null || true
mkdir -p "$OUT_REMOTE"
python3 - "$OUT_REMOTE/JOB_ENV.json" "$KIND" "$RUN" <<'PY'
import importlib, json, os, platform, sys, time
vers = {"python": platform.python_version()}
for m in ("torch", "transformers", "peft", "huggingface_hub", "datasets", "pandas", "pyarrow", "nltk", "langdetect"):
    try:
        vers[m] = getattr(importlib.import_module(m), "__version__", "present")
    except Exception as e:
        vers[m] = f"absent ({type(e).__name__})"
cuda = None
try:
    import torch
    cuda = {"available": torch.cuda.is_available(), "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
except Exception:
    pass
info = {"kind": sys.argv[2], "run": sys.argv[3], "code_sha": os.environ.get("CODE_SHA"), "flavor": os.environ.get("HF_JOB_FLAVOR"),
        "job_id": os.environ.get("HF_JOB_ID"), "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": vers,
        "cuda": cuda, "env_names": sorted(os.environ)}
open(sys.argv[1], "w").write(json.dumps(info, indent=1))
print("[entry] versions", json.dumps(vers))
PY

# 5. The job.
case "$KIND" in
  l3)
    exec python3 round2/hf_jobs/sync_run.py --local /tmp/out --remote "$OUT_REMOTE" -- \
      python3 round2/hf_jobs/l3_passes.py --adapter "$ADAPTER" --first-pass "$PASS" --passes 1 --out /tmp/out "$@" ;;
  general)
    # resume of a cut general job: EFF_RESUME_FROM=/bucket/out/general_<old job id> is copied into /tmp/out and --resume is added
    # (general_check.py skips batches already recorded for both arms; the batch plan must be identical).
    if [ -n "${EFF_RESUME_FROM:-}" ]; then
      [ -d "$EFF_RESUME_FROM" ] || die "EFF_RESUME_FROM $EFF_RESUME_FROM not found"
      mkdir -p /tmp/out && cp -a "$EFF_RESUME_FROM"/. /tmp/out/ && rm -f /tmp/out/JOB_ENV.json
      set -- --resume "$@"
      echo "[entry] resume: copied $EFF_RESUME_FROM into /tmp/out ($(ls /tmp/out | wc -l) files)"
    fi
    exec python3 round2/hf_jobs/sync_run.py --local /tmp/out --remote "$OUT_REMOTE" -- \
      python3 round2/hf_jobs/general_check.py --adapter "$ADAPTER" --out /tmp/out --data-dir /tmp/hfdata "$@" ;;
  preflight)
    python3 competition/l3_eval/l3_eval.py --adapter "$ADAPTER" --seeds 3 --dry-run | tee /tmp/pf_l3_eval.log
    tail -n1 /tmp/pf_l3_eval.log | grep -qx DRYRUN_OK || die "l3_eval dry run failed"
    python3 round2/hf_jobs/l3_passes.py --adapter "$ADAPTER" --dry-run --first-pass 1 | tee /tmp/pf_l3_passes.log
    tail -n1 /tmp/pf_l3_passes.log | grep -qx WRAPPER_DRYRUN_OK || die "l3_passes dry run failed"
    # Tokenizer and chat template of the pinned base (no weights), so the dry run renders every prompt, tools included.
    python3 -c "import sys; sys.path.insert(0, 'competition/l3_eval'); import l3_eval; from huggingface_hub import snapshot_download as s; \
print(s(l3_eval.BASE_MODEL, revision=l3_eval.BASE_REVISION, token=False, local_dir='/tmp/basetok', \
allow_patterns=['*.json', '*.jinja', '*.py', '*.model', '*.txt', '*.tiktoken']))" || die "base tokenizer download failed"
    python3 round2/hf_jobs/general_check.py --adapter "$ADAPTER" --out /tmp/out --dry-run --data-dir /tmp/hfdata \
      --tokenizer-dir /tmp/basetok | tee /tmp/pf_general.log
    tail -n1 /tmp/pf_general.log | grep -qx GENERAL_DRYRUN_OK || die "general_check dry run failed"
    cp /tmp/pf_*.log "$OUT_REMOTE/"
    [ -d /tmp/out ] && cp -r /tmp/out "$OUT_REMOTE/general_dryrun_out"
    probe="$OUT_REMOTE/write_probe.txt"
    echo "probe $RUN $(date -u +%s)" > "$probe"
    grep -q "^probe $RUN " "$probe" || die "bucket write/read-back failed"
    echo "PREFLIGHT_JOB_OK" | tee "$OUT_REMOTE/PREFLIGHT_JOB_OK" ;;
esac

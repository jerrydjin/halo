#!/usr/bin/env bash
# Efficiency-shot job entry, run inside the HF job:  bash /bucket/code/$CODE_SHA/round2/hf_jobs/eff/eff_job_entry.sh KIND RUN_NAME [args]
#   KIND sample  (vLLM image)  eff_sample_job.py  [args]          outputs mirrored to /bucket/out/eff/RUN_NAME_$HF_JOB_ID/
#   KIND train   (Halo image)  eff_train_job.py   [args]
#   KIND eval    (Halo image)  eff_eval.py        [args]
#   KIND target  (vLLM image)  eff_target_job.py  [args]   ckpt-50 / ckpt-40 (/ base) on a fresh L3 seed block (round2/hf_jobs/ckpt3040/PREREG.md)
# Never prints environment variable values (names only). Exits non-zero on any integrity failure before work starts.
set -euo pipefail
KIND="${1:?usage: eff_job_entry.sh KIND RUN_NAME [args]}"; shift
NAME="${1:?usage: eff_job_entry.sh KIND RUN_NAME [args]}"; shift
: "${CODE_SHA:?CODE_SHA is not set}"
export EFF_JOB_START="$(date +%s)"
JOB_ID="${HF_JOB_ID:-nojobid-$(date -u +%Y%m%dT%H%M%SZ)}"
die() { echo "FATAL: $*" >&2; exit 2; }
case "$KIND" in sample|train|eval|tokens|target) ;; *) die "unknown kind $KIND (sample|train|eval|tokens|target)";; esac
[[ "$NAME" =~ ^[a-z0-9_-]+$ ]] || die "RUN_NAME must be [a-z0-9_-]+"
RUN="${NAME}_${JOB_ID}"
OUT_REMOTE="/bucket/out/eff/$RUN"
echo "[eff-entry] kind=$KIND run=$RUN code=$CODE_SHA start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

SRC="/bucket/code/$CODE_SHA"
[ -d "$SRC" ] || die "code pack $SRC not found in the bucket"
rm -rf /tmp/code && cp -r "$SRC" /tmp/code && cd /tmp/code
export PIVOT_STAGING=/tmp/code HALO_STAGING=/tmp/code TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# sft_health_gate lives in competition/interp_env; the Halo image's /workspace has no such dir, so expose just that module
# (a one-file shim dir, so interp_env's generic names such as tools/protocol/loop cannot shadow anything).
mkdir -p /tmp/effpath && ln -sf /tmp/code/competition/interp_env/sft_health_gate.py /tmp/effpath/sft_health_gate.py
export PYTHONPATH="/tmp/effpath${PYTHONPATH:+:$PYTHONPATH}"

# Python: on the vLLM image the interpreter that owns vllm (its shebang; /opt/uv fallback), as Modal's SYMLINK_PY did.
PY=python3
if [ "$KIND" = sample ] || [ "$KIND" = tokens ] || [ "$KIND" = target ]; then
  P=$(head -1 "$(command -v vllm)" | sed -e 's/^#!//' -e 's/ .*//')
  case "$P" in ''|/usr/bin/env*) P=$(ls /opt/uv/python/*/bin/python3 2>/dev/null | head -1);; esac
  [ -x "$P" ] || die "no interpreter owning vllm found"
  PY="$P"
  "$PY" -c "import importlib.util as u; assert u.find_spec('vllm') and u.find_spec('transformers') and u.find_spec('huggingface_hub')" || die "vllm python lacks vllm/transformers/huggingface_hub"
fi
echo "[eff-entry] python $("$PY" --version 2>&1) at $PY"

source "$(dirname "$0")/adapter_select.sh"
eff_verify_adapter ckpt50
if [ "$KIND" = target ]; then eff_verify_adapter ckpt40; fi   # the ckpt-3040 target job loads both adapters
echo "[eff-entry] OK adapter sha256 pins"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv || echo "[eff-entry] nvidia-smi not present"
df -h /tmp 2>/dev/null | tail -1 || true
mkdir -p "$OUT_REMOTE"
export EFF_OUT_REMOTE="$OUT_REMOTE"
"$PY" - "$OUT_REMOTE/JOB_ENV.json" "$KIND" "$RUN" <<'PYEOF'
import importlib, json, os, platform, sys, time
v = {"python": platform.python_version()}
for m in ("torch", "transformers", "peft", "vllm", "huggingface_hub", "halo"):
    try: v[m] = getattr(importlib.import_module(m), "__version__", "present")
    except Exception as e: v[m] = f"absent ({type(e).__name__})"
info = {"kind": sys.argv[2], "run": sys.argv[3], "code_sha": os.environ.get("CODE_SHA"), "flavor": os.environ.get("HF_JOB_FLAVOR"),
        "job_id": os.environ.get("HF_JOB_ID"), "timeout": os.environ.get("HF_JOB_TIMEOUT"), "disk_gb": os.environ.get("HF_JOB_DISK_GB"),
        "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "versions": v, "env_names": sorted(os.environ)}
open(sys.argv[1], "w").write(json.dumps(info, indent=1)); print("[eff-entry] versions", json.dumps(v))
PYEOF

case "$KIND" in
  sample) SCRIPT=round2/hf_jobs/eff/eff_sample_job.py ;;
  train)  SCRIPT=round2/hf_jobs/eff/eff_train_job.py ;;
  eval)   SCRIPT=round2/hf_jobs/eff/eff_eval.py ;;
  tokens) SCRIPT=round2/hf_jobs/eff/eff_tokens_job.py ;;
  target) SCRIPT=round2/hf_jobs/eff/eff_target_job.py ;;
esac
exec "$PY" round2/hf_jobs/sync_run.py --local /tmp/out --remote "$OUT_REMOTE" -- "$PY" "$SCRIPT" --out /tmp/out "$@"

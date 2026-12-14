#!/usr/bin/env bash
# Copy the adapter, the Mini HF snapshot, and eval outputs OFF the Modal volume halo-runs
# onto the local box, ready to pack into a Baseten job (BACKUP_DATA_SRC).
# DRY BY DEFAULT. --launch would run `modal volume get`. That is CPU-side but may incur
# egress; do not run it until Jerry says so. This script never starts a GPU.
# Usage: bash export_from_modal.sh [--launch] [LOCAL_DEST]
set -euo pipefail
LAUNCH=0; ARGS=()
for a in "$@"; do if [ "$a" = "--launch" ]; then LAUNCH=1; else ARGS+=("$a"); fi; done
set -- "${ARGS[@]:-}"
DEST=${1:-/workspace/halo-staging/backup_data}
MODAL=${PIVOT_MODAL_BIN:-/workspace/modal-venv/bin/modal}
VOL=halo-runs
# Paths on the volume (see modal_pivot_eval.ENV and pivot_stage_eval.CKPT).
PATHS=(
  "checkpoints/interp-pivot-mini-lora"
  "checkpoints/interp-round1-mini-lora/checkpoint-52"
  "hf"
  "pivot/eval"
)
echo "volume $VOL dest $DEST"
echo "would get:"
for p in "${PATHS[@]}"; do echo "  $MODAL volume get $VOL $p $DEST/$p"; done
if [ "$LAUNCH" != 1 ]; then
  echo "DRY RUN (add --launch to download). No GPU. Possible Modal egress on --launch."
  exit 0
fi
mkdir -p "$DEST"
for p in "${PATHS[@]}"; do
  mkdir -p "$DEST/$(dirname "$p")"
  echo "GET $p"
  "$MODAL" volume get "$VOL" "$p" "$DEST/$p"
done
echo "export done: $DEST"
# Record names and sizes only, never file contents.
python3 - "$DEST" <<'PY'
import os, sys
root = sys.argv[1]
for dirpath, dirs, files in os.walk(root):
    dirs.sort(); files.sort()
    for fn in files:
        p = os.path.join(dirpath, fn)
        print(os.path.relpath(p, root), os.path.getsize(p))
PY

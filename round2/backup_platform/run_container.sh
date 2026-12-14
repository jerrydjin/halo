#!/usr/bin/env bash
# Runs inside the packed job / image. Called by Baseten start_commands. Not a launcher.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
# Image layout uses /code; a Training Job pack uses the uploaded directory as cwd.
if [ -d /code/eval ] || [ -f /code/backup_eval.py ]; then
  CODE=/code
else
  CODE="$ROOT"
  mkdir -p /code
  # Make Modal-style /code paths available without copying weights.
  for d in interp hcr eval ladder round2 scripts; do
    if [ -e "$ROOT/$d" ] && [ ! -e "/code/$d" ]; then ln -s "$ROOT/$d" "/code/$d"; fi
  done
  for f in backup_eval.py pivot_stage_eval.py pins.json; do
    if [ -e "$ROOT/$f" ] && [ ! -e "/code/$f" ]; then ln -s "$ROOT/$f" "/code/$f"; fi
  done
fi
export PYTHONPATH="$CODE:$CODE/eval:$CODE/scripts:$CODE/interp:$CODE/ladder:$CODE/round2:$CODE/hcr:${PYTHONPATH:-}"
# Data: prefer an already-populated /mnt/halo; otherwise the pack's data/ directory.
if [ ! -d /mnt/halo/hf ] && [ -d "$ROOT/data" ]; then
  mkdir -p /mnt/halo
  for n in checkpoints hf pivot; do
    if [ -e "$ROOT/data/$n" ] && [ ! -e "/mnt/halo/$n" ]; then ln -s "$ROOT/data/$n" "/mnt/halo/$n"; fi
  done
fi
export BACKUP_DATA_ROOT="${BACKUP_DATA_ROOT:-/mnt/halo}"
export HF_HOME="${HF_HOME:-/mnt/halo/hf}"
exec python3 "$CODE/backup_eval.py"

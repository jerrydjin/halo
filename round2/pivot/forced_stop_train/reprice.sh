#!/usr/bin/env bash
# Re-price follow-up forced-stop sampling from the finished pilot: replaces the ASSUMED 15,000 tok/s prefill rate with the pilot's measured rate
# (total request prompt tokens / sampling_wall_s). One command, no network, $0.
# Usage: bash reprice.sh PILOT_RESULT_JSON [PILOT_SAMPLES_JSONL] [extra price.py args...]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PR="${1:?usage: reprice.sh PILOT_RESULT_JSON [PILOT_SAMPLES_JSONL]}"; shift
ARGS=(--pilot-result "$PR")
if [ $# -gt 0 ] && [ -f "$1" ]; then ARGS+=(--pilot-samples "$1"); shift; fi
PY="${PYTHON:-python3}"
exec "$PY" "$HERE/price.py" "${ARGS[@]}" "$@"

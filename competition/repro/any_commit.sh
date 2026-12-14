#!/usr/bin/env bash
# Self-contained entry point for run.command / eval_command / finetune.command.
# On the submission commit the package is in the checkout and this execs run.sh or competition/l3_eval/l3_eval.py.
# On the Halo base commit those files are absent: print BASE_COMMIT_NOOP and exit 0. There is no
# download path. The official manifest inlines this script (see submission.yaml) so the same
# command is runnable on a clean 12fac07e worktree, where this file does not exist.
#
#   bash competition/repro/any_commit.sh run [--dry-run] [--stage ...]
#   bash competition/repro/any_commit.sh eval [--adapter ID] [--repeats 3] [--seed 0] [--out DIR] [--dry-run]
set -euo pipefail

cmd="${1:-}"; shift || true
case "$cmd" in run|eval) ;; *)
  echo "any_commit.sh: first argument must be run or eval (got: ${cmd:-empty})" >&2
  exit 64
  ;;
esac

halo="${HALO_ROOT:-$PWD}"
halo="$(cd "$halo" && pwd)"

if [ ! -f "$halo/competition/repro/run.sh" ] || [ ! -f "$halo/competition/interp_env/eval_interp.py" ]; then
  rev="$(git -C "$halo" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "BASE_COMMIT_NOOP: this checkout (Halo ${rev}) does not contain competition/interp_env. The interpretability environment, recipe and eval harness exist only on the submission commit. This is an ft-* track: the score is the base model versus the adapter, both run on the submission commit, not a comparison of Halo at this base commit against Halo at ours. Exiting 0."
  exit 0
fi

export HALO_ROOT="$halo" INTERP_ROOT="${INTERP_ROOT:-$halo}"
export PYTHONPATH="$halo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export WANDB_MODE=disabled WANDB_DISABLED=true
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN WANDB_API_KEY WANDB_ACCESS_TOKEN
py="${PYTHON:-python}"
# Run from the Halo checkout so `python -m halo.cli` sees this commit's halo package.
cd "$halo"
case "$cmd" in
  run)  exec bash "$INTERP_ROOT/competition/repro/run.sh" "$@";;
  eval) exec "$py" "$INTERP_ROOT/competition/l3_eval/l3_eval.py" "$@";;   # L3@2048 single-step ladder eval (ckpt-50 screen harness), --seeds 3
esac

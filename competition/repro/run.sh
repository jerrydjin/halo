#!/usr/bin/env bash
# ckpt-50 candidate (thinkingmachines/Inkling-2-Mini, offline GRPO LoRA r16, L3 single-turn at 2048 tokens, 50 steps, one H200).
#   bash competition/repro/run.sh [--stage eval|all|data|train] [--adapter <hf-id|dir>] [--repeats N] [--seed N] [--dry-run]
#
# Which manifest command runs which stage (submission.yaml):
#   run.command       -> any_commit.sh run --stage eval --adapter jerrydjin/inkling-2-mini-halo-grpo-ckpt50 --repeats 3
#                        the 3-pass L3@2048 eval of the PUBLISHED ckpt-50 adapter versus base. No training, so it fits the judges' 30-minute budget.
#   finetune.command  -> any_commit.sh run --stage all
#                        the full GRPO repro (same config, data and seed as ckpt-50, max_steps capped at 50), then the same eval on the adapter it trained.
#
# Stages (default: eval, which never trains):
#   data   check the committed GRPO dataset (round2/pivot/grpo/data/grpo_offline_dataset.jsonl, in this repository): sha256 and 311 rows. Nothing is downloaded.
#   train  offline GRPO with round2/pivot/configs/grpo-pivot-mini-lora.yaml (same config, same data, seed 42, max_steps capped at 50) via round2/pivot/grpo/train_grpo_with_gate.py, which runs Halo's scripts/training/grpo/offline.py with the fail-fast health gate (the ckpt-50 run: 50 steps, 514 s of training on one H200).
#   eval   competition/l3_eval/l3_eval.py: base vs adapter on the 100 L3-full screen items, --repeats sampling passes (default 3).
# --adapter skips training and scores that adapter (a Hub id or a local dir); stage eval needs it unless train ran in the same call.
# --seed overrides the training seed (default: the config's seed, 42, which is what produced ckpt-50). The eval seeds are fixed by l3_eval.py.
# --dry-run validates everything that needs no GPU, no torch and no network, then exits; see the checks it prints.
#
# Rerun rules (AGENTS.md "The reproduce command"), and where this file keeps each:
#   - called through an interpreter (bash), never by executable bit;     - installs nothing (no pip/uv call anywhere in this file);
#   - no token, no upload: Hub and Weights-and-Biases keys are unset,     - public model and data only; logging off (report_to: none);
#     implicit Hub tokens off, Hub telemetry off, W&B disabled;           - all outputs under $OUT, outside the repository tree.
#   - No paid teacher API is used here; the GRPO data is committed, and its generation is documented in round2/pivot/grpo/.
# Everything but retraining and evaluating the model is a few seconds apart from the model download.
#
# HALO_ROOT    = the Halo checkout (the halo package and scripts/training/grpo/offline.py, used as cwd / PYTHONPATH). Defaults to $PWD.
# INTERP_ROOT  = the tree that holds competition/{interp_env,l3_eval,repro,configs} and round2/pivot. Defaults to the directory
#                two levels above this script (the submission checkout). On the Halo base commit those
#                files are absent: competition/repro/any_commit.sh prints BASE_COMMIT_NOOP and exits 0
#                (no download). The ft-* score is base model vs adapter, run on the submission commit.
set -euo pipefail

INTERP_ROOT="$(cd "${INTERP_ROOT:-$(dirname "${BASH_SOURCE[0]}")/../..}" && pwd)"
HALO_ROOT="$(cd "${HALO_ROOT:-$PWD}" && pwd)"
REPO="$HALO_ROOT"
PIVOT="$INTERP_ROOT/round2/pivot"
CONFIG="$PIVOT/configs/grpo-pivot-mini-lora.yaml"
GATE_CFG="$PIVOT/configs/grpo_health_gate_pivot.yaml"
TRAIN_WRAPPER="$PIVOT/grpo/train_grpo_with_gate.py"
L3_EVAL="$INTERP_ROOT/competition/l3_eval/l3_eval.py"
OUT="${OUT:-${HALO_OUT:-/tmp/halo-grpo-ckpt50}}"   # HALO_OUT is honoured when OUT is unset; always outside the repository tree (checked below)
PY="${PYTHON:-python}"
CONFIG_SHA256="a56487d4346350baf8f58898e93994024a274cc6c1599f5b9ff28ba106274a9c"   # round2/pivot/configs/grpo-pivot-mini-lora.yaml as ckpt-50 was trained (submission.yaml run.config)
GRPO_DATA_SHA256="161305c08fec7fdedef945b8325e22ef525259da325294afd9e56625d6935e8a"   # round2/pivot/grpo/data/grpo_offline_dataset.jsonl as ckpt-50 was trained (311 groups)
GRPO_DATA_ROWS=311
MAX_STEPS=50       # ckpt-50 = step 50; the derived config never trains longer than this
STAGE=eval; ADAPTER=""; REPEATS=3; SEED=""; DRY=0
PUBLISHED_ADAPTER="jerrydjin/inkling-2-mini-halo-grpo-ckpt50"   # the public Hub id of the ckpt-50 adapter

while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2;;
    --adapter) ADAPTER="$2"; shift 2;;
    --repeats) REPEATS="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 0;;
    *) echo "run.sh: unknown argument: $1 (try --help)" >&2; exit 64;;
  esac
done
case "$STAGE" in all|data|train|eval) ;; *) echo "run.sh: --stage must be all, data, train or eval" >&2; exit 64;; esac

# --- the environment the rerun rules ask for -----------------------------------------------------------------------------
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN WANDB_API_KEY WANDB_ACCESS_TOKEN WANDB_LOGIN
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_SILENT=true
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HALO_ROOT:$INTERP_ROOT/competition/interp_env${PYTHONPATH:+:$PYTHONPATH}"
case "$(cd "$(dirname "$OUT")" 2>/dev/null && pwd)/$(basename "$OUT")" in
  "$REPO"|"$REPO"/*|"$INTERP_ROOT"|"$INTERP_ROOT"/*) echo "run.sh: OUT=$OUT is inside the repository tree; choose a path outside it" >&2; exit 64;;
esac
mkdir -p "$OUT"
say() { printf '[run.sh] %s\n' "$*"; }

# The config's dataset entry: a repo-relative path (the committed GRPO data). A TODO-* value would be a publish placeholder and is reported, never guessed.
DATASET_ID="$("$PY" - "$CONFIG" <<'PYEOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))["dataset"]
print(d[0] if isinstance(d, list) else d)
PYEOF
)"
case "$DATASET_ID" in /*) DATA_FILE="$DATASET_ID";; *) DATA_FILE="$INTERP_ROOT/$DATASET_ID";; esac

sha_check() {   # $1 = file; prints the sha and row count it found
  local got rows
  got="$(sha256sum "$1" | cut -d' ' -f1)"; rows="$(wc -l < "$1")"
  if [ "$got" != "$GRPO_DATA_SHA256" ] || [ "$rows" -ne "$GRPO_DATA_ROWS" ]; then
    echo "run.sh: $1 is not the GRPO dataset ckpt-50 was trained on (sha256 $got, $rows rows; expected $GRPO_DATA_SHA256, $GRPO_DATA_ROWS rows)" >&2; return 1
  fi
  say "dataset ok: $rows rows, sha256 ${got:0:16}"
}

config_check() {
  local got; got="$(sha256sum "$CONFIG" | cut -d' ' -f1)"
  [ "$got" = "$CONFIG_SHA256" ] || { echo "run.sh: $CONFIG is not the config ckpt-50 was trained with (sha256 $got, expected $CONFIG_SHA256)" >&2; return 1; }
  say "config ok: ${CONFIG#"$INTERP_ROOT"/} sha256 ${got:0:16}"
}

derived_config() {   # $1 = dataset file, $2 = adapter output dir, $3 = out path. Same recipe and seed, local data path, outputs under $OUT, steps capped at $MAX_STEPS. Prints the resolved settings.
  "$PY" - "$CONFIG" "$1" "$2" "$3" "$MAX_STEPS" "$SEED" <<'PYEOF'
import sys, yaml
cfg, data, outdir, dst, cap, seed = sys.argv[1:7]
c = yaml.safe_load(open(cfg))
c["dataset"] = [data]; c["output_dir"] = outdir; c["report_to"] = "none"
c["max_steps"] = min(int(c.get("max_steps", cap)), int(cap))
if seed: c["seed"] = int(seed)
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
print("resolved: model=%s lora=r%s/a%s loss=%s adv=%s seed=%s max_steps=%s max_completion=%s lr=%s accum=%s report_to=%s dataset=%s output_dir=%s" % (
    c["model_name_or_path"], c.get("lora_r"), c.get("lora_alpha"), c.get("loss_type"), c.get("advantage_method"), c["seed"], c["max_steps"],
    c.get("max_completion_length"), c.get("learning_rate"), c.get("gradient_accumulation_steps"), c["report_to"], c["dataset"][0], c["output_dir"]))
PYEOF
}

# ===================================================================================================================
if [ "$DRY" = 1 ]; then
  say "DRY RUN: no GPU, no torch import, no model weights, no network, nothing written inside the repo"
  mkdir -p "$OUT/dry"; marker="$OUT/dry/.marker"; touch "$marker"; sleep 1
  fail=0; ok() { say "ok   - $*"; }; bad() { say "FAIL - $*"; fail=1; }

  bash -n "${BASH_SOURCE[0]}" && ok "bash -n run.sh"
  if grep -Ev '^\s*#' "${BASH_SOURCE[0]}" | grep -Eq '(^|[^[:alnum:]_.-])(pip3?|uv|apt(-get)?|conda) +(install|sync|add)|python[0-9.]* +-m +pip'; then bad "run.sh installs something"; else ok "run.sh installs nothing"; fi
  # Paid teacher APIs and experiment logins must not appear in this file (names are split so this check does not match itself).
  _or="open$(printf r)outer"; _wb="wandb"
  if grep -Ei "${_or}|${_wb}\.(init|login)|report_to:[[:space:]]*${_wb}" "${BASH_SOURCE[0]}"; then bad "run.sh mentions a teacher API or a W&B report target"; else ok "run.sh does not mention a teacher API or a W&B report target"; fi
  unset _or _wb
  if [ -z "${HF_TOKEN:-}" ] && [ -z "${HUGGING_FACE_HUB_TOKEN:-}" ] && [ -z "${WANDB_API_KEY:-}" ]; then ok "no Hub or W&B token in the environment"; else bad "a Hub or W&B token is set"; fi
  [ "${WANDB_MODE:-}" = "disabled" ] && [ "${WANDB_DISABLED:-}" = "true" ] && ok "W&B disabled (WANDB_MODE=disabled, WANDB_DISABLED=true)" || bad "W&B is not disabled"

  # The dry run needs only yaml (pure python). The training stack is probed, not required: it is a train-stage dependency, and importing torch here would make a
  # CPU box with a broken or missing torch fail a check that has nothing to do with the recipe.
  "$PY" -c "import yaml" 2>/dev/null && ok "imports: yaml (the dry run imports no torch)" || bad "python module yaml is missing for $PY"
  if _imp="$("$PY" -c "import torch, transformers, peft, trl, halo" 2>&1)"; then ok "training stack importable here: torch transformers peft trl halo"; else say "note - training stack not importable here (train stage needs it; this dry run does not): $(printf '%s' "$_imp" | tail -1 | cut -c1-160)"; fi
  unset _imp

  say "stage: $STAGE$( [ "$STAGE" = eval ] && printf '%s' ' (run.command: eval of the published ckpt-50 adapter versus base, no training)' || printf '%s' ' (finetune.command: GRPO training then eval)')"
  if [ "$STAGE" = eval ]; then
    case "${ADAPTER:-$PUBLISHED_ADAPTER}" in
      TODO-HF-ORG/*) say "TODO - adapter is a publish placeholder: the dry run does not need it; a real run stops with a clear error";;
      *) ok "adapter: ${ADAPTER:-$PUBLISHED_ADAPTER}";;
    esac
  else
  # 1. the recipe: the exact config and the exact data ckpt-50 was trained on
  config_check && ok "run.config is the ckpt-50 GRPO config" || bad "GRPO config differs from the one ckpt-50 was trained with"
  case "$DATASET_ID" in [T]ODO*|*[T]ODO*) say "TODO - config dataset is still the publish placeholder '$DATASET_ID' (Jerry-owned); not guessed";; *) ok "config dataset entry: $DATASET_ID (committed in this repository, no download)";; esac
  if [ -f "$DATA_FILE" ]; then sha_check "$DATA_FILE" && ok "GRPO dataset matches the ckpt-50 training data" || bad "GRPO dataset sha256 or row count"; else bad "GRPO dataset file is missing: $DATA_FILE"; fi
  # 2. the derived config this run would train with: same recipe, steps capped
  if resolved="$(derived_config "$DATA_FILE" "$OUT/adapter" "$OUT/dry/config.yaml")"; then
    echo "$resolved"
    echo "$resolved" | grep -q "model=thinkingmachines/Inkling-2-Mini " && echo "$resolved" | grep -q " max_steps=$MAX_STEPS " && echo "$resolved" | grep -q "report_to=none" \
      && echo "$resolved" | grep -q " seed=${SEED:-42} " && ok "derived GRPO config: seed ${SEED:-42}, max_steps $MAX_STEPS, report_to none, local data path" || bad "derived GRPO config has unexpected values"
  else bad "derived GRPO config"; fi
  # 3. the health gate and the training wrapper resolve (no torch: --resolve-only returns before any heavy import)
  [ -f "$GATE_CFG" ] && ok "health gate config present: ${GATE_CFG#"$INTERP_ROOT"/}" || bad "health gate config missing: $GATE_CFG"
  if [ -f "$TRAIN_WRAPPER" ]; then
    GATE_RESOLVE="$(cd "$REPO" && "$PY" "$TRAIN_WRAPPER" "$OUT/dry/config.yaml" --resolve-only 2>&1)" || true
    echo "$GATE_RESOLVE"
    echo "$GATE_RESOLVE" | grep -q "script=.*scripts/training/grpo/offline.py" \
      && ok "train_grpo_with_gate.py resolves scripts/training/grpo/offline.py (Halo's offline GRPO entrypoint)" \
      || bad "train_grpo_with_gate.py did not resolve scripts/training/grpo/offline.py"
  else bad "train_grpo_with_gate.py is missing: $TRAIN_WRAPPER"; fi
  fi
  # 4. the manifest: run/eval/finetune commands are python -c wrappers of the on-disk any_commit.sh, byte for byte
  if [ -f "$INTERP_ROOT/competition/submission.yaml" ] && [ -f "$INTERP_ROOT/competition/repro/any_commit.sh" ]; then
    "$PY" - "$INTERP_ROOT/competition/submission.yaml" "$INTERP_ROOT/competition/repro/any_commit.sh" <<'PYEOF' && ok "manifest run/eval/finetune commands are python -c wrappers of any_commit.sh" || bad "manifest command wrapper is out of date (regenerate from any_commit.sh)"
import sys, re, base64, yaml
from pathlib import Path
doc = yaml.safe_load(open(sys.argv[1])); src = Path(sys.argv[2]).read_bytes()
for label, cmd in (("run.command", doc["run"]["command"]), ("finetune.command", doc["finetune"]["command"]), ("eval_command", doc["finetune"]["eval_command"])):
    assert cmd.startswith("python -c "), label
    m = re.search(r'standard_b64decode\("([A-Za-z0-9+/=]+)"\)', cmd)
    assert m and base64.standard_b64decode(m.group(1)) == src, label + " does not embed the current any_commit.sh"
    print("manifest check ok:", label, "embeds any_commit.sh byte for byte (%d bytes)" % len(src))
assert doc["run"]["config"] == "round2/pivot/configs/grpo-pivot-mini-lora.yaml", "run.config is not the GRPO config"
print("manifest check ok: run.config =", doc["run"]["config"])
def tail(cmd):
    return cmd[cmd.index("sys.exit(r)") + len("sys.exit(r)"):].lstrip("\\'").strip()
want = {"run.command": "run --stage eval --adapter jerrydjin/inkling-2-mini-halo-grpo-ckpt50 --repeats 3",
        "finetune.command": "run --stage all"}
for label, cmd in (("run.command", doc["run"]["command"]), ("finetune.command", doc["finetune"]["command"])):
    got = tail(cmd)
    assert got == want[label], f"{label} passes {got!r} to any_commit.sh, expected {want[label]!r}"
    print(f"manifest check ok: {label} runs: any_commit.sh {got}")
PYEOF
  fi
  # 5. the eval harness (CPU, no model): vendored shas, seed list, 100 items, chunk plan, committed screen records re-scored
  "$PY" "$L3_EVAL" --adapter "${ADAPTER:-$PUBLISHED_ADAPTER}" --seeds "$REPEATS" --dry-run --out "$OUT/dry/l3_eval" > "$OUT/dry/l3_eval_dry.log" 2>&1 && grep -q '^DRYRUN_OK' "$OUT/dry/l3_eval_dry.log" && ok "l3_eval.py --dry-run: DRYRUN_OK" || bad "l3_eval.py --dry-run (see $OUT/dry/l3_eval_dry.log)"
  # 6. GRPO prep tests (reward formula, dataset invariants, config invariants, health verdict); pytest is not installed by this script, so skipped when absent
  if "$PY" -c "import pytest" 2>/dev/null; then
    "$PY" -m pytest -q -p no:cacheprovider "$PIVOT/grpo/test_grpo_prep.py" > "$OUT/dry/pytest.log" 2>&1 && ok "GRPO prep tests: $(tail -1 "$OUT/dry/pytest.log")" || bad "GRPO prep tests (see $OUT/dry/pytest.log)"
  else say "skip - GRPO prep tests (pytest is not importable here)"; fi

  touched="$(find "$REPO" "$INTERP_ROOT" -path '*/.git' -prune -o -type f -newer "$marker" -print | head -5)"   # catches ignored files (__pycache__, caches) too
  [ -z "$touched" ] && ok "repository tree untouched (no file in it was written)" || bad "run.sh wrote inside the repository: $touched"
  [ "$fail" = 0 ] && { say "DRY RUN PASSED (outputs in $OUT/dry)"; exit 0; } || { say "DRY RUN FAILED"; exit 1; }
fi

# ===================================================================================================================
need_real_dataset() {
  case "$DATASET_ID" in [T]ODO*|*[T]ODO*) echo "run.sh: the config's dataset entry is still a placeholder ($DATASET_ID); fill in the published dataset or the committed path" >&2; exit 2;; esac
  [ -f "$DATA_FILE" ] || { echo "run.sh: GRPO dataset not found: $DATA_FILE (it is committed in this repository at round2/pivot/grpo/data/)" >&2; exit 1; }
}

stage_data() {
  need_real_dataset
  config_check
  sha_check "$DATA_FILE"
}

stage_train() {
  stage_data
  derived_config "$DATA_FILE" "$OUT/adapter" "$OUT/config.yaml"
  say "training: train_grpo_with_gate.py $OUT/config.yaml (Halo offline GRPO, scripts/training/grpo/offline.py; health gate after 3 steps; LoRA r16, seed ${SEED:-42}, max_steps $MAX_STEPS, report_to=none, W&B disabled, no tokens)"
  export HALO_SFT_HEALTH_GATE="${HALO_SFT_HEALTH_GATE:-$GATE_CFG}" PIVOT_GRPO_OUT="$OUT/grpo_run"
  unset PIVOT_GRPO_STOP_TS
  mkdir -p "$PIVOT_GRPO_OUT"
  ( cd "$REPO" && "$PY" "$TRAIN_WRAPPER" "$OUT/config.yaml" ) 2>&1 | tee "$OUT/grpo.log"
  ADAPTER="$OUT/adapter/checkpoint-$MAX_STEPS"
  [ -f "$ADAPTER/adapter_config.json" ] || { ADAPTER="$(ls -td "$OUT"/adapter/checkpoint-*/ 2>/dev/null | head -1 || true)"; ADAPTER="${ADAPTER%/}"; }
  [ -n "$ADAPTER" ] && [ -f "$ADAPTER/adapter_config.json" ] || { echo "run.sh: training left no adapter under $OUT/adapter" >&2; exit 1; }
  say "adapter: $ADAPTER"
}

stage_eval() {
  [ -n "$ADAPTER" ] || ADAPTER="$PUBLISHED_ADAPTER"
  case "$ADAPTER" in TODO-HF-ORG/*) echo "run.sh: --adapter $ADAPTER is a publish placeholder; pass --adapter <hf-id|dir>." >&2; exit 2;; esac
  say "eval: base and adapter, $REPEATS sampling pass(es), L3@2048 (l3_eval.py)"
  "$PY" "$L3_EVAL" --adapter "$ADAPTER" --seeds "$REPEATS" --out "$OUT/eval"
}

# --adapter given: score it without retraining
case "$STAGE" in
  data)  stage_data;;
  train) stage_train;;
  eval)  stage_eval;;
  all)   if [ -z "$ADAPTER" ]; then stage_train; fi; stage_eval;;
esac
say "done; outputs in $OUT"

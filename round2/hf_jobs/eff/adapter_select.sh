# Sourced by round2/hf_jobs/job_entry.sh and round2/hf_jobs/eff/eff_job_entry.sh. Which preregistered adapters a job may load, and their pinned sha256.
#   eff_adapter_vars NAME      sets ADAPTER, ADAPTER_MODEL_SHA, ADAPTER_CONFIG_SHA for ckpt50 or ckpt40 (anything else is refused)
#   eff_verify_adapter NAME    checks both files of that adapter in the bucket against the pins; exits 2 on any mismatch
# EFF_BUCKET_ROOT (default /bucket) exists only so the CPU dry run can point at a sandbox copy of the bucket.
# ckpt50 = halo-runs checkpoints/interp-pivot-grpo-lora/checkpoint-50; ckpt40 = the same run's checkpoint-40 (round2/hf_jobs/ckpt3040/STATE.md).
eff_adapter_vars() {
  local root="${EFF_BUCKET_ROOT:-/bucket}"
  case "$1" in
    ckpt50) ADAPTER="$root/adapter/ckpt50"
            ADAPTER_MODEL_SHA=11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598
            ADAPTER_CONFIG_SHA=878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 ;;
    ckpt40) ADAPTER="$root/adapter/ckpt40"
            ADAPTER_MODEL_SHA=cbba8c93e0d4c3d3d0c1592d1bef361057f6fa033432487a5e9e5320d52a19ea
            ADAPTER_CONFIG_SHA=878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0 ;;
    *) echo "FATAL: adapter must be ckpt50 or ckpt40 (got: ${1:-empty})" >&2; exit 2 ;;
  esac
}
eff_verify_adapter() {
  eff_adapter_vars "$1"
  local pair f want got
  for pair in "adapter_model.safetensors:$ADAPTER_MODEL_SHA" "adapter_config.json:$ADAPTER_CONFIG_SHA"; do
    f="${pair%%:*}"; want="${pair#*:}"
    [ -f "$ADAPTER/$f" ] || { echo "FATAL: $ADAPTER/$f missing" >&2; exit 2; }
    got=$(sha256sum "$ADAPTER/$f" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "FATAL: $ADAPTER/$f sha256 $got != $want" >&2; exit 2; }
    echo "[entry] OK $1 sha256 $f $got"
  done
}

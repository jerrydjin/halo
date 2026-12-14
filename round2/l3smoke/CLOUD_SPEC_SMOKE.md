# SPEC: Modal smoke harness for the EXACT manifest eval_command (L3@2048), CPU preflight + GPU smoke

Write code only. No network, no Modal runs, no GPU, no secrets. Create files only under `round2/l3smoke/`. Commit on your branch.

Goal: run the manifest's `finetune.eval_command` (competition/submission.yaml) EXACTLY as written, from a clean checkout of the repo, inside a Modal container
that has NO /workspace/halo-staging, with exactly ONE substitution: the adapter placeholder `TODO-HF-ORG/TODO-ADAPTER-NAME` -> the ckpt-50 adapter on the volume
`/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50`. Nothing else in the command may change (it ends `--seeds 3`).
The harness must not edit the command text except that one string substitution, and must record the sha256 of the command before and after.

Requirements
1. `round2/l3smoke/modal_l3_smoke.py`, app name `l3-smoke`. Image `modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])`
   + env HF_HOME=/mnt/halo/hf, HF_DATASETS_CACHE=/mnt/halo/hf/datasets, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, TMPDIR=/tmp, HF_HUB_DISABLE_TELEMETRY=1.
   Add the clean checkout with `.add_local_dir(<checkout>, "/checkout", copy=True, ignore=[...])` where <checkout> is an env-free literal path argument resolved from
   `SMOKE_CHECKOUT` env at image build... NO: Modal definitions must not depend on env at runtime for the definition; take the checkout dir from the path of this file's
   sibling `checkout/` directory created next to the script (Path(__file__).parent / "checkout"), so the launcher copies nothing else. Volume `halo-runs` at /mnt/halo.
   The container must fail preflight if /workspace/halo-staging exists.
2. Two functions sharing KW0 (no gpu) and KW (gpu="H200"): `preflight()` CPU and `smoke()` GPU. Both run with cwd=/checkout.
   `smoke()` extracts `finetune.eval_command` from /checkout/competition/submission.yaml (pyyaml), substitutes the placeholder once (assert exactly one occurrence),
   runs it with `bash -c <command>` via subprocess in its own process group, cwd=/checkout, and streams stdout/stderr to /mnt/halo/l3smoke/<run>/eval.log.
   Spend guard: function timeout literal 2680 s and an in-process guard that SIGTERMs the process group when elapsed >= 2640 s (hard cap $4 at $0.001414/s H200:
   (2680+100)*0.001414 = $3.93). Commit the volume every 30 s and at the end so partial outputs survive a kill. Copy /tmp/halo-l3-eval (the eval's default --out) into
   /mnt/halo/l3smoke/<run>/out at the end and after each periodic commit if present.
   Write result.json: rc, elapsed, tripped, command sha before/after, substitution count, and the eval's log.json/summary.json if present.
3. `preflight()` (CPU): check /workspace/halo-staging absent; extract + substitute the command; run the command with `--dry-run` appended (bash -c "<cmd> --dry-run") and capture output,
   require DRYRUN_OK; check adapter dir exists with adapter_config.json and sha256 of adapter_model.safetensors == 11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598;
   check the base model snapshot fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 exists under /mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots; import torch/transformers/peft versions;
   check the command text contains `--seeds 3` and the placeholder exactly once before substitution. Print PREFLIGHT_JSON and PREFLIGHT_OK/FAIL.
   NOTE: l3_eval.py refuses the placeholder only in real mode, so the dry-run with placeholder is fine; but the smoke substitutes the real adapter.
4. Local entrypoints `preflight_main` and `smoke_main` that use `.spawn()` for smoke (print call id) ; smoke_main must be launched detached.
5. Literal timeouts only (no env-derived timeouts). retries=0.

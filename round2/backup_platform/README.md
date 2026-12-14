# Backup GPU platform for the final 3-seed eval

Prep only. Zero spend: no GPU or VM launch, no paid API call, no account sign-up, no image or GitHub push, no secret values printed. Written 5 Dec 2026 (Europe/London).

The official eval stays on Modal (workspace `jerrydjin`, H200 at $0.001414/s, volume `halo-runs`). This directory is a fallback so the E1/E2/E3 3-seed eval (base vs LoRA, 2048 tokens, same bodies as `round2/pivot/modal/modal_pivot_eval.py`) can run if Modal is unavailable.

## 1. Choice: Baseten Training Jobs, not Nebius

Picked **Baseten Training Jobs** on one **H200**, using the public Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, Halo `base_commit` `12fac07e14228bdd873c2dd06283f4f0325bb36f`, Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.

Why Baseten, despite a higher list price than Modal or Nebius:

- Halo's published partner offer lists **Baseten compute credits** (plus API credits for data generation). That is the same kind of credit that Training Jobs GPU minutes would draw, if Jerry's workspace has them applied and Training Jobs enabled.
- Halo's published Nebius offer is **Token Factory by Nebius**, for generating synthetic data with open models — a per-token inference product, not Nebius AI Cloud VMs or Serverless Jobs. Token Factory credits should not be assumed to pay for an H200 job. See the official competition page / README partner list (`partner_tracks` includes `baseten` and `nebius`).
- Training Jobs map cleanly onto the Modal function model: submit a container + start command, optional CPU-only job, cancel with `baseten train job stop --job-id <id> --yes`. A raw Nebius VM has idle-disk risk; Serverless Jobs are a closer analogue but need a Nebius AI Cloud account that is not configured here.
- The environment already has a `BASETEN_API_KEY` **name** (injected secret, nonempty). No Nebius CLI, config, or key is present. The key was **not** used and its value was never printed. Jerry still has to confirm it is the partner-credit workspace before any call.

Nebius remains the documented out-of-pocket fallback if Baseten Training Jobs is not enabled or the credits do not cover training GPU time. See `nebius_job.example.sh` (refuses to run).

### Comparison

| | Nebius AI Cloud | Baseten |
|---|---|---|
| H200 on-demand | **$5.40 / GPU-h**, billed per second. Regions: `eu-north1`, `eu-north2`, `eu-west1`, `us-central1`. | **$0.12500 / min = $7.50 / h**, partial minutes **round up**. |
| H100 on-demand | **$4.50 / GPU-h**, `eu-north1` only. | **$0.10833 / min = $6.50 / h**. |
| How to run this eval | **Serverless AI Jobs** (preferred over a raw VM): `nebius ai job create --image … --gpu h200:1 --timeout … --command …`. Jobs use Compute quotas and Compute prices; stop/delete with `nebius ai job delete`. A VM (`gpu-h200-sxm`) also works but can leave disk charges after the GPU stops. | **Training Jobs**, not a Truss inference deploy: `baseten train push --config config.py`. `Image(base_image=halo hopper-1.3.0)` + uploaded pack + `start_commands`. CPU-only jobs exist (omit `accelerator`) but are still billed. Do not use a Truss model deploy for this batch eval. |
| Stop | `nebius ai job delete $JOB_ID` | `baseten train job stop --job-id $ID --yes` (irreversible). A workspace **budget does not stop training jobs**. |
| Move data off Modal | `modal volume get halo-runs <path> <dest>` for `checkpoints/interp-pivot-mini-lora`, the Mini snapshot under `hf/`, and `pivot/eval`. Then mount/upload to a Nebius bucket or bake into the job. | Same export, then set `BACKUP_DATA_SRC` and pack into the Training Job (`data/`), or rely on Training Jobs `CacheConfig` / checkpoint sync (`BT_CHECKPOINT_DIR`). Prefer the public image **pull** (not billed) over a Baseten **image build** (billed). |
| Partner-credit fit | Weak for this job. Published Halo credit is Token Factory (synthetic data). AI Cloud Jobs would likely be out of pocket unless Jerry has separate AI Cloud credits. | Stronger fit. Published Halo credit is Baseten **compute** (and data-generation API). Still needs activation, Training Jobs access, and H200 enabled on the workspace. |
| This box | No CLI, no `~/.nebius`, no env key. | No CLI / no `~/.baseten`. Env name `BASETEN_API_KEY` is present and nonempty; unused. |

Pricing and docs cited (fetched 5 Dec 2026):

- Nebius prices: https://docs.nebius.com/compute/resources/pricing and https://nebius.com/prices
- Nebius VM types: https://docs.nebius.com/compute/virtual-machines/types
- Nebius Serverless Jobs: https://docs.nebius.com/serverless/quickstart/jobs , https://docs.nebius.com/cli/reference/ai/job/create
- Baseten instance prices: https://docs.baseten.co/deployment/resources and https://www.baseten.co/pricing/
- Baseten billing (per-minute, round up, training, budgets do not stop jobs): https://docs.baseten.co/organization/billing
- Baseten Training Jobs: https://docs.baseten.co/training/overview , https://docs.baseten.co/training/getting-started , https://docs.baseten.co/training/concepts/basics , https://docs.baseten.co/reference/sdk/training
- Stop: https://docs.baseten.co/reference/cli/baseten/train (`baseten train job stop --job-id … --yes`)

H100 is cheaper but unverified for this eval; the backup pin stays **H200** to match Modal and the official hardware.

## 2. Prices (E1 / E2 / E3, one H200)

Wall times are the Modal cost model in `round2/pivot/PIVOT_COST.txt`. Full arithmetic is in `COST.txt`.

| Stage | Wall (expected) | Modal expected / cap | Nebius expected / cap | **Baseten expected / cap** |
|---|---|---|---|---|
| E1 L3-full, 3 seeds × 2 arms | 2596 s | $3.67 / $4.28 | $3.89 / $4.50 | **$5.50 / $6.38** |
| E2 FULL task, 6 (arm, seed) passes | 3×1182 s + 3×1527 s | $11.49 / $28.21 | $12.19 / $29.70 | **$17.25 / $42.00** |
| E3 regression | 291 s billed (R1) | $0.41 / $0.41 | $0.44 / $0.45 | **$0.63 / $0.75** |
| **E1+E2+E3** |  | **$15.57 / $32.90** | **$16.52 / $34.65** | **$23.38 / $49.13** |

Baseten cap = `(ceil(function_timeout/60)+1) × $0.125` per launch (minute rounding plus one minute of cancel slack). E2 cap is six separate launches. The launcher refuses to start if worst-case + already-spent exceeds the approved cap.

List price is ~1.47× Modal. The reason to use Baseten is partner credits, not the sticker. If credits do not apply, Nebius Jobs at $5.40/h is the cheaper paid fallback (~1.06× Modal).

## 3. What is ready (local only)

Under `round2/backup_platform/`:

- `Dockerfile` — same base image and env as Modal's eval image, same code trees, same pins as labels. Not built here (no Docker on the box). **Preferred Baseten path does not build it**: Training Jobs pull the public image (pull is not billed) and upload the pack.
- `config.py` — Training Job spec (`JOB_SPEC` + `build_training_project()`). Importing it does not call the API. `truss` is not installed, so `training_project` is `None` until the CLI is present.
- `backup_eval.py` — entrypoint. Same stages, timeouts, and `pivot_stage_eval` bodies as Modal. `NullVolume.commit()`; in-container watchdog at deadline+5; refuses to run if the pinned Mini revision or the adapter is missing (no Hub fetch).
- `run_backup.sh` — **dry by default**. `--launch` is required to submit, and was not used. Hard cap, one launch per tag, local preflight gate, `baseten train job stop --yes` watchdog. `--preflight-only` and `--pack-only` are spend-free.
- `run_container.sh` — in-job start command.
- `export_from_modal.sh` — dry plan for `modal volume get` of the adapter, HF snapshot, and eval outputs. Not run with `--launch`.
- `preflight.py` / `test_preflight.py` — local CPU preflight.

Nothing was pushed. SFT and the evals themselves remain unapproved.

### Data movement (when Jerry says so)

```
bash round2/backup_platform/export_from_modal.sh          # dry plan
# after a go:
bash round2/backup_platform/export_from_modal.sh --launch /workspace/halo-staging/backup_data
BACKUP_DATA_SRC=/workspace/halo-staging/backup_data bash round2/backup_platform/run_backup.sh e1 <CAP>
```

Volume paths: `checkpoints/interp-pivot-mini-lora` (the pivot adapter; exists only after S2), `hf/` (must contain Mini revision `fcd43a42…`), optionally `pivot/eval`. The R1 adapter at `checkpoints/interp-round1-mini-lora/checkpoint-52` is listed only as a plumbing stand-in, not as the pivot eval target.

## 4. Local preflight

This box has no Docker and no torch/transformers/peft. Preflight runs in the system Python against the repo + `/workspace/halo-staging` trees (the same trees Modal `add_local_dir`s). It does **not** call Baseten or Modal.

```
bash round2/backup_platform/run_backup.sh e1 6.38 --preflight-only
# or: python3 round2/backup_platform/preflight.py
# or: python3 round2/backup_platform/test_preflight.py
```

A first-use **cloud** CPU Training Job would itself be spend (CPU minutes are billed) and was not run. The standing rule for this backup platform is: local preflight must pass before any cloud job; a cloud CPU twin, if wanted, needs its own tiny approved cap.

## 5. What Jerry must provide (auth step — not done)

No Nebius or Baseten CLI is installed. No `~/.baseten` or `~/.nebius`. Prepared up to, but not including, any authenticated call.

1. **Confirm the existing `BASETEN_API_KEY`** already in this box's environment is the Halo partner-credit workspace key. If it is not, provide the correct workspace API key through the secret injector, not in chat. Do not paste the value.
2. **Confirm partner compute credits** are applied to that workspace, that they cover **Training Jobs GPU minutes** (not only Model APIs / inference), and that the remaining balance is enough for the first approved cap (E1 cap $6.38, or whichever stage is approved).
3. **Enable Training Jobs** on the org if needed. A `403` / "You are not authorized for Baseten training" means support must turn it on: https://docs.baseten.co/training/overview (support@baseten.co).
4. **Enable H200** on the workspace if the instance-type list does not include it (same for Training Jobs `Accelerator.H200`).
5. **Payment method:** if a card is on file, usage beyond credits is billed at list price. If the intent is a hard stop when credits run out, confirm there is **no** payment method, or accept that a Baseten monthly budget **will not** cancel a running training job — our watchdog is the stop.
6. **Do not approve a launch yet.** Export of the Modal volume (possible egress) and any Baseten job each need their own go, with a hard cap. S2 (the pivot adapter) is still unapproved; E1/E2/E3 have nothing to score until that adapter exists.
7. Nebius is not needed unless Baseten is a dead end. That path would need an AI Cloud account (not Token Factory), a service account or CLI login, a project ID, and confirmation of AI Cloud (not Token Factory) credits. No sign-up has been started.

Install later, after (1–5): the Baseten CLI (`baseten`), never with `--launch` until the go is in hand.

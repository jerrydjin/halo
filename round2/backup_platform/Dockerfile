# Backup eval image, mirroring Modal's pivot eval image (modal_pivot_eval.py).
# Base pin is the public Halo hopper image used on Modal for Transformers+PEFT eval.
# Build context is an assembled pack (see run_backup.sh pack). Do not docker push
# and do not submit this image to any registry unless Jerry explicitly says so.
#
#   docker build -f round2/backup_platform/Dockerfile -t halo-backup-eval:local <pack-dir>
#
# This box has no Docker, so this file is the definition only. The preferred
# Baseten path does not build it: Training Jobs pull the public base image and
# upload the job pack (image pull is not billed; a Baseten image-build would be).
ARG BASE_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
FROM ${BASE_IMAGE}
LABEL halo.image="public.ecr.aws/whitecircle/halo:hopper-1.3.0"
LABEL halo.base_commit="12fac07e14228bdd873c2dd06283f4f0325bb36f"
LABEL inkling.model="thinkingmachines/Inkling-2-Mini"
LABEL inkling.revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

# Same env as modal_pivot_eval.ENV. Data lives under /mnt/halo (adapter, HF cache, outputs).
ENV HF_HOME=/mnt/halo/hf \
    HF_DATASETS_CACHE=/mnt/halo/hf/datasets \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TMPDIR=/tmp \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    WANDB_MODE=disabled \
    WANDB_DISABLED=true \
    HALO_BASE_COMMIT=12fac07e14228bdd873c2dd06283f4f0325bb36f \
    INKLING_REVISION=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9

WORKDIR /code
# Same trees Modal add_local_dir's into the eval image (ignores applied in the pack step).
COPY interp /code/interp
COPY hcr /code/hcr
COPY eval /code/eval
COPY ladder /code/ladder
COPY round2 /code/round2
COPY scripts/regress.py /code/scripts/regress.py
COPY pivot_stage_eval.py /code/pivot_stage_eval.py
COPY backup_eval.py /code/backup_eval.py
COPY pins.json /code/pins.json

# Empty entrypoint, same as modal.Image.from_registry(...).entrypoint([]).
ENTRYPOINT []
CMD ["python3", "/code/backup_eval.py"]

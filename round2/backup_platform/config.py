"""Baseten Training Job spec for the backup eval. Safe to import: the truss_train objects are built
only when this file is executed as `baseten train push --config` (or BACKUP_RESOLVE_TRUSS=1).
This file does not contact the Baseten API. GPU type, image pin, and start command are also in JOB_SPEC
so local preflight can check them without truss installed."""
from __future__ import annotations
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PROJECT = "halo-backup-eval"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
STAGES = {"e0": (640, 620), "e1": (3000, 2980), "e2": (3300, 3280), "e3": (300, 280)}

# Filled by run_backup.sh via env before a launch. Defaults are dry-safe placeholders.
STAGE = os.environ.get("PIVOT_STAGE", "e1")
ARM = os.environ.get("PIVOT_ARM", "base")
SEED = os.environ.get("PIVOT_SEED", "0")
DEADLINE = os.environ.get("PIVOT_DEADLINE_S", str(STAGES.get(STAGE, (0, 2980))[1]))
LAUNCH_TS = os.environ.get("PIVOT_LAUNCH_TS", "0")

JOB_SPEC = {
    "project": PROJECT,
    "image": IMAGE,
    "accelerator": "H200",
    "accelerator_count": 1,
    "node_count": 1,
    "checkpointing": True,
    "cache": True,
    "start_commands": ["chmod +x ./run_container.sh && ./run_container.sh"],
    "environment_variables": {
        "PIVOT_STAGE": STAGE,
        "PIVOT_ARM": ARM,
        "PIVOT_SEED": SEED,
        "PIVOT_DEADLINE_S": DEADLINE,
        "PIVOT_LAUNCH_TS": LAUNCH_TS,
        "BACKUP_DATA_ROOT": "/mnt/halo",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "WANDB_MODE": "disabled",
        "WANDB_DISABLED": "true",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "HALO_BASE_COMMIT": "12fac07e14228bdd873c2dd06283f4f0325bb36f",
        "INKLING_REVISION": MODEL_REV,
    },
}


def build_training_project():
    """Construct the objects Baseten requires. Importing truss_train talks to nobody by itself;
    calling this is still not a launch. The launcher is what would run `baseten train push`."""
    from truss.base.truss_config import Accelerator, AcceleratorSpec
    try:
        from truss_train import (  # type: ignore
            TrainingProject, TrainingJob, Image, Compute, Runtime, CacheConfig, CheckpointingConfig,
        )
    except ImportError:
        from truss_train.definitions import (  # type: ignore
            TrainingProject, TrainingJob, Image, Compute, Runtime, CacheConfig, CheckpointingConfig,
        )
    runtime = Runtime(
        start_commands=list(JOB_SPEC["start_commands"]),
        environment_variables=dict(JOB_SPEC["environment_variables"]),
        cache_config=CacheConfig(enabled=True),
        checkpointing_config=CheckpointingConfig(enabled=True),
    )
    compute = Compute(
        node_count=1,
        accelerator=AcceleratorSpec(accelerator=Accelerator.H200, count=1),
    )
    job = TrainingJob(image=Image(base_image=IMAGE), compute=compute, runtime=runtime)
    return TrainingProject(name=PROJECT, job=job)


# `baseten train push --config` execs this file and expects training_project in the module
# namespace. Building the object is not a launch. ImportError is normal on this box (no truss).
try:
    training_project = build_training_project()
except ImportError:
    training_project = None

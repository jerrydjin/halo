#!/usr/bin/env bash
# EXAMPLE ONLY. Not wired into run_backup.sh. Nebius was not chosen (see README).
# Halo partner credits for Nebius are Token Factory (synthetic data), not AI Cloud Jobs.
# This file is a dry template for `nebius ai job create` on one H200, same image pins.
# Do not run it. There is no Nebius CLI or credential on this box.
#
# Docs: https://docs.nebius.com/serverless/quickstart/jobs
#       https://docs.nebius.com/cli/reference/ai/job/create
# Pricing: H200 $5.40/GPU-h, billed per second: https://docs.nebius.com/compute/resources/pricing
#
#   nebius ai job create \
#     --name halo-backup-e1 \
#     --image public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
#     --gpu h200:1 \
#     --timeout 1h \
#     --command 'python3 /code/backup_eval.py' \
#     --env PIVOT_STAGE=e1 --env PIVOT_DEADLINE_S=2980
#
# Then: nebius ai job delete $JOB_ID   (stop)
echo "EXAMPLE ONLY — refusing to run" >&2
exit 64

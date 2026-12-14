#!/usr/bin/env python3
"""Arm C launch order for one curriculum stage s (prereg section 3; spec CLOUD_SPEC_ARM_C.md). Prints the commands; launches nothing.
  0 seeds      record the stage's train + level-dev seeds in the ledger and commit it (the rollout launcher reads only the ledger)
  1 rollout    trunk + branch on pi_s's merged weights (pi_1 = the ckpt-50 merge; s >= 2: merged_s<s-1> with its merge's release_sha256)
  2 groups     pull the records, build_groups -> rows + stats.json (exit 2 = mixed fraction < 30%: stop the stage); copy the rows under
               round2/fullswing/armc/ (train mounts only that tree) and commit them
  3 train      fs_offline_grpo from pi_s (init adapter + sha), verdict PASS = healthy + log-prob gate; adapter_dir / adapter_sha256 in result.json
  4 merge      convert + merge the new adapter -> merged_s<s>; release_sha256 in result.json is the next --expect-merge-sha
  5 strength   hfscore (HF) and vscore (vLLM on merged_s<s>), then strength: pass iff STRENGTH_MATCH (else sample the next stage on HF + PEFT)
  6 levdev     pi_s (cur) vs pi_{s+1} (new = merged_s<s>), trunk only, 30 recorded level-dev seeds
  7 step-up    step_up.py: exit 0 = go to stage s+1 with init = this stage's adapter; exit 3 = stop, the final candidate is the last adapter
               that passed a step-up (none after a stage-1 failure: no dev60)
  final        cdev60 on the final candidate's adapter root, then summarize_armc_dev60.py
Every modal step has a CPU preflight_main with the same arguments; run it first. Usage: python round2/fullswing/armc/run_stage.py --stage 1"""
from __future__ import annotations

import argparse
import sys

ARMC = "round2/fullswing/armc"
VOL = "halo-runs"
PI1_MERGED = "/mnt/halo/pivot/r2_merged/ckpt50"
PI1_MERGE_SHA = "493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a"
STAGES = (1, 2, 3)


def plan(stage):
    """-> [(step, command)] for stage `stage`; <ANGLE> fields come from the previous step's result.json."""
    assert stage in STAGES, f"stage must be one of {STAGES}"
    s = stage
    if s == 1:
        cur_dir, cur_sha, init = PI1_MERGED, PI1_MERGE_SHA, ""
    else:
        cur_dir, cur_sha = f"/mnt/halo/fullswing/armc/merged_s{s - 1}", f"<release_sha256 of fullswing/armc/s{s - 1}/merge/result.json>"
        init = (f" --init-dir <adapter_dir of fullswing/armc/s{s - 1}/train/result.json>"
                f" --init-sha <adapter_sha256 of fullswing/armc/s{s - 1}/train/result.json>")
    loc = f"{ARMC}/out/s{s}"
    rows = f"{ARMC}/data/s{s}/armc_groups.jsonl"
    new_sha = f"<release_sha256 of fullswing/armc/s{s}/merge/result.json>"
    adapter = (f"--adapter-dir <adapter_dir of fullswing/armc/s{s}/train/result.json> "
               f"--adapter-sha <adapter_sha256 of fullswing/armc/s{s}/train/result.json>")
    return [
        ("seeds", f"python {ARMC}/seeds.py --stage {s} --record && git add {ARMC}/out/seeds_used.json && git commit -m 'armc: stage {s} seeds'"),
        ("rollout", f"modal run {ARMC}/modal_armc_rollout.py::main --mode rollout --stage {s} --merged-dir {cur_dir} --expect-merge-sha {cur_sha}"
                    + (" [--easy  (stage 1 only, once, when stats.json trunk.c0_easy_switch)]" if s == 1 else "")),
        ("pull", f"for m in trunk branch; do modal volume get --force {VOL} fullswing/armc/s{s}/$m/records.json {loc}/$m/records.json; done"),
        ("groups", f"python {ARMC}/build_groups.py --stage {s} --root {ARMC}/out && mkdir -p {ARMC}/data/s{s} "
                   f"&& cp {loc}/groups/armc_groups.jsonl {rows} && git add {rows} {loc}/groups/stats.json && git commit -m 'armc: stage {s} rows'"),
        ("train", f"modal run {ARMC}/modal_armc_train.py::main --what train --stage {s} --rows {rows} "
                  f"--expect-sha $(sha256sum {rows} | cut -d' ' -f1) --expect-rows $(grep -c . {rows}){init}"),
        ("merge", f"modal run {ARMC}/modal_armc_train.py::main --what merge --stage {s} {adapter}"),
        ("hfscore", f"modal run {ARMC}/modal_armc_train.py::main --what hfscore --stage {s} {adapter}"),
        ("vscore", f"modal run {ARMC}/modal_armc_train.py::main --what vscore --stage {s} --merge-sha {new_sha}"),
        ("strength", f"modal run {ARMC}/modal_armc_train.py::main --what strength --stage {s}"),
        ("levdev", f"modal run {ARMC}/modal_armc_rollout.py::main --mode levdev --stage {s} --merged-dir {cur_dir} --expect-merge-sha {cur_sha} "
                   f"--new-merged-dir /mnt/halo/fullswing/armc/merged_s{s} --new-expect-merge-sha {new_sha}"),
        ("step_up", f"modal volume get --force {VOL} fullswing/armc/s{s}/levdev/records.json {loc}/levdev/records.json "
                    f"&& python {ARMC}/step_up.py --stage {s} --root {ARMC}/out"),
        ("final", f"modal run {ARMC}/modal_armc_eval.py::main --adapter-root /mnt/halo/checkpoints/interp-armc-s<last stepped-up stage>-lora "
                  f"--expect-sha <its adapter_sha256>  (only after the curriculum stops; then {ARMC}/summarize_armc_dev60.py)"),
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=STAGES)
    a = ap.parse_args(argv)
    for step, cmd in plan(a.stage):
        print(f"[{step}] {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

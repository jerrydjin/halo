# Clean-checkout GPU smoke of the exact manifest `eval_command` (2026-12-08, UK)

Harness: `round2/l3smoke/modal_l3_smoke.py` (app `l3-smoke`), checkout = `git archive` of `4dec8bf9` (competition/ unchanged since), shipped to `/checkout`; `/workspace/halo-staging` absent in the container (preflight `staging_absent: true`).
Only substitution: `--adapter TODO-HF-ORG/TODO-ADAPTER-NAME` -> `/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50` (sha256 11c18727...2598 verified). Command sha256 before 75383e4d..., after 487f0876..., substitution count 1. The command ends `--seeds 3`, so it asks for 3 passes.

CPU preflight `ap-2lZlCijAN1GLGf7hE3DbvV`: PASS (dry-run DRYRUN_OK, base snapshot fcd43a42 present, torch 2.11 / transformers 5.24.1 / peft 0.22.0).

GPU smoke `ap-6nxyKQ4cGEzL6HBaqZzlyD` (H200): **rc -15, guard tripped at 2,641.8 s** (guard 2,640 s, function timeout 2,680 s, worst case $3.93 < $4). The command asks for 3 passes; the $4 cap only covers about one pass (the screen's one pass took 2,800 s). So pass 0 was cut in its last chunk.

| pass 0 | records | finished | success | vs screen |
|---|---|---|---|---|
| adapter (ckpt-50) | 100/100 | 46 | 35 | **all 100 generations byte-identical to the screen's records** (screen 46/35) |
| base | 68/100 (chunk 2 base cut) | 20 | 17 | all 68 byte-identical to the screen (screen subset 20/17; full screen 29/24) |

Chunk plan max token lengths: 1,785 / 1,788 / 1,794 = the screen's. Seeds: pass 0 chunk seeds 100, 101, 102. Deterministic match: identical text for every completed generation, so sampling reproduced exactly on this stack.
Inference path: transformers + PEFT (`run_eval.load_generate`, base arm = `disable_adapter()`), no vLLM. Judge inference path: UNKNOWN (see `round2/COMPETITION_CONSTRAINTS.md`).

Spend: preflight $0.000899 + smoke $3.751644 = $3.752543 (daily bucket, provisional). Cumulative on this remote ledger $17.503472 (from $13.750929); the other worker's unpushed grpo_r2 rows add $0.372214.
Raw: `smoke_20261208T114104Z/`.

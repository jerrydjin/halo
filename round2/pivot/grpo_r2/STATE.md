# STATE (arm A, round 2) — updated Dec 8 ~14:50 UK
Done: gate #3 (merged ckpt-50 in vLLM, STRENGTH_MATCH) -> on-policy sampling (ap-OHQUlSwz5qzRl54dksQTwq, $2.077699) -> groups: mixed 47.1% (471 groups) -> train arm `grpo_r2` + eval kind `dev60r2` wired (tests pass).
Modal apps running: none (check `modal app list`; ii-playground is not ours).
Results live on the volume: samples `pivot/r2_sample/`; trained adapter will be `/mnt/halo/checkpoints/interp-pivot-fs-grpo_r2-lora`; dev60 results under `/mnt/halo/pivot/fs_eval/`. A resume should `modal volume ls` those and collect, not rerun. Launcher refuses a second launch while run/SPAWNED_<stage> exists.
Next: (1) `bash run_fs.sh grpo_r2 --preflight-only` then `--launch` (cap $1.53) with FS_CUM_SPENT_USD from remote ledger; (2) `dev60r2` (cap $3.24); (3) pick rule (PICK_RULE_GRPO_R2.md, dev_pick_r3.py); (4) screen only for a winner and only if budget allows (keep >= $12 of $50 unspent).
Spend arm A so far ~ $3.36; ledger cumulative $27.912667 (excl. other worker's pending rows).

## Update ~15:35 UK (superseded below)
Train preflight PASS (ap-3FJyLV7d9ruwwLbtNta06N, code_hash 141c5000...). TRAIN LAUNCHED: `run_fs.sh grpo_r2 --launch` (call fc-01M9B3NPSSGWY0ACXJFE2EMRPH, cap $1.53, deadline 968 s) -> adapter to /mnt/halo/checkpoints/interp-pivot-fs-grpo_r2-lora (volume). On resume: DO NOT relaunch (run/SPAWNED_grpo_r2 exists); `modal app list`, then `modal volume ls halo-runs checkpoints/interp-pivot-fs-grpo_r2-lora` and read the stage result/health-gate file. Next: dev60r2 (cap $3.24) -> pick rule.

## Update ~15:40 UK
TRAIN DONE (ap-bogEDRz8vQLVtFjblph8Xv, $0.862, TRAINED_HEALTHY); adapter at /mnt/halo/checkpoints/interp-pivot-fs-grpo_r2-lora/checkpoint-50. Ledger cumulative $28.783. Next: `run_fs.sh dev60r2` (preflight then launch, cap $3.24; results to volume pivot/fs_eval/), then pick rule. Running apps: none at time of writing.

## Update ~15:50 UK
dev60r2 LAUNCHED 15:45 UTC (app ap-768bpM1kTZYAWikLRBnbxZ, call fc-01M9B59QKN263QCDV545HGDPVK, cap $3.24, deadline 2178 s, ends ~16:22). DO NOT relaunch. Results are written to the volume under /mnt/halo/pivot/fs_eval/ (dev60r2); a resume should `modal volume ls halo-runs pivot/fs_eval` and fetch, then apply PICK_RULE_GRPO_R2.md (dev_pick_r3.py). Screen only for a winner, budget permitting (cum $28.783 + dev60 cap $3.24).

## FINAL ~16:35 UK
dev60r2 DONE (ap-768bpM1kTZYAWikLRBnbxZ, $2.422): ckpt50 23/60 vs grpo_r2 2/60 -> NOT a winner (STOP). No screen. Champion stays ckpt-50. No Modal apps running. Arm A round-2 spend ~ $6.7; ledger cumulative $31.207441 (excl. other worker's pending). Nothing left to run for arm A.

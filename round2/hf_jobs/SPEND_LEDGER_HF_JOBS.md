# Spend ledger: HF Jobs (TL-20, eval only)

Separate from the Modal rows in round2/pivot/SPEND_LEDGER.md. Recreated 2026-12-09 02:57 UK (the earlier copy was not in the pushed tree).

Authority: Jerry at 2026-12-08 23:50 UK, "Yes, auto-recharge is off, go (cap $25)" (parent-verified). Cap $25 total across all jobs; every job has --timeout.

Balance source: GET https://huggingface.co/api/settings/billing/credits (balanceUsd).

| item | job id | launched (UK) | flavor / timeout | cap | HF balance before | HF balance after | note |
|---|---|---|---|---|---|---|---|
| baseline | - | 2026-12-08 23:57:56 | - | - | $170.00 | - | prepaid credits |
| private bucket jerrydjin/halo-tl20-eval + 15.5 MB adapter upload | - | 2026-12-09 00:04 | - | $0 | $170.00 | $170.00 | storage only |
| tl20-preflight attempt 1 (failed: job_entry.sh brace bug, exit 2 after 8 s) | 6b18c017126924c4c852006f | 2026-12-09 02:42:31 | cpu-upgrade / 1800s | $0.0155 | $170.00 | $169.999 (after both preflights) | not retried as-is; fixed entry script |
| tl20-preflight attempt 2 (corrected code, COMPLETED, PREFLIGHT_JOB_OK) | 6b18c057126924c4c85200b9 | 2026-12-09 02:43:35 | cpu-upgrade / 1800s | $0.0155 | $170.00 | $169.999 | 48 s |
| tl20-l3-pass1 | 6b18c0a76c85904311530f5e | 2026-12-09 02:44:56 | h200 / 4680s | $6.5807 | $169.999 | running | |
| tl20-general | 6b18c0a86c85904311530f60 | 2026-12-09 02:44:56 | h200 / 6300s | $8.8298 | $169.999 | running | |
| tl20-l3-pass2 | 6b18c2f9126924c4c85203c0 | 2026-12-09 02:54:49 | h200 / 4680s | $6.5807 | $168.3323 | running | |
| total spend so far (balance 02:55 UK $168.0823) | | | | | | $1.9177 | caps of all jobs $22.01 |

| L3 pass 1 COMPLETED (running 2831 s) | 6b18c0a76c85904311530f5e | 02:44:56 | h200 / 4680s | $6.5807 | $169.999 | $158.6657 at 03:33 UK (2 other H200 jobs still running) | cumulative spend since baseline $11.3343 |
| L3 pass 2 COMPLETED (running 2817 s) | 6b18c2f9126924c4c85203c0 | 02:54:49 | h200 / 4680s | $6.5807 | $168.3323 | $157.0824 at 03:45 UK (general still running) | cumulative spend since baseline $12.9176 |
| general COMPLETED (running 3837 s) | 6b18c0a86c85904311530f60 | 02:44:56 | h200 / 6300s | $8.8298 | $169.999 | $156.6657 after all jobs | TOTAL HF spend $13.3343 of $25 |

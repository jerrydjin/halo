# ckpt-50 alternative candidate (draft)

> **Deadline update (2026-12-08 23:50 UK):** Official deadline: **Dec 13, 11:59 PM PT = Dec 14, 07:59 UK (07:59 UTC)** (Notion track page N-PT:148, the 3 Dec Discord move relayed by Jerry, upstream PR #444). The Dec 10, 11:59 PM CET dates below are pre-move text and are superseded. Finish Jerry's publish steps early anyway.

This package prepares offline-GRPO adapter `checkpoints/interp-pivot-grpo-lora/checkpoint-50` as an **alternative candidate** to the locked round-1 fallback.

The round-1 lock is intact: `competition/LOCK.md`, `competition/repro/r1_pins.json`, and the snapshots `competition/submission.r1.lock.yaml` / `competition/SUBMISSION.r1.lock.md` (byte-identical to commit `c064aa9ce5ccb911ace95c5b6c60ce6a0a4fb513`). This draft does not replace that lock as the fallback until Jerry chooses (the lock files' 10 Dec date is superseded; see competition/SUPERSEDED.md).

Pins, eval reproduction, and citeable numbers: `competition/ckpt50/`.

```bash
python3 competition/ckpt50/reproduce_screen.py
```

That command is CPU-only and does not launch Modal. It re-scores the committed `records.json` and must match `SCREEN100_SCORED.json` byte-for-byte. A live GPU re-run of the screen is not part of this prep and is not approved here.

Jerry-only fields in `competition/submission.yaml` stay explicit TODOs: HF adapter and dataset publish, public fork, writeup URL, X post, `agents[0].model`, `final_review`. `partner_tracks` / team-lead handle / acknowledgment date also remain Jerry-owned. `builds_on` is filled (tolani007/halo branch `work`).

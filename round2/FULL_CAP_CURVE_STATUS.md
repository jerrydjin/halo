# FULL eval_interp cap-curve status (2026-12-06, Europe/London)

The judged per-turn cap was fixed **ex ante** at **2,048** in `3cf090908d02ebd1e31c77b1c53108469bf70895` (author date 2026-12-06 16:33:56 +0000 / Europe/London), recorded in `round2/PREREG_FULL_CAP_CURVE_20261206T163317Z.md` and `round2/COMPETITION_CONSTRAINTS.md`. That commit precedes any curve work. 1,024 and 4,096 remain a secondary sensitivity curve only and are never used to move the cap.

**No curve result was produced.** No GPU curve run was launched. There was no already-running 2,048 FULL app.

## Cost sizing (R1 FULL, seeds 20000–20029, both arms, H200 $0.001414/s)

Historical R1 at cap 512: base ~470 s / $0.7461; trained hit the 700 s deadline / $0.9989 and was incomplete. If generation time scales with a binding per-turn cap:

- **4,096 (8× 512).** Base ~3,760 s; trained, if it would have needed more than 700 s at 512, more than 5,600 s. Both arms on one load ≈ 9,360 s plus load, ≈ **$13.4**, over the **$10 per Modal run** cap. Stopped; not launched. Separate per-arm jobs would still exceed this task's ~$12 envelope if both complete.
- **2,048 (4× 512).** Point estimate both arms ≈ $6.8–$8.0, with 15% margin still under $10 (~$9.2). Not launched: there is **no existing Modal entrypoint** that runs official `competition/interp_env/eval_interp.py` at a chosen `--cap`. `eval_interp.py` already accepts `--cap 2048` on the CLI. Staging `modal_r1.py` is a different harness with `CAP=512` and `T_EVAL=700` hardcoded (too short even for 512 trained). A new Modal wrapper would be required; that is more than a small config change, and was not built in this lean pass.
- **1,024.** Exact re-score from a longer record is allowed only when every turn in that record is ≤1,024 tokens. No such 2,048 or 4,096 FULL records exist, so 1,024 is unscorable until a longer run is recorded. Not launched.

Selected judged cap remains **2,048**.

Ansstop50 billing was written to `round2/pivot/SPEND_LEDGER.md` (provisional until the 17:00 UK hour close): preflight `ap-515zP9MyK9uvxtRdBFzO3b` $0.004475; train `ap-OwoYfFIVysWp5ejbEV676M` $0.857763; cumulative **$12.287818**. That is not a curve result.

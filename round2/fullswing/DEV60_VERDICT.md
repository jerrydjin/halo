# FULL swing arm (a), scripted-expert SFT: dev verdict = NOT A WINNER (2026-12-08, UK time)

Prereg: `PREREG_FULLSWING_SFT_20261208T1155Z.md` (+ amendments 1, 2). Judged condition: FULL multi-turn official `eval_interp`, `--cap 2048`,
4 rounds / 24 calls, HF transformers + PEFT (no vLLM). SFT adapter `interp-fullswing-sft-lora/checkpoint-23`, sha256 `7ea5633d...`.

## What ran
- Train launch 2 (ap-4go2HXkRXRPVocWGgtoTLx): Halo `sft.py` from ckpt-50, 23 steps on 1,031 expert rows (238 kept trajectories,
  train seeds 600000-600242, leak check passed). Loss 1.112 -> 0.559, peak 84.2 GiB, no gate trip. Adapter on/off log-prob gate (HF):
  mean log-prob new -0.425 vs off -0.984 vs ckpt-50 -0.986, so the adapter applies. Spend $1.6728 (est).
- sftdev60 eval (ap-JI6TkHLMMpc9ZowF9RpB9K): block 20000-20029 done in 1,931 s. I stopped block 20060-20089 by hand at about 14:02 UK:
  at the observed pace (~1,930 s/block) it could not finish before the guard trip at 3,147 s, so its records would have been lost anyway.
  The pace was slow because the SFT model writes turns that hit the 2,048-token cap (rounds 1-3 each took the full 2,048 decode steps). Spend about $3.218 (est, 2,276 s).

## Block 20000-20029 (re-scored with eval_metrics; `summarize_dev60_partial.py` -> `DEV60_PARTIAL.json`)
| arm | success | finish | malformed | comps_ok | fn_ok given comps_ok | probing: per-input read / any per-input | evidence-determined | buckets |
|---|---|---|---|---|---|---|---|---|
| base | 1/30 | 27 | 0 | 16 | 1/16 | 7 / 10 | 2 | wrong_circuit 25, truncated 3, distractor 1, success 1 |
| ckpt-50 | 1/30 | 27 | 0 | 16 | 1/16 | 7 / 9 | 3 | wrong_circuit 23, truncated 3, distractor 3, success 1 |
| **SFT** | **0/30** | 24 | 0 | **2** | 0/2 | **5 / 8** | 1 | wrong_circuit 18, distractor 6, truncated 6 |

## Rule check
dev60 baselines: base 1+3 = 4/60, ckpt-50 1+2 = 3/60, so a winner needs at least 8/60 (the preregistered minimum). After 0/30 on the first half, SFT
would need at least 8/30 on 20060-20089, a rate neither baseline has reached on any block (best is 3/30). The block it did run failed every diagnostic:
comps_ok fell from 16 to 2, probing did not rise (5 vs 7, even though 100% of training trajectories made per-input reads),
finish fell from 27 to 24, and 4 claims say "unknown / none". Verdict: **not a dev winner.** Per the prereg, no L3@2048 guard and no fresh-seed screen.
The manifest stays on L3@2048 (`competition/submission.yaml` is unchanged).

## Why it failed (diagnosis, not gating)
- The imitation did not transfer. The expert used 10-17 calls per episode (median 12-13). The SFT model uses a median of 4-5 calls
  (calls_used distribution {0:1, 1:1, 2:4, 3:3, 4:6, 5:4, 6:3, 7:2, 8:2, 9:1, 10:2, 14:1}), then claims early or runs into the token cap.
- Per-turn SFT on the expert's own histories is off-policy. At eval the model sees its own earlier turns, which are unlike the expert's.
  One short epoch (23 steps) moved the loss but not the behaviour, and it damaged the component skill that ckpt-50 had (16 -> 2).
- Possible next steps (not run): more epochs or rows plus on-policy correction (DAgger-style: expert relabels the model's own states), or
  shaped GRPO from **ckpt-50** rather than from this SFT checkpoint, which is now worse than its init on the FULL task. Each needs a new prereg.

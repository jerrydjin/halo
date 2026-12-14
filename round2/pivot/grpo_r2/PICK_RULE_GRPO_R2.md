# grpo_r2 pick rule (committed 2026-12-08, BEFORE any grpo_r2 sample, training or dev result)

Decision basis: Jerry 2026-12-08 11:24 UK (relayed, card verified by the parent): round 2 targets L3 single-turn at 2,048; arm A only (on-policy GRPO from ckpt-50); arm B (ansstop50) is report-only and is NOT evaluated or screened.
Judged condition: round2/COMPETITION_CONSTRAINTS.md, section "Our judged per-turn cap (ex ante)": the judged per-turn cap we put in eval_command is **2,048 new tokens** (our choice under eval_command; no official text sets a cap). Every gate below is measured at that condition: **L3 single-turn @ 2,048 new tokens, reasoning effort 0.1, T=1.0, top_p 1.0**, frozen scorer (pivot_filter / screen_gate).

## Dev60 gate (one model load: arms ckpt50 + grpo_r2, chunk-interleaved, same sampling seed)
Items: L3-full seeds 20000-20059 (HELDOUT, excluded from every training builder; grpo_r2 trains on fresh seeds 330000-331802).
grpo_r2 is a WINNER iff all hold:
1. success(grpo_r2) > success(ckpt50, same load) (strict; tie fails).
2. CWF(grpo_r2) >= CWF(ckpt50, same load) (CWF = success / finished; undefined fails).
3. Collapse guard: empty-or-no-answer outputs <= 10% (<= 6/60; definition = forced_stop_train/dev_pick_fix.no_answer), AND median finished length >= 300 tokens. Either failing = not a winner.
Scored by forced_stop_train/dev_pick_r3.py (arms from the dev result; ansstop50 not included).

## Screen (only for a winner)
Seeds never used by anything: the preregistered fresh 400120-400319 (forced_stop_train/out/fresh_screen_seeds_400120_n200.json, launch shas 07ba0fbe.../af5b4c74...; untouched as of this commit), 2 x 100 launches, each capped <= $10, analysed ONCE after both with screen_gate.py --new grpo_r2 --champion ckpt50 --m 1 (one-sided exact McNemar on success at alpha 0.05, plus CWF >= 0.76), per PREREG_FORCED_STOP_ROUND.md. m = 1 (grpo_r2 is the only adapter screened; grpo50 / combined50 / fix50 / ansstop50 were never screened). No winner -> no screen; stop and report.

## Sampling gate before training (preregistered)
Report the group mix (all-wrong / mixed / all-right) of the on-policy ckpt-50 samples before any training spend. If mixed < 30% of complete groups, resample with k = 8 (within caps) before training.

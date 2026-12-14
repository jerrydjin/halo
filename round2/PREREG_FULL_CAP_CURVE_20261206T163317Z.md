# Preregistration: FULL-eval per-turn cap curve (base vs ckpt-50)

**Written 2026-12-06 16:33:17 UK** (Europe/London = UTC+0). **Committed before any curve result is run or read.** This file's first-adding commit SHA is the ex-ante record (filled below immediately after that commit, before any Modal GPU work on the curve).

Commit SHA on `jerrydjin/halo-private` branch `submission-skeleton` (first addition of this prereg and of the cap rule in `round2/COMPETITION_CONSTRAINTS.md`): `3cf090908d02ebd1e31c77b1c53108469bf70895` (author date 2026-12-06 16:33:56 +0000 / Europe/London). That commit is a cherry-pick of local `a3b37198fca810f966a389048b202dfa1fbbc59a`; the private-remote SHA is the record.

## Judged cap (ex ante; not to be moved)

The judged per-turn cap is **2,048** new tokens, chosen ex ante for continuity with the preregistered screen evidence (n=100 L3-full screen and GRPO E0 were at 2,048). Caps **1,024** and **4,096** are a secondary sensitivity curve. We report whatever they show in the writeup. **They are never used to move the judged cap.**

Rationale (Andrej, 2026-12-06): a plateau rule (pick the smallest cap at which the base model's finish rate, or correct-when-finished, is within 5 pp of its 4,096 value) would pick the cap where the budget stops binding, which defeats an efficiency framing by construction. That rule is not used.

Official sources do not fix the eval task, turn count, or per-turn cap; each entrant defines them through `eval_command`. Quotes: `round2/COMPETITION_CONSTRAINTS.md` (key question; fetched 2026-12-06 16:25 UTC).

## Planned measurement (not yet run)

- Harness: `competition/interp_env/eval_interp.py` (R1 official FULL multi-turn: 4 tool rounds + claim, 24 tool calls, T=1.0, top_p 1.0, effort 0.1). Eval set: R1 held-out targets, seeds **20000–20029** (the FULL task, not L3 ladder items).
- Arms: base Mini vs GRPO checkpoint-50, paired, one model load if the existing harness allows it; one pass per cap (not 3 repeats), unless cost forces a stop.
- Caps to measure: 4,096 and 2,048 on GPU; 1,024 by exact re-score from a longer record only when every turn of that episode was ≤1,024 tokens; otherwise run 1,024 for real if cheap, or report how many episodes cannot be re-scored.
- Spend: each Modal run hard cap ≤ $10; this task about $12; stay under the $50 cumulative. CPU preflight of every new entrypoint. If a single run would need more than $10 for full passes, stop and report; do not launch it.
- Stop: one infra retry only before any sampling.

No numbers from the curve are in this file.

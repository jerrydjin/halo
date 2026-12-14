"""Pivot offline-GRPO reward (frozen BEFORE launch; see PIVOT_PREREG_AMENDMENT_GRPO). Pure python, no model.

A sample is ACCEPTED iff it is finished-correct, i.e. the same predicate the E0 GO gate measures (pivot_stage_eval.score_pass 'ok'):
    finish_reason == 'stop' (EOS reached) within the 2,048-token cap  AND  non-empty answer channel  AND  frozen ladder scorer ok
    (pivot_filter.classify: c["finished"] and c["ok"]). The second-pass flag is NOT part of acceptance (see below).
reward(sample) = 0.0                                   if not accepted (wrong, unfinished/truncated, empty answer, error, second pass)
               = 1.0 + LEN_BONUS_WEIGHT * b(sample)    if accepted
b = group-relative length bonus in [0, 1] over the ACCEPTED samples of the SAME group (same item, k=4):
    b_i = (Lmax - L_i) / (Lmax - Lmin)  where L = completion tokens, Lmax/Lmin over the group's accepted samples
    (shortest accepted -> 1, longest accepted -> 0). If the group has a single accepted sample, or all accepted lengths tie,
    b_i = 0.5 (neutral). So accepted rewards lie in [1.00, 1.10]; the bonus is at most ~10% of the reward and can never lift a
    rejected sample above an accepted one. Halo's advantage_method=quantile_norm is rank based, so the reward scale only matters
    through ORDER: accepted-by-length ordering, then all zero-reward samples tied at the bottom.
Truncated samples (hit the cap) score 0.
SECOND-PASS-CORRECT samples (ladder/second_pass.py: whole evidence table walked, then >=4 rows re-walked) that finished and are scorer-correct
ARE accepted (reward 1 + bonus). Why: (i) the E0 GO gate counts exactly finished-and-scorer-ok, so the reward should equal the thing we are judged on,
(ii) the in-group length bonus already prefers the shorter, non-re-walked sibling whenever one exists, so redundancy is still penalised relatively
without throwing away verified successes (255/720 = 35% of L1 samples and 97/992 of L3-full are second-pass-correct), (iii) zeroing them would
push down correct finished traces and shrink the usable groups (235 -> 311 non-degenerate groups here). The S1 SFT filter excluded them because an SFT target must be
the single best trace; GRPO compares siblings, so it does not need to. The strict-S1 group counts (L3 175, L1 60) are kept in GRPO_DATASET_REPORT.json for comparison."""
from __future__ import annotations

LEN_BONUS_WEIGHT = 0.10
CAP = 2048


def group_rewards(accepted, n_tokens, weight=LEN_BONUS_WEIGHT):
    """accepted: list[bool]; n_tokens: list[int] (completion tokens). Returns list[float] of rewards."""
    assert len(accepted) == len(n_tokens)
    acc_lens = [n for a, n in zip(accepted, n_tokens) if a]
    lo, hi = (min(acc_lens), max(acc_lens)) if acc_lens else (0, 0)
    out = []
    for a, n in zip(accepted, n_tokens):
        if not a:
            out.append(0.0)
        else:
            b = 0.5 if (len(acc_lens) < 2 or hi == lo) else (hi - n) / (hi - lo)
            out.append(round(1.0 + weight * b, 6))
    return out


EXAMPLE = {
    "accepted": [True, True, False, False], "n_tokens": [900, 1500, 2048, 1200],
    "note": "sample 0: accepted, shortest accepted -> b=1 -> 1.10; sample 1: accepted, longest accepted -> b=0 -> 1.00; sample 2: truncated at the 2,048 cap -> 0; sample 3: finished but wrong (or second pass) -> 0",
}

if __name__ == "__main__":
    print(EXAMPLE["note"]); print(group_rewards(EXAMPLE["accepted"], EXAMPLE["n_tokens"]))

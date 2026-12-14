"""Per-difficulty breakdown shared by run_eval.py, compare.py and scripts/oracle_router.py."""
from __future__ import annotations

import statistics
from typing import Any


def _pct(flags: list[bool]) -> float | None:
    return 100.0 * sum(flags) / len(flags) if flags else None


def stats(per_seed_rows: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """per_seed_rows: one list of per-item rows per seed (already filtered to one bucket)."""
    per_seed_rows = [rows for rows in per_seed_rows if rows]
    flat = [r for rows in per_seed_rows for r in rows]
    accs = [100.0 * sum(r["correct"] for r in rows) / len(rows) for rows in per_seed_rows]
    ans = [r for r in flat if r.get("answerable") is True]
    una = [r for r in flat if r.get("answerable") is False]
    think = [r["thinking_tokens"] for r in flat]
    total = [r["total_tokens"] for r in flat]
    return {
        "n_items": len(per_seed_rows[0]),
        "n_answerable": len(ans) // len(per_seed_rows),
        "n_unanswerable": len(una) // len(per_seed_rows),
        "accuracy": statistics.fmean(accs),
        "accuracy_sd": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        "accuracy_answerable": _pct([r["correct"] for r in ans]),
        "accuracy_unanswerable": _pct([r["correct"] for r in una]),
        # abstain on an answerable item = false abstain; clean abstain on an unanswerable one = correct abstain
        "false_abstain_rate": _pct([r["abstained"] for r in ans]),
        "correct_abstain_rate": _pct([r["abstained"] and not r["committed"] for r in una]),
        "mean_thinking_tokens": statistics.fmean(think),
        "median_thinking_tokens": statistics.median(think),
        "mean_total_tokens": statistics.fmean(total),
        "median_total_tokens": statistics.median(total),
        "truncation_rate": _pct([r["truncated"] for r in flat]),
    }


def breakdown(per_seed_items: list[list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": stats(per_seed_items), "by_difficulty": {}}
    levels = sorted({r["difficulty"] for rows in per_seed_items for r in rows if r.get("difficulty") is not None})
    for d in levels:
        out["by_difficulty"][str(d)] = stats([[r for r in rows if r.get("difficulty") == d] for rows in per_seed_items])
    return out


def _f(v: float | None, spec: str = ".1f") -> str:
    return "-" if v is None else format(v, spec)


HEADER = (f"{'d':>4} {'run':<8} {'n':>4} {'acc%':>11} {'acc_ans':>7} {'acc_unans':>9} "
          f"{'think mean/med':>15} {'total mean':>10} {'false_abst%':>11} {'corr_abst%':>10} {'trunc%':>6}")


def _row(d: str, name: str, s: dict[str, Any]) -> str:
    return (f"{d:>4} {name:<8} {s['n_items']:>4} {_f(s['accuracy']):>6}±{_f(s['accuracy_sd']):<4} "
            f"{_f(s['accuracy_answerable']):>7} {_f(s['accuracy_unanswerable']):>9} "
            f"{s['mean_thinking_tokens']:>8.1f}/{s['median_thinking_tokens']:<6.1f} {s['mean_total_tokens']:>10.1f} "
            f"{_f(s['false_abstain_rate']):>11} {_f(s['correct_abstain_rate']):>10} {_f(s['truncation_rate']):>6}")


def format_table(named: list[tuple[str, dict[str, Any]]]) -> str:
    """named: [(run name, breakdown dict)]; one block per difficulty, one row per run, then 'all'."""
    levels = sorted({d for _, b in named for d in b.get("by_difficulty", {})}, key=int)
    lines = [HEADER]
    for d in levels + ["all"]:
        for name, b in named:
            s = b.get("overall") if d == "all" else b.get("by_difficulty", {}).get(d)
            if s is not None:
                lines.append(_row(d, name, s))
    return "\n".join(lines)

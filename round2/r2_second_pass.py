#!/usr/bin/env python3
"""Second-pass detector for teacher multi-turn traces.

Adaptation of ladder/second_pass.py (sha256 3a550ab7ee89e16a41b4dce3585a3f294909108c9f28eaf22e13be9b4f01c89b,
frozen in LADDER2048_PREREG_20261205T020800Z.md). The walk rule is unchanged: a full walk is complete at the
first reference after which every row has been referenced at least once; second_pass is a full walk AND at
least 4 DISTINCT rows referenced again strictly after that point. rows_covered and rerefs_after_walk are
reported the same way.

What changes is WHERE the rows come from, and WHICH text is scanned, because a teacher trace is multi-turn
and the first prompt has no evidence table (only the format example 10010011).

  Rows (the walk's inventory)
    Original: distinct 8-bit strings that start a line in the ITEM PROMPT (L1/L3 evidence tables; L4 solver
    transcript). The format example 10010011 is excluded unless it is itself a table row. L2 has no input
    rows -> N/A.
    Teacher: the first prompt has no table. The tables the model walks are the tool-result messages
    (user messages starting with 'Results ('): a line starting with an 8-bit string followed by ':' or
    whitespace, as emitted by read_activations / run / ablate / steer / patch on a per-input list). The
    format example in the prompt is therefore excluded automatically, unless the teacher actually queried
    it and it appeared as a result row. Applies is False when no such row exists (e.g. only 'inputs: all'
    mean summaries) — the analogue of L2-N/A.

  Scan text
    Original: the single-turn THINKING channel (text before <|content_text|>).
    Teacher: the concatenation, in turn order, of every turn's THINKING (split_resp's thinking; not the
    answer/content channel, and not the tool-result text, which the model did not generate). A walk may
    begin on the turn after the first per-input table arrives; a second pass may continue on later turns.

tokens_to_answer (logged alongside, not part of the original detector): cumulative completion tokens
through the first turn that emits a parseable CLAIM, or None if none was emitted.
"""
from __future__ import annotations
import re, sys, os
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interp")]
from iprotocol import split_resp, parse_claim

BIT = re.compile(r"(?<![01])[01]{8}(?![01])")
ROW = re.compile(r"(?m)^\s*([01]{8})(?:\s*:|\s)")  # same as ladder/second_pass.py


def table_rows_from_results(rec):
    """8-bit rows that start a line in tool-result (user) messages."""
    rows = []
    for m in rec.get("msgs") or []:
        if m.get("role") == "user" and (m.get("content") or "").startswith("Results ("):
            rows.extend(ROW.findall(m["content"]))
    return sorted(set(rows))


def thinking_concat(rec):
    return "\n".join(split_resp(t.get("text") or "")[0] for t in rec.get("turns") or [])


def second_pass(rec):
    rows = table_rows_from_results(rec)
    if not rows:
        return {"applies": False, "n_rows": 0, "rows_covered": None, "full_walk": False, "rerefs_after_walk": 0, "second_pass": False}
    th = thinking_concat(rec)
    seen, walk_at, after = set(), None, set()
    rs = set(rows)
    for m in BIT.finditer(th):
        b = m.group(0)
        if b not in rs:
            continue
        if walk_at is None:
            seen.add(b)
            if seen == rs:
                walk_at = m.end()
        else:
            after.add(b)
    return {"applies": True, "n_rows": len(rows), "rows_covered": round(len(seen) / len(rows), 3),
            "full_walk": walk_at is not None, "rerefs_after_walk": len(after),
            "second_pass": walk_at is not None and len(after) >= 4}


def tokens_to_answer(rec):
    total = 0
    for t in rec.get("turns") or []:
        total += int(t.get("n_tokens") or 0)
        if parse_claim(split_resp(t.get("text") or "")[1]) is not None:
            return total
    return None

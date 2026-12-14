"""'Second pass' detector, frozen BEFORE the 2048 run's data exists (see LADDER2048_PREREG). Pure text, no model.
Table rows = the distinct 8-bit input strings that appear in the item prompt as table rows (a line starting with the bitstring followed
by ':' or whitespace), excluding the format example '10010011' unless it is itself a row. Applies to L1, L3 (Evidence-1 table) and
L4 (bitstrings in the solver transcript). L2 has no input rows -> N/A.
Scan the THINKING text (before the answer channel) for references to those row strings, in order.
 full_walk_at = position of the first reference after which every row has been referenced at least once (None if never).
 second_pass = full_walk_at is not None AND at least 4 DISTINCT rows are referenced again strictly after full_walk_at.
Also reported: rows_covered (fraction of rows referenced at least once), rerefs_after_walk (distinct rows re-referenced after the walk)."""
import re
BIT = re.compile(r"(?<![01])[01]{8}(?![01])")
ROW = re.compile(r"(?m)^\s*([01]{8})(?:\s*:|\s)")


def table_rows(prompt):
    return sorted(set(ROW.findall(prompt)))


def second_pass(item, raw):
    rows = table_rows(item["prompt"])
    if item["rung"] == "L2" or not rows:
        return {"applies": False}
    th = raw.split("<|content_text|>")[0]
    seen, walk_at, after = set(), None, set()
    rs = set(rows)
    for m in BIT.finditer(th):
        b = m.group(0)
        if b not in rs: continue
        if walk_at is None:
            seen.add(b)
            if seen == rs: walk_at = m.end()
        else:
            after.add(b)
    return {"applies": True, "n_rows": len(rows), "rows_covered": round(len(seen) / len(rows), 3), "full_walk": walk_at is not None,
            "rerefs_after_walk": len(after), "second_pass": walk_at is not None and len(after) >= 4}

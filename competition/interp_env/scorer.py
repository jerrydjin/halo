"""Scorer (pure Python/numpy). Success iff (1) claimed components == planted circuit, (2) claimed function is truth-table equivalent
to the planted gate, and (3) the claimed ablation_effect reproduces when the scorer re-runs the ablation of the CLAIMED components:
|claimed - actual| <= max(0.25*|actual|, 0.3) and actual >= 0.5 (a real causal drop).
Buckets (first that applies): truncated (no parseable CLAIM / never left thinking), distractor (any distractor component claimed),
wrong_circuit (components or function wrong), not_reproduced (circuit right, effect number off), success."""
from __future__ import annotations
import itertools, re
from toy import Model, ALL_X

TOK = re.compile(r"\s*(\(|\)|f[0-7]|AND|OR|NOT|&&?|\|\|?|!|~|¬|∧|∨)\s*", re.I)


def compile_fn(s):
    """Boolean expression over f0..f7 -> python-evaluable string; None if unparseable."""
    s = (s or "").strip().rstrip(".")
    out, pos = [], 0
    while pos < len(s):
        m = TOK.match(s, pos)
        if not m or m.end() == pos:
            return None
        t = m.group(1).upper(); pos = m.end()
        out.append({"AND": "and", "&": "and", "&&": "and", "∧": "and", "OR": "or", "|": "or", "||": "or", "∨": "or",
                    "NOT": "not", "!": "not", "~": "not", "¬": "not"}.get(t, t.lower()))
    expr = " ".join(out)
    try:
        eval(expr, {"__builtins__": {}}, {f"f{i}": False for i in range(8)})
    except Exception:
        return None
    return expr


def truth_table(expr):
    return tuple(bool(eval(expr, {"__builtins__": {}}, {f"f{i}": bool(x[i]) for i in range(8)})) for x in ALL_X)


def actual_effect(target, comps, k):
    M = Model(target["params"])
    return float(M.forward(ALL_X)["y"][:, k].mean() - M.forward(ALL_X, ablate=comps)["y"][:, k].mean())


def score(target, gt, rec):
    fin = rec.get("final") or {}
    c = fin.get("claim")
    row = {"seed": target["seed"], "gt": gt}
    if c is None:
        row["bucket"] = "truncated"; row["trunc_kind"] = "never_left_thinking" if not fin.get("left_thinking", False) else "no_claim"
        return row
    k = int(gt["output"][1])
    comps = c["components_list"]
    fexpr = compile_fn(c.get("function"))
    gexpr = compile_fn(gt["function"])
    fn_ok = fexpr is not None and truth_table(fexpr) == truth_table(gexpr)
    comps_ok = comps == gt["components"]
    distr = bool(set(comps) & set(gt["distractor"]))
    act = actual_effect(target, comps, k) if comps else 0.0
    eff = c.get("effect")
    repro = eff is not None and act >= 0.5 and abs(eff - act) <= max(0.25 * abs(act), 0.3)
    row.update(claim={x: c.get(x) for x in ("output", "components", "function", "ablation_effect")}, comps_ok=comps_ok, fn_ok=fn_ok,
               distractor=distr, actual_effect=round(act, 3), claimed_effect=eff, reproduced=repro,
               partial_L1=any(x == y for x in comps for y in gt["components"]))
    if distr:
        row["bucket"] = "distractor"
    elif not (comps_ok and fn_ok):
        row["bucket"] = "wrong_circuit"
    elif not repro:
        row["bucket"] = "not_reproduced"
    else:
        row["bucket"] = "success"
    return row


def aggregate(rows):
    from math import sqrt
    n = len(rows); b = {}
    for r in rows:
        b[r["bucket"]] = b.get(r["bucket"], 0) + 1
    k = b.get("success", 0); p = k / n if n else float("nan"); z = 1.96
    d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    ci = [round((c - h) / d, 3), round((c + h) / d, 3)]
    nt = n - b.get("truncated", 0)
    if p <= 0.60:
        v = "GO (headroom for training)"
    elif p >= 0.90:
        v = "NO HEADROOM"
    else:
        v = "AMBIGUOUS"
    return {"n": n, "success": k, "rate": round(p, 3), "ci95": ci, "buckets": b,
            "rate_among_non_truncated": round(k / nt, 3) if nt else None, "verdict": v,
            "trunc_kinds": {x: sum(1 for r in rows if r.get("trunc_kind") == x) for x in ("never_left_thinking", "no_claim")}}

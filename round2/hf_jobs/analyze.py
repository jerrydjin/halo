#!/usr/bin/env python3
"""TL-20 report: L3@2048 passes 0-2 per arm and the general-check table, with the prereg's claim-wording rule.

    python3 round2/hf_jobs/analyze.py --l3-pass0 round2/pivot/screen100/out/SCREEN100_SCORED.json \
        --l3-pass1 DIR1 --l3-pass2 DIR2 [--general DIR/summary.json] --out report.md

Each pass argument is a scored file (analyze_screen output: 'arms', 'paired_success'), an l3_eval summary.json ('per_pass' with one
pass), or a job output dir (pass0/scored.json, else summary.json). A dir or file with a WRAPPER_META.json beside it is checked against
the pass it is given as. A missing pass is listed as missing, never scored as zero.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("adapter", "base")
PASSES = (0, 1, 2)
CLAIM_HOLDS = "the gain holds across seeds"
CLAIM_NOT = "the gain does not hold across seeds"


def _meta_near(path):
    for d in (path, path.parent, path.parent.parent):
        m = d / "WRAPPER_META.json"
        if d.is_dir() and m.is_file():
            return json.loads(m.read_text())
    return None


def load_pass(path, pass_idx):
    """The analyser dict ('arms', 'paired_success', ...) of one pass; raises ValueError on an unreadable or mismatched input."""
    p = Path(path)
    meta = _meta_near(p)
    if meta is not None and (meta.get("passes") != 1 or meta.get("first_pass") != pass_idx):
        raise ValueError(f"{p}: WRAPPER_META says first_pass {meta.get('first_pass')} passes {meta.get('passes')}, given as pass {pass_idx}")
    if p.is_dir():
        cand = [p / "pass0" / "scored.json", p / "summary.json"]
        p = next((c for c in cand if c.is_file()), None)
        if p is None:
            raise ValueError(f"{path}: no pass0/scored.json or summary.json")
    d = json.loads(p.read_text())
    if "per_pass" in d:
        if len(d["per_pass"]) != 1:
            raise ValueError(f"{p}: summary holds {len(d['per_pass'])} passes; give the passK/scored.json of the pass wanted")
        d = d["per_pass"][0]
    if "arms" not in d or not all(a in d["arms"] for a in ARMS):
        raise ValueError(f"{p}: not an L3 scored file (no arms adapter/base)")
    return d


def pass_row(d):
    row = {arm: {k: d["arms"][arm][k] for k in ("n", "finished", "success")} for arm in ARMS}
    ps = d.get("paired_success", {})
    row["diff_success"] = row["adapter"]["success"] - row["base"]["success"]
    row["diff_pp"] = ps.get("diff_adapter_minus_base_pp", round(100 * row["diff_success"] / row["adapter"]["n"], 2))
    row["mcnemar_p"] = ps.get("mcnemar_exact_p_two_sided")
    row["cells"] = {k: ps.get(k) for k in ("both", "adapter_only_c", "base_only_b", "neither")}
    return row


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def spread(xs):
    return {"mean": round(statistics.fmean(xs), 3), "min": min(xs), "max": max(xs),
            "sd": round(statistics.stdev(xs), 3) if len(xs) >= 2 else None, "values": xs}


def l3_analysis(rows):
    """rows: {pass_idx: pass_row or None}. Per-arm spread, paired differences and the claim-wording verdict."""
    have = [k for k in PASSES if rows.get(k) is not None]
    missing = [k for k in PASSES if rows.get(k) is None]
    out = {"passes_present": have, "passes_missing": missing}
    if not have:
        return out
    for arm in ARMS:
        out[arm] = {"success": spread([rows[k][arm]["success"] for k in have]), "finished": spread([rows[k][arm]["finished"] for k in have])}
    out["diff_success_per_pass"] = {k: rows[k]["diff_success"] for k in have}
    out["diff_of_means"] = round(out["adapter"]["success"]["mean"] - out["base"]["success"]["mean"], 3)
    wins = sum(1 for k in have if rows[k]["diff_success"] > 0)
    out["adapter_wins"] = wins
    cells = [rows[k]["cells"] for k in have]
    if all(all(v is not None for v in c.values()) for c in cells):
        b = sum(c["base_only_b"] for c in cells)
        c_ = sum(c["adapter_only_c"] for c in cells)
        out["pooled_discordant"] = {"adapter_only_c": c_, "base_only_b": b, "mcnemar_exact_p": round(mcnemar_exact(b, c_), 6),
                                    "note": "passes share items, so the pooled p is not from independent pairs"}
    if missing:
        out["claim"] = f"NOT EVALUABLE: pass(es) {missing} missing"
    else:
        holds = out["diff_of_means"] > 0 and wins >= 2
        out["claim"] = CLAIM_HOLDS if holds else CLAIM_NOT
    out["claim_rule"] = "holds only if ckpt-50 mean minus base mean > 0 and ckpt-50 beats base in at least 2 of the 3 passes"
    return out


def render_report(rows, l3, general):
    L = ["# TL-20 results", "", "## L3@2048, passes 0-2", "",
         "| pass | adapter success | adapter finished | base success | base finished | diff (succ) | diff pp | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for k in PASSES:
        r = rows.get(k)
        if r is None:
            L.append(f"| {k} | missing | | | | | | |")
            continue
        L.append(f"| {k} | {r['adapter']['success']}/{r['adapter']['n']} | {r['adapter']['finished']}/{r['adapter']['n']} | {r['base']['success']}/{r['base']['n']} "
                 f"| {r['base']['finished']}/{r['base']['n']} | {r['diff_success']:+d} | {r['diff_pp']} | {r['mcnemar_p']} |")
    if l3.get("passes_present"):
        L += ["", "| arm | success mean | range | SD | finished mean | range | SD |", "|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            s, f = l3[arm]["success"], l3[arm]["finished"]
            L.append(f"| {arm} | {s['mean']} | {s['min']}-{s['max']} | {s['sd']} | {f['mean']} | {f['min']}-{f['max']} | {f['sd']} |")
        L += ["", f"Difference of means (adapter - base, successes): {l3['diff_of_means']}. Adapter ahead in {l3['adapter_wins']} of {len(l3['passes_present'])} passes."]
        if "pooled_discordant" in l3:
            pdc = l3["pooled_discordant"]
            L.append(f"Pooled discordant pairs: adapter only {pdc['adapter_only_c']}, base only {pdc['base_only_b']}, exact McNemar p {pdc['mcnemar_exact_p']} ({pdc['note']}).")
        L += ["", f"Claim wording: **{l3['claim']}** (rule: {l3['claim_rule']})."]
    else:
        L += ["", "No L3 pass available."]
    if general is not None:
        L += ["", "## General check (ckpt-50 vs base)", "",
              "| task | n | adapter | base | diff pp | 95% CI pp | McNemar p | finish a | finish b | flag |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t, s in general.get("tasks", {}).items():
            if not s.get("n"):
                L.append(f"| {t} | 0 | no paired records (missing {s.get('n_missing')}) | | | | | | | |")
                continue
            flag = "CLEAR DROP" if s.get("clear_drop") else ("FLAGGED" if s.get("flagged") else "")
            miss = f" ({s['n_missing']} missing)" if s.get("n_missing") else ""
            L.append(f"| {t} | {s['n']}{miss} | {s['adapter']['accuracy']:.3f} | {s['base']['accuracy']:.3f} | {s['diff_pp']} | {s['ci95_pp']} | {s['mcnemar_p']} "
                     f"| {s['adapter']['finish_rate']:.2f} | {s['base']['finish_rate']:.2f} | {flag} |")
        m = general.get("macro") or {}
        if m:
            L.append(f"| macro | | {m['adapter_accuracy']:.3f} | {m['base_accuracy']:.3f} | {m['diff_pp']} | {m['ci95_pp']} | | | | {'FLAGGED' if m['flagged'] else ''} |")
        lv = general.get("tasks", {}).get("ifeval", {}).get("ifeval_levels")
        if lv:
            L += ["", "IFEval levels (adapter / base): " + ", ".join(f"{k} {lv['adapter'][k]} / {lv['base'][k]}" for k in ("prompt_strict", "prompt_loose", "inst_strict", "inst_loose"))]
        fl = general.get("flags", {})
        none = not fl.get("flagged_tasks") and not fl.get("macro_flagged")
        L += ["", f"Flags: tasks flagged {fl.get('flagged_tasks')}, clear drops {fl.get('clear_drop_tasks')}, macro flagged {fl.get('macro_flagged')}."
              + (" No regression detected at this n; this is not evidence of no regression." if none else ""),
              f"Rule: {general.get('rule')}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l3-pass0", required=True)
    ap.add_argument("--l3-pass1")
    ap.add_argument("--l3-pass2")
    ap.add_argument("--general")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = {}
    for k, p in ((0, args.l3_pass0), (1, args.l3_pass1), (2, args.l3_pass2)):
        rows[k] = pass_row(load_pass(p, k)) if p else None
    l3 = l3_analysis(rows)
    general = None
    if args.general:
        g = Path(args.general)
        general = json.loads((g / "summary.json" if g.is_dir() else g).read_text())
    report = render_report(rows, l3, general)
    Path(args.out).write_text(report)
    print(report)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

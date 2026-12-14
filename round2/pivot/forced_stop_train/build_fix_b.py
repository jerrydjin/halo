#!/usr/bin/env python3
"""Arm B (answer-conditioned stop, "ansstop50") dataset ($0, CPU). Same as build_fix.py (fix50) except the long-cut forced-stop groups are
FILTERED (Andrej): keep a 1600/1800-cut group only if BOTH gold components are named in its thinking prefix (P1, same regex as
forced_stop/answer_gap.py); inside a kept group the forced rows keep their frozen rewards, so the only rows with a positive stop advantage are
"P1 prefix AND forced answer correct". P2 (P1 + the planted gate written, truth-table equal) is computed too and only logged.
Anchors (k = 0/200/400/600) and the 311 GRPO rows are unchanged and drawn exactly as in build_fix.py. Mix by row count: grpo 311,
forced_stop min(272, #P1 groups), anchor 194.  Usage: python build_fix_b.py [--out data/fix_b.jsonl]"""
from __future__ import annotations
import argparse, collections, json, os, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as F, build_fix as BF  # noqa: E402
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"
FN = re.compile(r"\bf[0-7]\s+(?:AND NOT|AND|OR)\s+f[0-7]\b")


def flags_fn():
    sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2")]
    import pivot_items as PI
    from scorer import compile_fn, truth_table
    cache = {}

    def flags(meta, prefix_text):
        key = (meta["seed"], meta["stratum"])
        if key not in cache: cache[key] = PI.build_item(meta["seed"], meta["stratum"])
        gt = cache[key]["gt"]
        p1 = all(re.search(re.escape(c) + r"(?!\d)", prefix_text) for c in gt["components"])
        if not p1: return False, False
        g = truth_table(compile_fn(gt["function"]))
        return True, any(truth_table(compile_fn(m.group(0))) == g for m in FN.finditer(prefix_text))
    return flags


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "data" / "fix_b.jsonl")); a = ap.parse_args(argv)
    tok = F.load_tokenizer("/workspace/halo-staging/round2/pivot/tok"); F.assert_special_ids(tok)
    groups = F.read_jsonl(HERE / "data" / "groups.jsonl"); combined = F.read_jsonl(HERE / "data" / "combined.jsonl")
    flags = flags_fn(); kept, cnt = [], collections.Counter()
    for r in groups:
        p = r["prompt"]; prefix = p[p.index(F.HEADER) + len(F.HEADER):]
        p1, p2 = flags(r["meta"], prefix); cnt["groups"] += 1; cnt["P1"] += p1; cnt["P2"] += p2
        nf = sum(1 for c in r["completions"] if c.startswith(F.END_TRIPLE_TEXT)); ncor = r["meta"]["n_correct"]
        cnt["forced_rows"] += nf; cnt["forced_correct_rows"] += ncor
        if p1: cnt["P1_forced_correct_rows"] += ncor; cnt["P1_forced_rows"] += nf
        if p2: cnt["P2_forced_correct_rows"] += ncor
        if p1:
            r = json.loads(json.dumps(r)); r["meta"]["P1"] = True; r["meta"]["P2"] = p2; kept.append(r)
    n_fs = min(BF.MIX["forced_stop"], len(kept))
    rng = random.Random(0)
    fs = [kept[i] for i in sorted(rng.sample(range(len(kept)), n_fs))]
    # anchors + grpo exactly as fix50: reuse build_fix.build on the FULL groups, then swap its forced_stop rows for the filtered ones
    rows50, why = BF.build(tok, groups, combined)
    rows = [r for r in rows50 if r["meta"]["source"] != "forced_stop"] + [dict(r, meta=dict(r["meta"], source="forced_stop")) for r in fs]
    rng.shuffle(rows)
    for i, r in enumerate(rows): r["meta"]["group"] = i
    assert not [r for r in rows if not BF.leak_ok(r["meta"].get("seed"))]
    F.write_jsonl(a.out, rows)
    rep = BF.report(rows, tok); rep["filter_counts"] = dict(cnt); rep["n_forced_stop_kept_groups_P1"] = len(kept); rep["n_forced_stop_used"] = n_fs
    rep["filter_note"] = "keep a long-cut group iff P1 (both gold components named in the prefix); positive stop rows = P1 AND forced correct; P2 logged only"
    rep["sha256"] = F.sha256_file(a.out)
    Path(a.out).with_name("fix_b_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_rows", "by_source", "anchor_k", "filter_counts", "n_forced_stop_kept_groups_P1", "n_forced_stop_used", "sha256")}, indent=1))


if __name__ == "__main__":
    main()

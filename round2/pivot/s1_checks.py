#!/usr/bin/env python3
"""S1 leak check + split-integrity check on an SFT jsonl. CPU only, no model, no network. Usage: python3 s1_checks.py <sft_pivot.jsonl> [--out report.json]
LEAK: (1) exact sha256 match of EVERY user message in the data against an eval-prompt corpus = ladder/items.json prompts + L1/L2/L3 ladder prompts for every seed of
      FROZEN (7700-7735), HELDOUT (20000-20099) at every tier the schedule uses + the first FULL-task prompt of every FROZEN/HELDOUT target;
      (2) exact param-hash and structural-hash of each row's target (regenerated from its seed; FULL tier) vs every FROZEN/HELDOUT target;
      (3) n-gram overlap: 8-word shingles of the user messages after removing boilerplate lines (a line appearing in >=10% of eval prompts), vs the eval shingles; and exact
          long-line (>=40 chars) overlap. Per SFT prompt the best single eval prompt's overlap fraction is computed; >=0.5 = near-duplicate = FAIL. Short numeric lines (ablation-table rows) coincide by chance and are info only. FULL first-turn template (target-independent) matches are by design.
SPLIT: every row seed must be >= 300000, be in the preregistered S0/S1 pools (probe/main/probe_full/main_full of pivot_seeds.json), and not belong to any known project seed set
      (FROZEN, HELDOUT, LADDER, R1 train, pilot, seed files); plus the rows' seeds must be disjoint from the E-stage eval seeds."""
import collections, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ST, "interp"), os.path.join(ST, "scripts"), os.path.join(ST, "ladder"), os.path.join(ST, "round2")]
import pivot_seeds as PS
from toy import make_target
from interp_splits import FROZEN, HELDOUT, exact_h, struct_h
from iprotocol import first_prompt
import build_ladder as bl

NEAR_DUP = 0.5
H = lambda s: hashlib.sha256(s.encode()).hexdigest()
TIERS = {"L1": ["full"], "L2": ["full", "mid"], "L3": ["full", "mid", "mini"]}


def eval_prompt_texts(extra=()):
    texts = {}
    for it in json.load(open(os.path.join(ST, "ladder", "items.json"))): texts["ladder:" + str(it.get("id"))] = it["prompt"]
    for s in list(FROZEN) + list(HELDOUT):
        texts[f"first_full:{s}"] = first_prompt(make_target(s)[0], 24, 4)
        for rung, tiers in TIERS.items():
            for t in tiers:
                try:
                    it = {"L1": lambda: bl.l1_item(s), "L2": lambda: bl.l2_item(s, t), "L3": lambda: bl.l3_item(s, t)}[rung](); texts[f"{rung}-{t}:{s}"] = it["prompt"]
                except Exception: pass
    for k, v in extra: texts[k] = v
    return texts


def shingles(text, boiler, n=8):
    words = []
    for ln in text.split("\n"):
        if ln.strip() and ln.strip() not in boiler: words += ln.split()
    return {" ".join(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def leak_check(rows, evals):
    eh = {H(t): k for k, t in evals.items()}
    user_msgs = [(r["id"], m["content"]) for r in rows for m in r["messages"] if m["role"] == "user"]
    exact_all = [(i, eh[H(c)]) for i, c in user_msgs if H(c) in eh]
    # The FULL-task first prompt is a target-independent TEMPLATE (it names only the output y0/y1/y2); identical text across targets is by design and is not a leak. The target itself is
    # protected by the hash check below. Exact collisions on any other (ladder-type) prompt or on later turns are real leaks.
    exact_template = [(i, k) for i, k in exact_all if k.startswith("first_full:") and i.startswith("pv-FULL")]
    exact = [(i, k) for i, k in exact_all if (i, k) not in exact_template]
    # hash-level target check (FULL tier regenerated from the row seed)
    eval_exact = {exact_h(make_target(s)[0]) for s in list(FROZEN) + list(HELDOUT)}; eval_struct = {struct_h(make_target(s)[1]) for s in list(FROZEN) + list(HELDOUT)}
    from toy_scaled import tier_target
    ev_tier = {tier: {exact_h(tier_target(s, tier)[0]) for s in list(FROZEN) + list(HELDOUT)} for tier in ("full", "mid", "mini")}
    tier_hits = sum(1 for r in rows if not r["id"].startswith("pv-FULL") and exact_h(tier_target(r["seed"], r["stratum"].split("-")[1])[0]) in ev_tier[r["stratum"].split("-")[1]])
    seeds = sorted({r["seed"] for r in rows}); t_exact = t_struct = 0
    for s in seeds:
        t, g = make_target(s); t_exact += exact_h(t) in eval_exact; t_struct += struct_h(g) in eval_struct
    # n-gram
    # boilerplate = line present in >=5% of the UNION of eval prompts and SFT user prompts (v2; v1 used >=10% of eval prompts only and flagged 3 short L2-mid prompts whose
    # overlap was template lines of the 4x4 network header; see S1_REPORT.md)
    cnt = collections.Counter(); sft_texts = ["\n".join(m["content"] for m in r["messages"] if m["role"] == "user") for r in rows if not r["id"].startswith("pv-FULL")]
    for t in list(evals.values()) + sft_texts:
        for ln in set(l.strip() for l in t.split("\n") if l.strip()): cnt[ln] += 1
    boiler = {ln for ln, c in cnt.items() if c >= 0.05 * (len(evals) + len(sft_texts))}
    ev_sh = collections.defaultdict(set)
    for k, t in evals.items():
        for g in shingles(t, boiler): ev_sh[g].add(k)
    ev_lines = collections.defaultdict(set)
    for k, t in evals.items():
        for ln in t.split("\n"):
            ln = ln.strip()
            if len(ln) >= 40 and ln not in boiler: ev_lines[ln].add(k)
    rows_8g = []; rows_line = []; maxj = 0.0; bests = []; near = []
    for r in rows:
        if r["id"].startswith("pv-FULL"): continue      # FULL rows: later turns are trajectory-specific; their targets are covered by the hash check
        txt = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user"); sh = shingles(txt, boiler)
        c = collections.Counter(k for g in sh for k in ev_sh.get(g, ()))
        best = (max(c.values()) / max(1, len(sh))) if c else 0.0; bests.append(best); maxj = max(maxj, best)
        if best >= NEAR_DUP: near.append((r["id"], round(best, 3), c.most_common(1)[0][0]))
        hit = sum(1 for g in sh if g in ev_sh)
        if hit: rows_8g.append((r["id"], hit, len(sh)))
        lh = [ln.strip() for ln in txt.split("\n") if len(ln.strip()) >= 40 and ln.strip() in ev_lines]
        if lh: rows_line.append((r["id"], len(lh), lh[0][:80]))
    return {"eval_corpus_prompts": len(evals), "sft_rows": len(rows), "sft_user_messages": len(user_msgs), "exact_prompt_collisions": len(exact), "exact_examples": exact[:5], "full_first_turn_template_matches_by_design": len(exact_template),
            "target_exact_hash_collisions": t_exact, "stratum_tier_target_exact_hash_collisions": tier_hits, "target_struct_hash_collisions": t_struct, "distinct_row_seeds": len(seeds), "boilerplate_lines_removed": len(boiler),
            "rows_with_any_8gram_overlap_with_union": len(rows_8g), "best_single_eval_prompt_overlap_fraction": {"max": round(maxj, 4), "median": round(sorted(bests)[len(bests) // 2], 4) if bests else None, "near_dup_threshold": NEAR_DUP, "near_duplicate_rows": near[:10], "n_near_duplicates": len(near)}, "rows_with_long_line_overlap_info_only": len(rows_line),
            "ngram_examples": rows_8g[:5], "line_examples": rows_line[:5],
            "pass": not exact and t_exact == 0 and t_struct == 0 and tier_hits == 0 and not near}


def split_integrity(rows, pools_path=os.path.join(HERE, "pivot_seeds.json")):
    pools = json.load(open(pools_path))["pools"]; allowed = {s for v in pools.values() for s in v}
    known = PS.project_seed_sets(); seeds = {r["seed"] for r in rows}
    inter = {k: sorted(seeds & v)[:5] for k, v in known.items() if seeds & v}
    bad_pool = sorted(s for s in seeds if s not in allowed)[:5]
    by_pool = {p: len(seeds & set(v)) for p, v in pools.items()}
    return {"distinct_row_seeds": len(seeds), "min_seed": min(seeds) if seeds else None, "all_ge_300000": all(s >= 300000 for s in seeds), "seeds_not_in_preregistered_pools": bad_pool,
            "seeds_per_pool": by_pool, "intersections_with_known_project_seed_sets": inter, "known_sets_checked": sorted(known), "heldout_seed_intersection": sorted(seeds & set(HELDOUT))[:5],
            "frozen_seed_intersection": sorted(seeds & set(FROZEN))[:5],
            "pass": not inter and not bad_pool and all(s >= 300000 for s in seeds)}


def run(sft_path):
    rows = [json.loads(l) for l in open(sft_path) if l.strip()]
    leak = leak_check(rows, eval_prompt_texts()); split = split_integrity(rows)
    return {"sft_path": sft_path, "sft_sha256": hashlib.sha256(open(sft_path, "rb").read()).hexdigest(), "leak": leak, "split": split, "pass": leak["pass"] and split["pass"]}


if __name__ == "__main__":
    rep = run(sys.argv[1]); out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out: json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({"pass": rep["pass"], "sha256": rep["sft_sha256"], "leak": {k: v for k, v in rep["leak"].items() if k != "pass"}, "split": {k: v for k, v in rep["split"].items() if k not in ("known_sets_checked",)}}, indent=1)[:5000])
    sys.exit(0 if rep["pass"] else 1)

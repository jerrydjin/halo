#!/usr/bin/env python3
"""Efficiency-shot GRPO groups from on-policy ckpt-50 samples at max_tokens 4,096 ($0, CPU; prereg section 3).
As grpo_a2/build_a2_groups.py (strata L3-full/mid/mini + L1-full, frozen scorer pivot_filter.classify, stock pre-rendering + equivalence check,
truncated rollouts MASKED) except the reward and the keep rule:
  r = c * (1 - 0.5 * L / 4096)  (c = classify finished & ok; L = completion tokens);  keep iff >= 2 non-masked members and max(r) - min(r) > 1e-9;
  every mixed group + all_correct groups (ascending seed) up to 2 x n_mixed; rows by seed; the first 32 x steps rows (eff_common.select).
Writes (--out): eff_groups_raw.jsonl + eff_groups_meta.jsonl + eff_groups_raw_expect.json (the train job renders these in the Halo image),
eff_groups.jsonl (pre-rendered, only where Halo imports), eff_groups_expect.json {sha256, rows, steps}, EFF_GROUPS_REPORT.json.
Usage: build_eff_groups.py SAMPLES.jsonl [SAMPLES2.jsonl ...] [--out DIR] [--steps 280] [--rows-per-step 32] [--no-render] [--pool POOL.json]"""
from __future__ import annotations
import argparse, collections, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent.parent / "pivot"
sys.path[:0] = [str(HERE), str(PIVOT / "grpo_a2")]
import eff_common as E  # noqa: E402
import build_a2_groups as BA  # noqa: E402   (its import puts the staging / pivot paths on sys.path)

MIN_SEED, MAX_SEED = 342000, 360000
KEEP = BA.KEEP
CATS = ("skipped_lt2", "all_wrong", "tied", "mixed", "all_correct")


def candidates(recs, classify, build_item, completion_message, pool_seeds=None, bad_prompt_hashes=frozenset(), check_range=True):
    """-> (candidate groups [{seed, category, row, meta}], stats). Pure given the callables."""
    items, by = {}, collections.defaultdict(list)
    for r in recs:
        if r["id"] not in items: items[r["id"]] = build_item(r["seed"], r["stratum"])
        by[r["id"]].append(r)
    out, st, toks = [], collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for iid, rs in sorted(by.items(), key=lambda kv: items[kv[0]]["seed"]):
        it = items[iid]; s = it["stratum"]
        if s not in KEEP: st[s]["dropped_stratum"] += 1; continue
        rs = sorted(rs, key=lambda r: r["j"]); assert len({r["j"] for r in rs}) == len(rs), ("duplicate j", iid)
        live = [r for r in rs if r.get("finished")]
        st[s]["groups"] += 1; st[s]["rollouts"] += len(rs); st[s]["masked_truncated"] += len(rs) - len(live)
        toks["all"] += [int(r["n_tokens"]) for r in rs]
        cls = [classify(it, r) for r in live]
        oks = [bool(c["ok"] and c["finished"]) for c in cls]
        rw = [E.reward(ok, True, r["n_tokens"]) for ok, r in zip(oks, live)]
        cat = E.categorize(rw, oks); st[s][cat] += 1; st[s]["correct"] += sum(oks)
        if cat not in ("mixed", "all_correct"): continue
        seed = int(it["seed"])
        assert not check_range or MIN_SEED <= seed < MAX_SEED, ("seed outside the efficiency pool range", iid)
        assert pool_seeds is None or seed in pool_seeds, ("seed not in the efficiency pool", iid)
        assert hashlib.sha256(it["prompt"].encode()).hexdigest() not in bad_prompt_hashes, ("prompt leak", iid)
        row = {"prompt": [{"role": "user", "content": it["prompt"]}], "completions": [[completion_message(r["text"])] for r in live],
               "rewards": rw, "reasoning_effort": "minimal"}
        meta = {"id": iid, "seed": seed, "stratum": s, "category": cat, "rewards": rw, "ok": oks, "j": [r["j"] for r in live],
                "n_tokens": [int(r["n_tokens"]) for r in live], "masked_j": [r["j"] for r in rs if not r.get("finished")]}
        out.append({"seed": seed, "category": cat, "row": row, "meta": meta})
    return out, st, toks


def summarize(st, toks):
    tot = collections.Counter()
    for s, c in st.items():
        if s in KEEP: tot.update(c)
    g = tot.get("groups", 0); n = tot.get("rollouts", 0)
    return {"rollouts": n, "masked_truncated": tot.get("masked_truncated", 0), "masked_fraction": round(tot.get("masked_truncated", 0) / n, 4) if n else None,
            "groups": g, "categories": {k: tot.get(k, 0) for k in CATS}, "correct_non_masked": tot.get("correct", 0),
            "per_stratum": {s: {k: c.get(k, 0) for k in ("groups", "masked_truncated") + CATS} for s, c in sorted(st.items()) if s in KEEP},
            "completion_tokens_all": BA.tok_stats(toks["all"])}


def main(argv=None, callables=None, render=None):
    ap = argparse.ArgumentParser(); ap.add_argument("samples", nargs="+"); ap.add_argument("--out", default=str(HERE / "out" / "groups"))
    ap.add_argument("--steps", type=int, default=E.STEPS); ap.add_argument("--rows-per-step", type=int, default=E.ROWS_PER_STEP)
    ap.add_argument("--min-steps", type=int, default=E.MIN_STEPS)
    ap.add_argument("--pool", default=str(HERE / "out" / "eff_seed_pool.json")); ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--fixture-any-seed", action="store_true", help="dry run on old (A2) samples only: no pool / range check")
    a = ap.parse_args(argv)
    recs = []
    for p in a.samples: recs += [json.loads(l) for l in open(p) if l.strip()]
    n_err = sum(r.get("finish_reason") == "error" for r in recs); recs = [r for r in recs if r.get("finish_reason") != "error"]
    pool = {int(i["seed"]) for i in json.loads(Path(a.pool).read_text())["items"]} if a.pool and Path(a.pool).is_file() and not a.fixture_any_seed else None
    classify, build_item, completion_message, bad = callables or BA._real_callables()
    cands, st, toks = candidates(recs, classify, build_item, completion_message, pool, bad, check_range=not a.fixture_any_seed)
    rows, plan = E.select(cands, a.rows_per_step, a.steps, min_steps=a.min_steps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    BA.write_jsonl(out / "eff_groups_meta.jsonl", [g["meta"] for g in rows])
    BA.write_jsonl(out / "eff_groups_raw.jsonl", [g["row"] for g in rows])
    raw_exp = {"raw_sha256": BA.sha256_file(out / "eff_groups_raw.jsonl"), "meta_sha256": BA.sha256_file(out / "eff_groups_meta.jsonl"),
               "rows": len(rows), "steps": plan["steps"], "rows_per_step": a.rows_per_step, "stop": plan["stop"]}
    (out / "eff_groups_raw_expect.json").write_text(json.dumps(raw_exp, indent=1) + "\n")
    rep = {"prereg": E.PREREG, "samples": a.samples, "samples_sha256": [BA.sha256_file(p) for p in a.samples], "n_records": len(recs),
           "n_error_records_dropped": n_err, "reward": "r = c * (1 - 0.5 * L / 4096); truncated @4096 masked", "summary": summarize(st, toks), "plan": plan,
           "group_sizes": dict(sorted(collections.Counter(len(g["row"]["completions"]) for g in rows).items())),
           "kept_by_stratum": dict(collections.Counter(g["meta"]["stratum"] for g in rows)), "raw": raw_exp}
    if rows:
        rep["seeds"] = {"min": min(g["seed"] for g in rows), "max": max(g["seed"] for g in rows), "n": len(rows)}
        allr = [x for g in rows for x, ok in zip(g["meta"]["rewards"], g["meta"]["ok"]) if ok]
        rep["reward_correct"] = {"min": round(min(allr), 4), "max": round(max(allr), 4), "mean": round(sum(allr) / len(allr), 4)} if allr else None
    if rows and not a.no_render:
        pre, eq = (render or BA.stock_render)([g["row"] for g in rows], [g["meta"] for g in rows])
        assert eq["ok"], eq
        BA.write_jsonl(out / "eff_groups.jsonl", pre)
        exp = {"sha256": BA.sha256_file(out / "eff_groups.jsonl"), "rows": len(pre), "steps": plan["steps"]}
        (out / "eff_groups_expect.json").write_text(json.dumps(exp, indent=1) + "\n")
        rep["prerendered"] = exp | {"equivalence_check_ok": eq["ok"]}
    (out / "EFF_GROUPS_REPORT.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"summary": {k: rep["summary"][k] for k in ("rollouts", "masked_fraction", "groups", "categories")}, "plan": plan,
                      "raw": raw_exp, "prerendered": rep.get("prerendered")}, indent=1))
    return rep


if __name__ == "__main__":
    main()

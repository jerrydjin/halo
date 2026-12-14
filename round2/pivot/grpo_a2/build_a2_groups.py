#!/usr/bin/env python3
"""Arm A2 GRPO groups from on-policy ckpt-50 samples at max_tokens 4,096 ($0, CPU; PREREG_GRPO_A2.md section 2). As grpo_r2/build_r2_groups.py (strata
L3-full/mid/mini + L1-full, frozen scorer pivot_filter.classify, stock pre-rendering + equivalence check) except:
  MASK: a rollout not finished by EOS within 4,096 tokens is dropped from its group before reward and advantage and appears in no output row;
  reward = 1.0 iff classify marks the finished answer finished & ok, else 0.0 (correctness only: no brevity, no finish term);
  keep a group iff it has >= 2 non-truncated members, >= 1 correct and >= 1 wrong among them (rows hold 2..k completions).
Seeds asserted in 340000-399999, outside arm A's sampled seeds and outside HELDOUT/DEV/FROZEN.
Writes (--out): a2_groups_raw.jsonl, a2_groups_meta.jsonl, a2_groups.jsonl (pre-rendered), A2_GROUPS_REPORT.json; and copies a2_groups.jsonl to
--data-dir (forced_stop_train/data) with a2_groups_expect.json = {"sha256", "rows"}, which the train arm grpo_a2 freezes.
Usage: build_a2_groups.py SAMPLES.jsonl [--out DIR] [--data-dir DIR] [--no-render]"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, shutil, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
STG = Path(os.environ.get("PIVOT_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [str(PIVOT / "grpo"), str(PIVOT / "forced_stop_train"), str(PIVOT), str(PIVOT / "modal"), str(STG / "interp"), str(STG / "ladder"),
                str(STG / "round2"), str(STG / "eval")]
KEEP = ("L3-full", "L3-mid", "L3-mini", "L1-full")
CATEGORIES = ("skipped_lt2_nontrunc", "all_wrong", "all_right", "usable")
DEV = set(range(20000, 20060)); HELDOUT = set(range(20000, 20100)); FROZEN = set(range(7700, 7736))
MIN_SEED, MAX_SEED = 340000, 399999
MAX_PROMPT_LEN, MAX_COMPLETION_LEN = 2048, 4096
ARM_A_SEEDS = PIVOT / "grpo_r2" / "out" / "r2_seeds.json"
DATA_DIR = PIVOT / "forced_stop_train" / "data"


def is_truncated(r):
    """Not finished by EOS within the cap: the sampler's `finished` is finish_reason == 'stop'."""
    return not r.get("finished")


def reward(c):
    return 1.0 if (c["ok"] and c["finished"]) else 0.0


def categorize(rewards):
    """rewards of the non-truncated members -> one of CATEGORIES."""
    if len(rewards) < 2: return "skipped_lt2_nontrunc"
    if sum(rewards) == 0: return "all_wrong"
    if sum(rewards) == len(rewards): return "all_right"
    return "usable"


def tok_stats(xs):
    xs = sorted(xs)
    if not xs: return {"n": 0}
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "mean": round(statistics.mean(xs), 1),
            "p90": xs[min(len(xs) - 1, math.ceil(0.9 * len(xs)) - 1)], "max": xs[-1]}


def build(recs, classify, build_item, completion_message, arm_a_seeds=frozenset(), bad_prompt_hashes=frozenset(), min_seed=MIN_SEED, max_seed=MAX_SEED):
    """Pure given its callables (the real ones: pivot_filter.classify, pivot_items.build_item, build_grpo_dataset.completion_message).
    -> (raw rows, meta rows, stats)."""
    items, by = {}, collections.defaultdict(list)
    for r in recs:
        if r["id"] not in items: items[r["id"]] = build_item(r["seed"], r["stratum"])
        by[r["id"]].append(r)
    rows, meta = [], []
    st = collections.defaultdict(collections.Counter); toks = collections.defaultdict(list)
    for iid, rs in sorted(by.items(), key=lambda kv: items[kv[0]]["seed"]):
        it = items[iid]; s = it["stratum"]
        if s not in KEEP: st[s]["dropped_stratum"] += 1; continue
        rs = sorted(rs, key=lambda r: r["j"]); assert len({r["j"] for r in rs}) == len(rs), ("duplicate j", iid)
        live = [r for r in rs if not is_truncated(r)]
        st[s]["groups"] += 1; st[s]["rollouts"] += len(rs); st[s]["masked_truncated"] += len(rs) - len(live)
        toks["all"] += [int(r["n_tokens"]) for r in rs]; toks["non_truncated"] += [int(r["n_tokens"]) for r in live]
        cls = [classify(it, r) for r in live]; rw = [reward(c) for c in cls]
        st[s]["eos_but_scorer_unfinished"] += sum(not c["finished"] for c in cls); st[s]["correct"] += int(sum(rw))
        cat = categorize(rw); st[s][cat] += 1
        if cat != "usable": continue
        assert min_seed <= it["seed"] <= max_seed and it["seed"] not in HELDOUT | DEV | FROZEN | set(arm_a_seeds), ("seed leak", iid)
        assert hashlib.sha256(it["prompt"].encode()).hexdigest() not in bad_prompt_hashes, ("prompt leak", iid)
        toks["kept"] += [int(r["n_tokens"]) for r in live]
        rows.append({"prompt": [{"role": "user", "content": it["prompt"]}], "completions": [[completion_message(r["text"])] for r in live], "rewards": rw,
                     "reasoning_effort": "minimal"})
        meta.append({"id": iid, "seed": it["seed"], "stratum": s, "rewards": rw, "j": [r["j"] for r in live], "n_tokens": [int(r["n_tokens"]) for r in live],
                     "masked_j": [r["j"] for r in rs if is_truncated(r)], "reasons": [c["reason"] for c in cls]})
    return rows, meta, summarize(st, toks)


def summarize(st, toks):
    tot = collections.Counter()
    for s, c in st.items():
        if s in KEEP: tot.update(c)
    def block(c):
        g, n = c.get("groups", 0), c.get("rollouts", 0)
        return {"rollouts": n, "masked_truncated": c.get("masked_truncated", 0),
                "masked_fraction": round(c.get("masked_truncated", 0) / n, 4) if n else None, "groups": g,
                "categories": {k: {"n": c.get(k, 0), "pct_of_groups": round(100 * c.get(k, 0) / g, 1) if g else None} for k in CATEGORIES},
                "correct_non_truncated": c.get("correct", 0), "eos_but_scorer_unfinished": c.get("eos_but_scorer_unfinished", 0)}
    return {"total": block(tot), "per_stratum": {s: block(c) for s, c in sorted(st.items()) if s in KEEP},
            "dropped_stratum": {s: c["dropped_stratum"] for s, c in sorted(st.items()) if s not in KEEP},
            "usable": tot.get("usable", 0), "completion_tokens": {k: tok_stats(v) for k, v in (("all", toks["all"]), ("non_truncated", toks["non_truncated"]),
                                                                                               ("kept", toks["kept"]))}}


def _real_callables():
    import pivot_filter as pf, pivot_items as pi
    import build_grpo_dataset as BG
    return pf.classify, pi.build_item, BG.completion_message, BG.eval_prompt_hashes()


def arm_a_seeds(path=ARM_A_SEEDS):
    return {int(it["seed"]) for it in json.loads(Path(path).read_text())["items"]}


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(pre_path, data_dir):
    """Copy the pre-rendered rows to data_dir/a2_groups.jsonl and freeze them in a2_groups_expect.json. -> the expect dict."""
    data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / "a2_groups.jsonl"; shutil.copyfile(pre_path, dst)
    exp = {"sha256": sha256_file(dst), "rows": sum(1 for _ in open(dst))}
    (data_dir / "a2_groups_expect.json").write_text(json.dumps(exp, indent=1) + "\n")
    return exp


def main(argv=None, callables=None, render=None):
    """`callables` = (classify, build_item, completion_message, bad_prompt_hashes) and `render(rows, meta) -> (pre_rows, equivalence_report)` are
    injected by the tests; by default the frozen scorer, the staging item builder and the stock renderer + tokenizer."""
    ap = argparse.ArgumentParser(); ap.add_argument("samples"); ap.add_argument("--out", default=str(HERE / "out" / "groups"))
    ap.add_argument("--data-dir", default=str(DATA_DIR)); ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.samples) if l.strip()]
    n_err = sum(r.get("finish_reason") == "error" for r in recs); recs = [r for r in recs if r.get("finish_reason") != "error"]
    classify, build_item, completion_message, bad = callables or _real_callables()
    rows, meta, stats = build(recs, classify, build_item, completion_message, arm_a_seeds(), bad)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "a2_groups_raw.jsonl", rows); write_jsonl(out / "a2_groups_meta.jsonl", meta)
    rep = {"samples": a.samples, "samples_sha256": sha256_file(a.samples), "n_records": len(recs), "n_error_records_dropped": n_err,
           "total_rollouts": stats["total"]["rollouts"], "masked_truncated": stats["total"]["masked_truncated"], "masked_fraction": stats["total"]["masked_fraction"],
           "groups": stats["total"]["groups"], "group_categories": stats["total"]["categories"], "usable": stats["usable"],
           "per_stratum": stats["per_stratum"], "dropped_stratum": stats["dropped_stratum"], "completion_tokens": stats["completion_tokens"],
           "group_sizes": dict(sorted(collections.Counter(len(r["completions"]) for r in rows).items())),
           "reward": "1.0 iff finished by EOS within 4096 and frozen scorer finished & ok, else 0.0; truncated rollouts masked (dropped before reward/advantage)",
           "keep_rule": ">= 2 non-truncated members, >= 1 correct and >= 1 wrong among them", "kept_by_stratum": dict(collections.Counter(m["stratum"] for m in meta))}
    if meta: rep["seeds"] = {"min": min(m["seed"] for m in meta), "max": max(m["seed"] for m in meta), "n": len(meta)}
    if rows and not a.no_render:
        pre, eq = (render or stock_render)(rows, meta)
        assert eq["ok"], eq
        write_jsonl(out / "a2_groups.jsonl", pre)
        exp = publish(out / "a2_groups.jsonl", a.data_dir)
        rep["prerendered"] = {"path": str(out / "a2_groups.jsonl"), "sha256": exp["sha256"], "rows": exp["rows"], "equivalence_check_ok": eq["ok"],
                              "copied_to": str(Path(a.data_dir) / "a2_groups.jsonl")}
        rep["row_sha256"], rep["rows"] = exp["sha256"], exp["rows"]
    (out / "A2_GROUPS_REPORT.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("total_rollouts", "masked_truncated", "masked_fraction", "groups", "group_categories", "usable", "group_sizes")}
                     | {k: rep[k] for k in ("row_sha256", "rows") if k in rep}, indent=1))
    return rep


def stock_render(rows, meta):
    """Stock render_offline_grpo_row via build_combined (Halo + the staging tokenizer), checked against the stock tokenisation at 2048/4096."""
    import fs_common as F, build_combined as BC
    tok = F.load_tokenizer(str(STG / "round2/pivot/tok")); F.assert_special_ids(tok)
    pre = BC.prerender_grpo(rows, meta, BC.stock_renderer(tok))
    eq = BC.equivalence_check(rows, pre, tok, n=min(24, len(rows)), max_prompt_length=MAX_PROMPT_LEN, max_completion_length=MAX_COMPLETION_LEN)
    return pre, eq


if __name__ == "__main__":
    main()

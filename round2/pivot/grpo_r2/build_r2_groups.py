#!/usr/bin/env python3
"""GRPO round-2 groups from on-policy ckpt-50 samples ($0, CPU). Same reward and filter as round 1 (grpo/build_grpo_dataset.py + grpo/grpo_reward.py):
accepted = finished by EOS within 2,048 AND frozen scorer ok (pivot_filter.classify finished & ok; second-pass-correct accepted);
reward = 0 if not accepted else 1 + 0.10 * b (in-group shorter-is-better over accepted; 0.5 if < 2 accepted or tie); keep a group iff
>= 1 accepted AND >= 1 rejected (drop all-wrong and all-right). Strata kept: L3-full/mid/mini, L1-full. Works for any k >= 2.
Writes (out dir): r2_groups_raw.jsonl (message rows, round-1 schema), r2_groups_meta.jsonl, r2_groups.jsonl (PRE-RENDERED str rows for the
fs_offline_grpo wrapper, rendered by the stock render_offline_grpo_row, equivalence-checked against the stock tokenisation), R2_GROUPS_REPORT.json
(incl. the group mix: all-wrong / mixed / all-right counts and % per stratum).
Usage: build_r2_groups.py SAMPLES.jsonl [--out DIR] [--min-seed 330000] [--max-seed 399999]"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
STG = Path(os.environ.get("PIVOT_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [str(PIVOT / "grpo"), str(PIVOT / "forced_stop_train"), str(PIVOT), str(PIVOT / "modal"), str(STG / "interp"), str(STG / "ladder"), str(STG / "round2"), str(STG / "eval")]
KEEP = ("L3-full", "L3-mid", "L3-mini", "L1-full")
DEV = set(range(20000, 20060)); HELDOUT = set(range(20000, 20100)); FROZEN = set(range(7700, 7736))


def build(recs, min_seed=330000, max_seed=399999):
    import pivot_filter as pf, pivot_items as pi
    from grpo_reward import group_rewards
    import build_grpo_dataset as BG
    items, by = {}, collections.defaultdict(list)
    for r in recs:
        if r["id"] not in items: items[r["id"]] = pi.build_item(r["seed"], r["stratum"])
        by[r["id"]].append(r)
    bad_hash = BG.eval_prompt_hashes()
    rows, meta = [], []; mixc = collections.defaultdict(collections.Counter)
    for iid, rs in sorted(by.items(), key=lambda kv: items[kv[0]]["seed"]):
        it = items[iid]; st = it["stratum"]
        if st not in KEEP: mixc[st]["dropped_stratum"] += 1; continue
        rs = sorted(rs, key=lambda r: r["j"]); assert len({r["j"] for r in rs}) == len(rs), iid
        if len(rs) < 2: mixc[st]["incomplete_lt2"] += 1; continue
        cls = [pf.classify(it, r) for r in rs]; acc = [bool(c["ok"] and c["finished"]) for c in cls]; ntok = [int(r["n_tokens"]) for r in rs]
        mixc[st]["groups"] += 1; mixc[st]["samples"] += len(rs); mixc[st]["accepted"] += sum(acc); mixc[st]["truncated"] += sum(1 for r in rs if not r.get("finished"))
        if sum(acc) == 0: mixc[st]["all_wrong"] += 1; continue
        if sum(acc) == len(acc): mixc[st]["all_right"] += 1; continue
        mixc[st]["mixed"] += 1
        assert min_seed <= it["seed"] <= max_seed and it["seed"] not in HELDOUT | DEV | FROZEN, ("seed leak", iid)
        assert hashlib.sha256(it["prompt"].encode()).hexdigest() not in bad_hash, ("prompt leak", iid)
        rw = group_rewards(acc, ntok)
        rows.append({"prompt": [{"role": "user", "content": it["prompt"]}], "completions": [[BG.completion_message(r["text"])] for r in rs], "rewards": rw, "reasoning_effort": "minimal"})
        meta.append({"id": iid, "seed": it["seed"], "stratum": st, "rewards": rw, "n_tokens": ntok, "accepted": acc, "finished": [bool(r.get("finished")) for r in rs],
                     "reasons": [c["reason"] for c in cls]})
    tot = collections.Counter()
    for c in mixc.values(): tot.update(c)
    def pct(c): g = c.get("groups", 0); return {k: (c.get(k, 0), round(100 * c.get(k, 0) / g, 1) if g else None) for k in ("all_wrong", "mixed", "all_right")}
    mix = {"per_stratum": {s: dict(c) for s, c in mixc.items()}, "per_stratum_pct": {s: pct(c) for s, c in mixc.items() if s in KEEP}, "total": dict(tot), "total_pct": pct(tot),
           "mixed_fraction": round(tot["mixed"] / tot["groups"], 4) if tot["groups"] else None}
    return rows, meta, mix


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("samples"); ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--min-seed", type=int, default=330000); ap.add_argument("--max-seed", type=int, default=399999); ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(a.samples) if l.strip()]
    recs = [r for r in recs if r.get("finish_reason") != "error"]
    rows, meta, mix = build(recs, a.min_seed, a.max_seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "r2_groups_raw.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    with open(out / "r2_groups_meta.jsonl", "w") as f:
        for m in meta: f.write(json.dumps(m) + "\n")
    rep = {"samples": a.samples, "samples_sha256": hashlib.sha256(open(a.samples, "rb").read()).hexdigest(), "n_records": len(recs), "n_groups_kept": len(rows),
           "kept_by_stratum": dict(collections.Counter(m["stratum"] for m in meta)), "group_mix": mix,
           "reward": "0 if not (finished by EOS within 2048 and frozen scorer ok) else 1 + 0.10*b (round-1 grpo_reward.group_rewards)"}
    if rows:
        allrw = [x for m in meta for x in m["rewards"]]; rep["reward_mean"] = round(statistics.mean(allrw), 4)
        rep["seeds"] = {"min": min(m["seed"] for m in meta), "max": max(m["seed"] for m in meta), "n": len(meta)}
    if rows and not a.no_render:
        import fs_common as F, build_combined as BC
        tok = F.load_tokenizer(str(STG / "round2/pivot/tok")); F.assert_special_ids(tok)
        pre = BC.prerender_grpo(rows, meta, BC.stock_renderer(tok))
        eq = BC.equivalence_check(rows, pre, tok, n=min(24, len(rows)), max_prompt_length=2048, max_completion_length=2048)
        assert eq["ok"], eq
        F.write_jsonl(out / "r2_groups.jsonl", pre)
        rep["prerendered"] = {"path": str(out / "r2_groups.jsonl"), "sha256": F.sha256_file(out / "r2_groups.jsonl"), "rows": len(pre), "equivalence_check_ok": eq["ok"],
                              "prompt_tokens": F.mmm(len(F.enc(tok, r["prompt"])) for r in pre)}
    (out / "R2_GROUPS_REPORT.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({k: rep[k] for k in rep if k != "group_mix"} | {"mix_total_pct": mix["total_pct"], "mixed_fraction": mix["mixed_fraction"]}, indent=1))


if __name__ == "__main__":
    main()

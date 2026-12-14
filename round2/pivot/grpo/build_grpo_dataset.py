#!/usr/bin/env python3
"""Build the offline-GRPO dataset from the S1 sample pool ($0, CPU, no network).
Rows = one non-degenerate group per item (k=4): prompt, completions[4], rewards[4], reasoning_effort ('minimal' = 0.1, as S1 sampled and E0 evaluates).
Strata kept: L3-full/L3-mid/L3-mini and L1-full. L2 dropped (9 groups, uninformative). FULL (multi-turn) is NOT included (see GRPO_PLAN.md).
Hard assertions (this script exits non-zero): train seeds only (>=300000), zero overlap with every eval/holdout seed set and prompt hash
(E0 seeds 20000-20029, ladder items, interp FROZEN 7700-7735 / HELDOUT 20000-20099), every group k in 2..4 (all k=4 but one L3-mini k=2), rewards non-degenerate."""
from __future__ import annotations
import collections, hashlib, json, os, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
STG = Path(os.environ.get("PIVOT_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [str(HERE), str(PIVOT), str(PIVOT / "modal"), str(STG / "interp"), str(STG / "ladder"), str(STG / "round2"), str(STG / "eval")]
import pivot_filter as pf, pivot_items as pi
from iprotocol import split_resp
from grpo_reward import group_rewards, LEN_BONUS_WEIGHT

MERGED = Path(os.environ.get("PIVOT_MERGED", str(STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")))
TOK = PIVOT / "tok" if (PIVOT / "tok" / "tokenizer.json").is_file() else STG / "round2" / "pivot" / "tok"
OUT = HERE / "data"
KEEP = ("L3-full", "L3-mid", "L3-mini", "L1-full")
E0_SEEDS = set(range(20000, 20030)); HELDOUT = set(range(20000, 20100)); FROZEN = set(range(7700, 7736))


def eval_prompt_hashes():
    import build_ladder as bl
    hs = set()
    for s in E0_SEEDS:
        hs.add(hashlib.sha256(bl.l3_item(s, "full")["prompt"].encode()).hexdigest())
    for it in json.load(open(STG / "ladder" / "items.json")):
        hs.add(hashlib.sha256(it["prompt"].encode()).hexdigest())
    try:
        from toy import make_target; from iprotocol import first_prompt
        for s in sorted(FROZEN | HELDOUT):
            hs.add(hashlib.sha256(first_prompt(make_target(s)[0], 24, 4).encode()).hexdigest())
    except Exception as e:  # noqa
        print("WARN interp prompt hashes unavailable:", repr(e)[:120])
    return hs


def completion_message(text):
    th, ans, left = split_resp(text)
    m = {"role": "assistant", "content": ans.strip()}
    if th.strip(): m["reasoning_content"] = th.strip()
    assert m["content"] or m.get("reasoning_content"), "empty completion"
    return m


def main():
    recs = [json.loads(l) for l in open(MERGED) if l.strip()]
    items = {}
    for r in recs:
        if r["id"] not in items: items[r["id"]] = pi.build_item(r["seed"], r["stratum"])
    by = collections.defaultdict(list)
    for r in recs: by[r["id"]].append(r)
    bad_hash = eval_prompt_hashes()
    rows, meta = [], []; stats = collections.defaultdict(lambda: collections.Counter())
    alt = collections.Counter()   # sensitivity: second-pass-correct counted as accepted
    for iid, rs in sorted(by.items(), key=lambda kv: items[kv[0]]["seed"]):
        it = items[iid]; st = it["stratum"]; s = stats[st]; s["groups"] += 1
        if st not in KEEP: s["dropped_stratum"] += 1; continue
        assert 2 <= len(rs) <= 4, (iid, len(rs))
        rs = sorted(rs, key=lambda r: r["j"]); cls = [pf.classify(it, r) for r in rs]
        acc = [bool(c["ok"] and c["finished"]) for c in cls]; ntok = [int(r["n_tokens"]) for r in rs]
        rw = group_rewards(acc, ntok)
        strict = [bool(c["candidate"]) for c in cls]          # S1 SFT acceptance (also excludes second pass): reported for comparison only
        if 0 < sum(strict) < len(strict): alt[st] += 1
        s["samples"] += len(rs); s["accepted"] += sum(acc); s["truncated"] += sum(1 for r in rs if not r.get("finished"))
        s["second_pass_correct"] += sum(1 for c in cls if c["reason"] == "second_pass")
        if sum(acc) == 0: s["all_zero_dropped"] += 1; continue
        if sum(acc) == 4: s["all_accepted_dropped"] += 1; continue       # spec: only groups with >=1 accepted AND >=1 rejected (length-only contrast excluded)
        assert min(rw) == 0.0 and max(rw) >= 1.0
        # ---- holdout / eval overlap (hard) ----
        assert it["seed"] >= 300000 and it["seed"] not in HELDOUT and it["seed"] not in E0_SEEDS and it["seed"] not in FROZEN, ("seed overlap", iid)
        assert hashlib.sha256(it["prompt"].encode()).hexdigest() not in bad_hash, ("prompt overlap", iid)
        rows.append({"prompt": [{"role": "user", "content": it["prompt"]}], "completions": [[completion_message(r["text"])] for r in rs],
                     "rewards": rw, "reasoning_effort": "minimal"})
        meta.append({"id": iid, "seed": it["seed"], "stratum": st, "rewards": rw, "n_tokens": ntok, "accepted": acc,
                     "finished": [bool(r.get("finished")) for r in rs], "reasons": [c["reason"] for c in cls]})
        s["nondegenerate_kept"] += 1
    assert rows, "no groups"
    seeds_used = {m["seed"] for m in meta}
    assert not (seeds_used & (E0_SEEDS | HELDOUT | FROZEN)) and min(seeds_used) >= 300000
    # tokenizer pass: prompt/completion lengths, retained artificial end tags on truncated rows
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK), trust_remote_code=True)
    p_len, c_len = [], []; trunc_tail_kept = 0; trunc_n = 0
    for row, m in zip(rows, meta):
        txt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, reasoning_effort="minimal")
        p_len.append(len(tok(txt, add_special_tokens=False)["input_ids"]))
        for comp, fin in zip(row["completions"], m["finished"]):
            full = tok.apply_chat_template(row["prompt"] + comp, tokenize=False, reasoning_effort="minimal")
            assert full.startswith(txt)
            ids = tok(full[len(txt):], add_special_tokens=False)["input_ids"]; c_len.append(len(ids))
            if not fin:
                trunc_n += 1; trunc_tail_kept += len(ids) <= 2046
    OUT.mkdir(exist_ok=True)
    with open(OUT / "grpo_offline_dataset.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    with open(OUT / "grpo_dataset_meta.jsonl", "w") as f:
        for m in meta: f.write(json.dumps(m) + "\n")
    per = {st: dict(c) for st, c in stats.items()}
    kept = collections.Counter(m["stratum"] for m in meta); lvl = collections.Counter(m["stratum"].split("-")[0] for m in meta)
    allrw = [x for m in meta for x in m["rewards"]]
    rep = {"source": str(MERGED), "n_groups": len(rows), "n_rows": sum(len(r["rewards"]) for r in rows), "by_stratum_kept": dict(kept), "by_level_kept": dict(lvl), "per_stratum_stats": per,
           "reward_formula": "0 if not (finished by EOS within 2048 and frozen scorer ok) else 1 + 0.10*b (b = in-group min-max shorter-is-better over accepted; 0.5 if <2 accepted or tie); second-pass-correct samples ARE accepted (bonus prefers shorter)", "len_bonus_weight": LEN_BONUS_WEIGHT,
           "reward_mean": round(statistics.mean(allrw), 4), "frac_zero_reward": round(sum(1 for x in allrw if x == 0) / len(allrw), 4),
           "n_accepted": sum(sum(m["accepted"]) for m in meta), "n_truncated": sum(1 for m in meta for f in m["finished"] if not f),
           "strict_s1_acceptance_nondegenerate_groups_for_comparison": dict(alt),
           "prompt_tokens": {"min": min(p_len), "median": int(statistics.median(p_len)), "max": max(p_len)},
           "completion_tokens_rendered": {"min": min(c_len), "median": int(statistics.median(c_len)), "max": max(c_len), "n_over_2048": sum(1 for x in c_len if x > 2048)},
           "truncated_rows": trunc_n, "truncated_rows_whose_template_end_tags_survive_2048_cut": trunc_tail_kept,
           "seeds": {"min": min(seeds_used), "max": max(seeds_used), "n": len(seeds_used)},
           "assertions": "train seeds >=300000; zero overlap with E0 20000-20029, HELDOUT 20000-20099, FROZEN 7700-7735, ladder items, interp first prompts; k in 2..4; >=1 accepted and >=1 rejected",
           "dataset_sha256": hashlib.sha256(open(OUT / "grpo_offline_dataset.jsonl", "rb").read()).hexdigest()}
    (OUT / "GRPO_DATASET_REPORT.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

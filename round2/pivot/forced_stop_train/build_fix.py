#!/usr/bin/env python3
"""Arm fix50 dataset ($0, CPU), built to remove the root cause found in FORCED_STOP_ROUND_LOG.md section 4 (unconditional stop at thinking token 0).
One str-schema row per group {prompt, completions, rewards, meta}, three sources:
  grpo        the 311 frozen offline-GRPO groups, taken pre-rendered from data/combined.jsonl (meta.source == 'grpo'); kept so the policy does not drift (Andrej).
  forced_stop variant-P long-cut groups from data/groups.jsonl (cuts 1600/1800 ONLY: the only place a stop is rewarded), seeded subsample.
  anchor      NEW short-prefix groups, one per distinct forced-stop trace: the same trace's rendered prompt + HEADER + its first k thinking tokens,
              k in {0, 200, 400, 600} (round-robin by trace, so every k has ~1/4). Completions: the trace's own next 64 thinking tokens
              (natural continuation, reward 1.0) + 2 forced stops (that trace's first two forced answers, reward 0.0).
              quantile_norm then gives the continuation A > 0 and the forced stop A < 0 at EVERY anchor (asserted below with Halo's own advantages).
              Why the positive continuation matters most: min_log_prob -3 clamps negative-advantage tokens with logp < -3 (logp(<|end_message|>)
              ~ -22 at short prefixes for ckpt-50), so the negative stop rows are inert until P(stop) > 0.05 there; then they become an active guard.
Mix by ROW COUNT (Halo's sampler draws rows uniformly; 50 steps x 8 = 400 rows trained, no row repeats): grpo 311 (40%), forced_stop 272 (35%), anchor 194 (25%).
Leak guard: no row seed in 20000-20099 (dev/heldout) or >= 400000 (screen/reserved).  Usage: python build_fix.py [--out data/fix.jsonl]"""
from __future__ import annotations
import argparse, collections, json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as F  # noqa: E402

KS = (0, 200, 400, 600)
TAIL = 64
N_FORCED_ANCHOR = 2
MIX = {"grpo": 311, "forced_stop": 272, "anchor": 194}


def make_anchor(row, k, tok):
    p = row["prompt"]; i = p.index(F.HEADER) + len(F.HEADER)
    head, prefix_text = p[:i], p[i:]
    pre = F.enc(tok, prefix_text)
    if len(pre) < k + TAIL: return None, "prefix_short"
    if F.enc(tok, F.dec(tok, pre)) != pre: return None, "prefix_roundtrip"
    a_ids, tail = pre[:k], pre[k:k + TAIL]
    a_text, t_text = F.dec(tok, a_ids), F.dec(tok, tail)
    if any(F.is_special(t, tok) for t in a_ids + tail): return None, "special"
    if F.enc(tok, a_text) != a_ids or F.enc(tok, t_text) != tail: return None, "piece_roundtrip"
    prompt = head + a_text
    if F.enc(tok, prompt) != F.enc(tok, head) + a_ids: return None, "prompt_piecewise"
    forced = [c for c in row["completions"] if c.startswith(F.END_TRIPLE_TEXT)][:N_FORCED_ANCHOR]
    if len(forced) < N_FORCED_ANCHOR: return None, "few_forced"
    m = row["meta"]
    return {"prompt": prompt, "completions": [t_text] + forced, "rewards": [1.0] + [0.0] * len(forced),
            "meta": {"source": "anchor", "tid": m["tid"], "id": m["id"], "seed": m["seed"], "stratum": m["stratum"], "nominal": k, "cut": k,
                     "prefix_tokens": k, "prompt_tokens": len(F.enc(tok, prompt)), "natural_tail_tokens": len(tail), "n_forced": len(forced),
                     "from_group": m["group"]}}, "ok"


def leak_ok(seed):
    return seed is None or not (20000 <= int(seed) < 20100 or int(seed) >= 400000)


def build(tok, groups, combined, seed=0):
    rng = random.Random(seed); why = collections.Counter()
    grpo = [r for r in combined if r["meta"].get("source") == "grpo"]
    assert len(grpo) == MIX["grpo"], len(grpo)
    longs = [r for r in groups if r["meta"]["nominal"] in (1600, 1800)]
    assert len(longs) == len(groups), "groups.jsonl must hold only the 1600/1800 cuts"
    fs = [longs[i] for i in sorted(rng.sample(range(len(longs)), MIX["forced_stop"]))]
    seen, anchors = set(), []
    order = list(range(len(groups))); rng.shuffle(order)
    for j in order:
        r = groups[j]
        if r["meta"]["tid"] in seen: continue
        k = KS[len(anchors) % len(KS)]
        a, w = make_anchor(r, k, tok); why[w] += 1
        if a is None: continue
        seen.add(r["meta"]["tid"]); anchors.append(a)
        if len(anchors) == MIX["anchor"]: break
    assert len(anchors) == MIX["anchor"], f"only {len(anchors)} anchors ({dict(why)})"
    rows = []
    for src, rs in (("grpo", grpo), ("forced_stop", fs), ("anchor", anchors)):
        for r in rs:
            r = json.loads(json.dumps(r)); r["meta"]["source"] = src; rows.append(r)
    rng.shuffle(rows)
    for i, r in enumerate(rows): r["meta"]["group"] = i
    bad = [r["meta"].get("seed") for r in rows if not leak_ok(r["meta"].get("seed"))]
    assert not bad, f"leak: seeds {bad[:5]}"
    return rows, why


def report(rows, tok):
    import build_groups as B
    out = {"n_rows": len(rows), "by_source": dict(collections.Counter(r["meta"]["source"] for r in rows)), "anchor_k": {}, "advantages": {}}
    for r in rows:
        m = r["meta"]
        if m["source"] == "anchor": out["anchor_k"][str(m["cut"])] = out["anchor_k"].get(str(m["cut"]), 0) + 1
    agg = collections.defaultdict(list)
    for r in rows:
        if r["meta"]["source"] == "grpo": continue
        p = B.advantage_probe(r, "quantile_norm")
        tag = r["meta"]["source"] + (f"@k{r['meta']['cut']}" if r["meta"]["source"] == "anchor" else "")
        for i in p["forced_index"]: agg[tag + ":forced_stop_first_token"].append(p["advantages"][i])
        for i in p["natural_index"]: agg[tag + ":continue"].append(p["advantages"][i])
        out["impl"] = p["impl"]
    out["advantages"] = {k: {"n": len(v), "mean": round(sum(v) / len(v), 4), "max": round(max(v), 4), "min": round(min(v), 4)} for k, v in sorted(agg.items())}
    for k in KS:   # the required check: the end-of-thinking first token gets a NEGATIVE advantage at every anchor (incl. prefix length 0); continuation positive
        assert out["advantages"][f"anchor@k{k}:forced_stop_first_token"]["max"] < 0, k
        assert out["advantages"][f"anchor@k{k}:continue"]["min"] > 0, k
    k0 = [r for r in rows if r["meta"]["source"] == "anchor" and r["meta"]["cut"] == 0]
    assert all(r["prompt"].endswith(F.HEADER) for r in k0) and all(F.enc(tok, r["completions"][1])[:1] == [F.END] for r in k0)
    out["check_k0"] = {"n": len(k0), "prompt_ends_at_<|content_thinking|>": True, "forced_first_token_is_<|end_message|>": True}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "data" / "fix.jsonl")); ap.add_argument("--tokdir", default=None); a = ap.parse_args(argv)
    tok = F.load_tokenizer(a.tokdir or "/workspace/halo-staging/round2/pivot/tok"); F.assert_special_ids(tok)
    rows, why = build(tok, F.read_jsonl(HERE / "data" / "groups.jsonl"), F.read_jsonl(HERE / "data" / "combined.jsonl"))
    F.write_jsonl(a.out, rows)
    rep = report(rows, tok); rep["anchor_build_reasons"] = dict(why); rep["sha256"] = F.sha256_file(a.out); rep["max_prompt_tokens_anchor"] = max(r["meta"]["prompt_tokens"] for r in rows if r["meta"]["source"] == "anchor")
    Path(a.out).with_name("fix_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

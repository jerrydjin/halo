#!/usr/bin/env python3
"""How many thinking tokens are spent AFTER the correct function expression first appears (P2)? finished-correct vs truncated L3-full traces. CPU only."""
import sys, json, re, statistics as st, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2")]
import pivot_items as PI, pivot_filter as PF
from scorer import compile_fn, truth_table
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(PIV / "tok")); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
FN = re.compile(r"\bf[0-7]\s+(?:AND NOT|AND|OR)\s+f[0-7]\b"); END = 200010
def p2(it, th):
    gt = it["gt"]
    if not all(re.search(re.escape(c) + r"(?!\d)", th) for c in gt["components"]): return False
    g = truth_table(compile_fn(gt["function"]))
    return any(truth_table(compile_fn(m.group(0))) == g for m in FN.finditer(th))
def first_p2(it, body, step=32):
    if not p2(it, tok.decode(body)): return None
    lo, hi = 0, len(body)
    while hi - lo > step:
        mid = (lo + hi) // 2
        if p2(it, tok.decode(body[:mid])): hi = mid
        else: lo = mid
    return hi
recs = [json.loads(l) for l in open(STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")]
fc, tr = [], []; items = {}
for r in recs:
    if r["stratum"] != "L3-full": continue
    it = items.setdefault(r["id"], PI.build_item(r["seed"], r["stratum"])); ids = enc(r["text"])[2:]
    left = END in ids; body = ids[:ids.index(END)] if left else ids
    if r["finished"] and r["finish_reason"] == "stop":
        if PF.classify(it, r)["ok"]: f = first_p2(it, body); fc.append((f, len(body)))
    elif not r["finished"] and r.get("finish_reason") != "error":
        f = first_p2(it, body); tr.append((f, len(body)))
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
gap = [n - f for f, n in fc]; trf = [n - f for f, n in tr if f is not None]
out = {"finished_correct_L3_full": {"n": len(fc), "first_P2_token(median,p10,p90)": [st.median(f for f, _ in fc), q([f for f, _ in fc], .1), q([f for f, _ in fc], .9)], "total_thinking(median)": st.median(n for _, n in fc),
        "tokens_after_first_P2_until_stop(median,p10,p90,max)": [st.median(gap), q(gap, .1), q(gap, .9), max(gap)], "share_with_>=200_tokens_after_P2": round(sum(g >= 200 for g in gap) / len(gap), 3)},
       "truncated_L3_full": {"n": len(tr), "P2_formed_before_cap": len(trf), "first_P2_token(median)": st.median(f for f, _ in tr if f is not None) if trf else None, "tokens_after_first_P2_until_cap(median,p10,p90)": [st.median(trf), q(trf, .1), q(trf, .9)] if trf else None,
                        "share_with_>=200_tokens_after_P2": round(sum(g >= 200 for g in trf) / max(1, len(trf)), 3)}}
json.dump(out, open(HERE / "out/ANSWER_GAP.json", "w"), indent=1); print(json.dumps(out, indent=1))

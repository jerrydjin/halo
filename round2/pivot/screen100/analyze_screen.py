"""Score and analyse the 100-seed paired screen. Usage: analyze_screen.py <records.json> <result.json> <out_dir>   (records.json: {"adapter": {id: rec}, "base": {id: rec}})
Self-test on the E0G greedy data: python analyze_screen.py --selftest ../grpo/e0g/records.json"""
import json, math, sys
from math import comb
sys.path[:0] = ["/workspace/halo-staging/ladder", "/workspace/halo-staging/interp", "/workspace/halo-staging/eval", "/workspace/halo-staging/round2", "/workspace/halo-staging/hcr", "/workspace/halo-staging/round2/pivot/modal"]
from ladder_score import wilson
import pivot_stage_eval as E


def mcnemar_exact(b, c):
    """two-sided exact binomial (p=0.5) on discordant pairs; b = base-only, c = adapter-only."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_newcombe(a, b, c, d, z=1.96):
    """Newcombe (1998) method 10: CI for p1-p2 from paired 2x2 (a=both, b=arm1 only, c=arm2 only, d=neither). arm1=adapter, arm2=base. Returns diff, lo, hi."""
    n = a + b + c + d; p1 = (a + b) / n; p2 = (a + c) / n
    l1, u1 = wilson(a + b, n); l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if den == 0 else (a * d - b * c) / math.sqrt(den)
    phi = max(phi, 0.0)   # Newcombe: use 0 if negative (conservative)
    dlt = p1 - p2
    lo = dlt - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    hi = dlt + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    return dlt, lo, hi


def r(x, k=4): return None if x is None else round(x, k)


def analyze(items, rec):
    ids = [it["id"] for it in items]
    rows = {}
    for arm in ("adapter", "base"):
        res = [(rec[arm][i]["text"], rec[arm][i]["n_tokens"], rec[arm][i]["finished"]) for i in ids]
        rows[arm] = E.score_pass(items, res)
    out = {"n": len(ids), "arms": {}}
    for arm, rs in rows.items():
        n = len(rs); f = sum(x["finished"] for x in rs); ok = sum(x["ok"] for x in rs); lens = [x["n_tokens"] for x in rs if x["finished"]]
        out["arms"][arm] = {"n": n, "finished": f, "finished_wilson95": [r(v, 3) for v in wilson(f, n)], "success": ok, "success_wilson95": [r(v, 3) for v in wilson(ok, n)],
                            "correct_when_finished": [ok, f], "cwf_rate": r(ok / f) if f else None, "cwf_wilson95": [r(v, 3) for v in wilson(ok, f)] if f else None,
                            "median_finished_len": r(E.quant(lens, 0.5), 1), "p90_finished_len": r(E.quant(lens, 0.9), 1), "n_truncated_2048": sum(1 for x in rs if not x["finished"] and x["n_tokens"] >= E.CAP),
                            "n_unfinished_below_cap": sum(1 for x in rs if not x["finished"] and x["n_tokens"] < E.CAP),
                            "mean_tokens_all": r(sum(x["n_tokens"] for x in rs) / n, 1), "buckets": {}}
        for x in rs: out["arms"][arm]["buckets"][x["bucket"]] = out["arms"][arm]["buckets"].get(x["bucket"], 0) + 1
    for key, name in (("finished", "finish"), ("ok", "success")):
        a_ = rows["adapter"]; b_ = rows["base"]
        both = sum(1 for x, y in zip(a_, b_) if x[key] and y[key]); ad_only = sum(1 for x, y in zip(a_, b_) if x[key] and not y[key])
        base_only = sum(1 for x, y in zip(a_, b_) if y[key] and not x[key]); neither = len(a_) - both - ad_only - base_only
        n = len(a_); diff, lo, hi = paired_newcombe(both, ad_only, base_only, neither)
        _, ulo, uhi = (lambda k1, k2: __import__("ladder_score").newcombe(k1, n, k2, n))(both + ad_only, both + base_only)
        out[f"paired_{name}"] = {"both": both, "adapter_only_c": ad_only, "base_only_b": base_only, "neither": neither, "mcnemar_exact_p_two_sided": r(mcnemar_exact(base_only, ad_only), 6),
                                 "diff_adapter_minus_base_pp": r(100 * diff, 2), "paired_newcombe95_pp": [r(100 * lo, 2), r(100 * hi, 2)], "unpaired_newcombe95_pp": [r(100 * ulo, 2), r(100 * uhi, 2)]}
    out["rows"] = {arm: rows[arm] for arm in rows}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        rec = json.load(open(sys.argv[2])); items = E.l3_items()
        rec2 = {a: {x["id"]: x for x in rec[f"{a}_0"]} for a in ("adapter", "base")}
        o = analyze(items, rec2); o.pop("rows")
        print(json.dumps({k: o[k] for k in ("arms", "paired_finish", "paired_success")}, indent=1)[:2500])
        assert o["paired_finish"]["adapter_only_c"] == 6 and o["paired_finish"]["base_only_b"] == 2 and o["paired_success"]["adapter_only_c"] == 5 and o["paired_success"]["base_only_b"] == 3
        assert abs(mcnemar_exact(0, 5) - 0.0625) < 1e-9 and mcnemar_exact(2, 6) == round(2 * sum(comb(8, i) for i in range(3)) / 256, 15) and mcnemar_exact(3, 3) == 1.0
        print("SELFTEST OK"); sys.exit(0)
    import pathlib
    recp, resp, outd = sys.argv[1:4]; rec = json.load(open(recp)); items = json.load(open(resp)) if False else None
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "modal"))
    import pivot_stage_screen as S
    items = S.screen_items(str(pathlib.Path(__file__).resolve().parent / "screen_seeds.json"))
    o = analyze(items, rec); pathlib.Path(outd).mkdir(parents=True, exist_ok=True)
    json.dump(o, open(pathlib.Path(outd) / "SCREEN100_SCORED.json", "w"), indent=1)
    o.pop("rows"); print(json.dumps(o, indent=1))

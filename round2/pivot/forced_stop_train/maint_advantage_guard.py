#!/usr/bin/env python3
"""CPU, $0. Correct-when-finished guard check, through Halo's own tokenize_offline_grpo_rows (the advantage code the trainer uses).
For every group: advantage of CORRECT forced answers (must be > 0), WRONG forced answers (must be < 0) and the natural contrast row (reward = natural_reward).
Also enumerates ALL correctness patterns of 4 forced answers (+ natural row at reward 0) for wrong_reward in {0.0, -0.5} and reports every sign + the margin.
Usage: maint_advantage_guard.py GROUPS.jsonl [--out out/ADVANTAGE_GUARD.json]   (exit 1 if any guard fails)"""
import argparse, itertools, json, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parent.parent.parent
sys.path[:0] = [str(REPO)]
END, EOS = 200010, 200006


def advs(tok, tokenize, prompt, comps, rewards, method):
    t = tokenize({"prompt": [prompt], "completions": [comps], "rewards": [rewards]}, [0], processing_class=tok, max_prompt_length=3712, max_completion_length=64,
                 advantage_method=method, best_completion_emphasis=0.0, eos_token_ids=frozenset([EOS]), drop_degenerate_groups=False)
    return [float(x) for x in t["advantage"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("groups"); ap.add_argument("--out", default=str(HERE / "out/ADVANTAGE_GUARD.json")); ap.add_argument("--method", default="quantile_norm")
    ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    from transformers import AutoTokenizer
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows as tokenize
    import halo.data.pipeline.prompt_completion as PC
    from halo.models.introspection.context_window import is_bounded_length
    PC._close_completions = lambda ids, tok, eos, mx: ids if not is_bounded_length(mx) else [x[:mx] for x in ids]
    tok = AutoTokenizer.from_pretrained(os.environ["PIVOT_TOKDIR"])
    rows = [json.loads(l) for l in open(a.groups)]; rows = rows[:a.limit] if a.limit else rows
    cor, wro, nat, margin, fails = [], [], [], [], []
    for gi, g in enumerate(rows):
        ad = advs(tok, tokenize, g["prompt"], g["completions"], g["rewards"], a.method)
        n = len(g["completions"]) - 1; rw = g["rewards"]
        c = [ad[i] for i in range(n) if rw[i] == max(rw[:n])]; w = [ad[i] for i in range(n) if rw[i] < max(rw[:n])]
        cor += c; wro += w; nat.append(ad[-1])
        if not c or min(c) <= 0: fails.append((gi, "correct<=0"))
        if w and max(w) >= 0: fails.append((gi, "wrong>=0"))
        if w and c: margin.append(min(c) - max(w))
    def st(x): return {"n": len(x), "min": round(min(x), 4), "mean": round(statistics.mean(x), 4), "max": round(max(x), 4)} if x else None
    # exhaustive patterns: 4 forced answers + natural row (reward 0): which patterns have 1..4 correct
    pat = {}
    prompt = rows[0]["prompt"]; comps = rows[0]["completions"][:4] + [rows[0]["completions"][-1]]
    for wr in (0.0, -0.5):
        tab = []
        for bits in itertools.product((1, 0), repeat=4):
            k = sum(bits)
            if k == 0:
                continue
            rewards = [1.0 if b else wr for b in bits] + [0.0]
            ad = advs(tok, tokenize, prompt, comps, rewards, a.method)
            cw = [ad[i] for i in range(4) if bits[i]]; ww = [ad[i] for i in range(4) if not bits[i]]
            tab.append({"correct_bits": list(bits), "adv_correct_min": round(min(cw), 4), "adv_wrong_max": round(max(ww), 4) if ww else None, "adv_natural": round(ad[-1], 4),
                        "ok": min(cw) > 0 and (not ww or max(ww) < 0)})
        pat[f"wrong_reward_{wr}"] = {"all_ok": all(t["ok"] for t in tab), "rows": tab}
    res = {"groups": len(rows), "method": a.method, "advantage_correct_forced": st(cor), "advantage_wrong_forced": st(wro), "advantage_natural_contrast": st(nat),
           "min_margin_correct_minus_wrong_within_group": round(min(margin), 4) if margin else None, "mean_margin": round(statistics.mean(margin), 4) if margin else None,
           "n_groups_with_wrong_forced": len(margin), "guard_failures": fails[:20], "n_guard_failures": len(fails), "patterns": pat,
           "ok": not fails and all(p["all_ok"] for p in pat.values())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "patterns"}, indent=1)); print("patterns ok:", {k: v["all_ok"] for k, v in pat.items()})
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

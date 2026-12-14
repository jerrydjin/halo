#!/usr/bin/env python3
"""CPU: verify Mini tokenization of REAL pre-rendered variant-P groups through Halo's own tokenize_offline_grpo_rows (with the wrapper's no-EOS-append patch).
Checks per row: prompt ends with the prefix (header <|message_model|><|content_thinking|> present exactly once after the user turn), prompt never ends in an end tag, no doubled end tags (200010,200010) anywhere,
forced rows = [200010,200001,200004] + answer + [200010,200006] with exactly two 200010 and one 200006, natural rows contain no special token and no terminator, lengths within caps.
Writes a JSON report with lengths (min/median/p90/max) and counts. Usage: maint_verify_tokenization.py GROUPS.jsonl [--max-prompt 3456] [--max-completion 64] [--out out/TOKENIZATION_CHECK.json] [--limit N]"""
import argparse, collections, json, os, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIV = HERE.parent; REPO = PIV.parent.parent; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [str(REPO)]
END, MM, CT, CTX, EOS = 200010, 200001, 200008, 200004, 200006


def pct(x, q): x = sorted(x); return x[min(len(x) - 1, int(q * len(x)))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("groups"); ap.add_argument("--max-prompt", type=int, default=3840); ap.add_argument("--max-completion", type=int, default=64)
    ap.add_argument("--out", default=str(HERE / "out/TOKENIZATION_CHECK.json")); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--method", default="quantile_norm"); a = ap.parse_args()
    from transformers import AutoTokenizer
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
    import halo.data.pipeline.prompt_completion as PC
    from halo.models.introspection.context_window import is_bounded_length
    PC._close_completions = lambda ids, tok, eos, mx: ids if not is_bounded_length(mx) else [x[:mx] for x in ids]
    tok = AutoTokenizer.from_pretrained(str(Path(os.environ.get("PIVOT_TOKDIR") or STG / "round2/pivot/tok")))
    rows = [json.loads(l) for l in open(a.groups)]; rows = rows[:a.limit] if a.limit else rows
    bad = collections.Counter(); n_rows = 0; pl = []; fl = []; nl = []; adv_forced = []; adv_nat = []; n_forced_per_group = collections.Counter(); left_trunc = 0; doubled = 0
    for gi, g in enumerate(rows):
        t = tokenize_offline_grpo_rows({"prompt": [g["prompt"]], "completions": [g["completions"]], "rewards": [g["rewards"]]}, [gi], processing_class=tok, max_prompt_length=a.max_prompt, max_completion_length=a.max_completion,
                                       advantage_method=a.method, best_completion_emphasis=0.0, eos_token_ids=frozenset([EOS]), drop_degenerate_groups=False)
        full_prompt = tok(g["prompt"], add_special_tokens=False)["input_ids"]
        P = t["prompt_input_ids"][0]; pl.append(len(P)); left_trunc += len(full_prompt) > a.max_prompt
        if P[-1] == END: bad["prompt_ends_with_end_tag"] += 1
        if P.count(CT) < 1 or P.count(MM) < 1: bad["prompt_missing_header"] += 1
        # header after the user turn: the LAST <|content_thinking|> is the one we render, preceded by <|message_model|>
        last_ct = len(P) - 1 - P[::-1].index(CT) if CT in P else -1
        if last_ct < 1 or P[last_ct - 1] != MM: bad["header_not_MM_CT"] += 1
        if last_ct > 0 and END not in P[:last_ct]: bad["no_user_end_tag_before_header"] += 1
        if EOS in P: bad["eos_in_prompt"] += 1
        for i in range(len(P) - 1):
            if P[i] == END and P[i + 1] == END: doubled += 1
        nf = 0
        for c, adv in zip(t["completion_input_ids"], t["advantage"]):
            n_rows += 1
            for i in range(len(c) - 1):
                if c[i] == END and c[i + 1] == END: doubled += 1
            if c[:3] == [END, MM, CTX]:
                nf += 1; fl.append(len(c)); adv_forced.append(adv)
                if c[-2:] != [END, EOS]: bad["forced_not_closed_END_EOS"] += 1
                if c.count(END) != 2 or c.count(EOS) != 1 or c.count(CTX) != 1 or c.count(MM) != 1: bad["forced_tag_counts"] += 1
                if len(c) > a.max_completion: bad["forced_over_cap"] += 1
            else:
                nl.append(len(c)); adv_nat.append(adv)
                if any(x >= 199999 for x in c): bad["natural_has_special_token"] += 1
                if c and c[-1] in (END, EOS): bad["natural_ends_in_terminator"] += 1
                if len(c) != a.max_completion: bad["natural_len_not_cap"] += 1
        n_forced_per_group[nf] += 1
    if doubled: bad["doubled_end_tags"] += doubled
    res = {"groups": len(rows), "rows": n_rows, "prompt_len": {"min": min(pl), "median": statistics.median(pl), "p90": pct(pl, .9), "max": max(pl)}, "prompts_left_truncated": left_trunc,
           "forced_rows": len(fl), "forced_len": {"min": min(fl), "median": statistics.median(fl), "max": max(fl)} if fl else None, "natural_rows": len(nl), "natural_len": {"min": min(nl), "max": max(nl)} if nl else None,
           "forced_rows_per_group": dict(sorted(n_forced_per_group.items())), "advantage_forced": [round(min(adv_forced), 3), round(max(adv_forced), 3)] if adv_forced else None, "advantage_natural": [round(min(adv_nat), 3), round(max(adv_nat), 3)] if adv_nat else None,
           "violations": dict(bad), "ok": not bad and left_trunc == 0, "max_total_sequence_tokens": max(pl) + a.max_completion}
    Path(a.out).parent.mkdir(exist_ok=True, parents=True); json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Combined arm dataset ($0, CPU): the frozen offline-GRPO dataset (grpo/data/grpo_offline_dataset.jsonl, 311 groups: L3 207, L1 104, message-list rows with
reasoning_effort 'minimal') + variant-P forced-stop groups (data/groups.jsonl), in ONE str schema {prompt, completions, rewards, meta} because an HF dataset
column cannot mix list and str. Every GRPO row is PRE-RENDERED with the stock script's own render_offline_grpo_row (render_prompt_completions + chat template
kwargs, reasoning_effort minimal, Mini template in round2/pivot/tok); equivalence_check() proves the wrapper path then tokenizes them to the stock ids
(the only allowed difference: a terminator-less completion that stock closes with an eos, e.g. the single 2,047-token truncated sample). meta.source = grpo|forced_stop.

MIX: --forced-row-fraction F (default 0.5) BY ROW COUNT, because Halo's sampler draws rows uniformly, so row share = share of the 50 x 8 = 400 rows trained.
A forced row costs about one GRPO row of GPU time (a full forward over a ~2.5k-token prompt) but carries few loss tokens. Why 0.5:
 (i)  each forced group contributes ~1 high-signal token (the first completion token: <|end_message|> vs the next thinking token), so the stop signal
      needs many forced groups per step to move the first-token distribution;
 (ii) a GRPO row carries ~1,800 loss tokens and dominates dapo's token normaliser; at equal row share forced rows are still < 5% of loss tokens, so they
      are not diluted further;
 (iii) 400 rows -> ~200 GRPO rows, half the stand-alone GRPO run's exposure.
Rows trained in 400 (mean forced-group row ~46 loss tokens = (4 x 42 + 64) / 5; GRPO row ~1,837):
   F     GRPO rows   forced rows   ~GRPO groups   ~forced groups   forced share of loss tokens
   0.25  300         100           75             20               0.8%
   0.50  200         200           50             40               2.5%
   0.75  100         300           25             60               7.0%
If there are not enough forced rows to reach F over all 1,244 GRPO rows, GRPO groups are subsampled (seeded) instead. groups_report-style output in combined_report.json."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as F  # noqa: E402

GRPO_DATA = F.PIVOT / "grpo" / "data" / "grpo_offline_dataset.jsonl"
GRPO_META = F.PIVOT / "grpo" / "data" / "grpo_dataset_meta.jsonl"
META_KEYS = ("source", "tid", "id", "seed", "stratum", "nominal", "cut", "n_forced", "n_correct", "n_dropped_len", "prefix_tokens", "prompt_tokens",
             "natural_tail_tokens", "forced_completion_tokens", "forced_k", "group")
LIST_KEYS = ("forced_completion_tokens", "forced_k")
TRAINED_ROWS = 400
FORCED_ROW_TOKENS = 46.4     # (4 x 42 + 64) / 5
GRPO_ROW_TOKENS = 1837       # GRPO_PLAN.md: mean completion 1,837 tokens


def uniform_meta(m):
    """Same key set (and list-vs-scalar shape) on every row, so the Arrow JSON loader infers one struct type for the column."""
    return {k: (list(m.get(k) or []) if k in LIST_KEYS else m.get(k)) for k in META_KEYS}


def stock_renderer(tok):
    """The stock script's own render_offline_grpo_row, bound to the Mini tokenizer and reasoning_effort_field='reasoning_effort'."""
    sys.path.insert(0, str(HERE)); import fs_offline_grpo as W
    S = W.load_offline_script()
    render = getattr(S, "_fs_stock_render", None) or S.render_offline_grpo_row
    return lambda row: render(dict(row), tokenizer=tok, tools_field=None, reasoning_effort_field="reasoning_effort")


def prerender_grpo(rows, metas, render):
    assert len(rows) == len(metas), f"GRPO dataset has {len(rows)} rows but its meta file {len(metas)}"
    out = []
    for i, (r, m) in enumerate(zip(rows, metas)):
        F.check_seed(m["seed"])
        assert list(map(float, r["rewards"])) == list(map(float, m["rewards"])), f"GRPO row {i} rewards differ from its meta row"
        rr = render(r)
        assert isinstance(rr["prompt"], str) and all(isinstance(c, str) for c in rr["completions"])
        out.append({"prompt": rr["prompt"], "completions": list(rr["completions"]), "rewards": [float(x) for x in r["rewards"]],
                    "meta": uniform_meta({"source": "grpo", "id": m["id"], "seed": int(m["seed"]), "stratum": m["stratum"], "group": i})})
    return out


def mix(grpo_rows, forced_rows, fraction=0.5, max_forced_groups=None, seed=0):
    """-> (rows, stats). Selects whole groups so that forced rows / all rows ~= fraction (by row count)."""
    assert 0.0 < fraction < 1.0, "--forced-row-fraction must be in (0, 1)"
    rng = random.Random(seed)
    forced = list(forced_rows); rng.shuffle(forced)
    if max_forced_groups is not None:
        forced = forced[:max_forced_groups]
    grpo = list(grpo_rows); rng.shuffle(grpo)
    g_total = sum(len(r["completions"]) for r in grpo)
    target_f = fraction / (1 - fraction) * g_total
    take_f, nf = [], 0
    for r in forced:
        if nf >= target_f:
            break
        take_f.append(r); nf += len(r["completions"])
    take_g, ng = grpo, g_total
    if nf < target_f:   # not enough forced rows: subsample GRPO groups to hold the fraction
        target_g = nf * (1 - fraction) / fraction; take_g, ng = [], 0
        for r in grpo:
            if ng >= target_g:
                break
            take_g.append(r); ng += len(r["completions"])
    rows = take_f + take_g; rng.shuffle(rows)
    stats = {"fraction_requested": fraction, "forced_groups": len(take_f), "forced_rows": nf, "grpo_groups": len(take_g), "grpo_rows": ng,
             "forced_row_fraction_achieved": round(nf / max(1, nf + ng), 4), "forced_groups_available": len(forced_rows),
             "grpo_subsampled": len(take_g) < len(grpo_rows)}
    return rows, stats


def mix_table(grpo_rows, forced_rows, fractions=(0.25, 0.5, 0.75), max_forced_groups=None, seed=0):
    out = {}
    for f in fractions:
        _, s = mix(grpo_rows, forced_rows, f, max_forced_groups, seed)
        out[f"F={f}"] = dict(s, trained_rows_of_400={"grpo": round(TRAINED_ROWS * (1 - s["forced_row_fraction_achieved"])),
                                                    "forced": round(TRAINED_ROWS * s["forced_row_fraction_achieved"])},
                             forced_loss_token_share=round(f * FORCED_ROW_TOKENS / (f * FORCED_ROW_TOKENS + (1 - f) * GRPO_ROW_TOKENS), 4))
    return out


def equivalence_check(raw_rows, prerendered_rows, tok, n=20, max_prompt_length=3712, max_completion_length=2048):
    """Stock path (stock render -> tokenize_offline_grpo_rows with the stock eos close) vs wrapper path (pre-rendered str rows -> no-eos close).
    -> report; ok iff every prompt is identical and every completion identical except completions the stock path closed with an eos."""
    import halo.data.pipeline.prompt_completion as PC
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
    stock_close = getattr(PC, "_fs_stock_close", PC._close_completions)
    kw = dict(processing_class=tok, max_prompt_length=max_prompt_length, max_completion_length=max_completion_length, advantage_method="quantile_norm",
              best_completion_emphasis=0.0, eos_token_ids=frozenset([F.EOS]), drop_degenerate_groups=True)
    render = stock_renderer(tok)
    stock_rows = [render(r) for r in raw_rows[:n]]
    cols = lambda rows: {"prompt": [r["prompt"] for r in rows], "completions": [r["completions"] for r in rows], "rewards": [r["rewards"] for r in rows]}
    saved = PC._close_completions
    try:
        PC._close_completions = stock_close; a = tokenize_offline_grpo_rows(cols(stock_rows), list(range(len(stock_rows))), **kw)
        PC._close_completions = F.no_eos_close_completions; b = tokenize_offline_grpo_rows(cols(prerendered_rows[:n]), list(range(len(stock_rows))), **kw)
    finally:
        PC._close_completions = saved
    rep = {"groups": len(stock_rows), "rows": len(a["completion_input_ids"]), "prompt_identical": a["prompt_input_ids"] == b["prompt_input_ids"],
           "advantage_identical": a["advantage"] == b["advantage"], "completion_identical": 0, "eos_closed_by_stock_only": [], "other_diff": 0}
    for i, (x, y) in enumerate(zip(a["completion_input_ids"], b["completion_input_ids"], strict=True)):
        if x == y:
            rep["completion_identical"] += 1
        elif x == y + [F.EOS] or (len(x) == len(y) == max_completion_length and x[:-1] == y[:-1] and x[-1] == F.EOS):
            rep["eos_closed_by_stock_only"].append({"row": i, "len_wrapper": len(y)})
        else:
            rep["other_diff"] += 1
    rep["ok"] = rep["prompt_identical"] and rep["advantage_identical"] and rep["other_diff"] == 0 and len(rep["eos_closed_by_stock_only"]) <= 1
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grpo", default=str(GRPO_DATA)); ap.add_argument("--grpo-meta", default=str(GRPO_META))
    ap.add_argument("--groups", default=str(HERE / "data" / "groups.jsonl")); ap.add_argument("--tokdir", default=os.environ.get("PIVOT_TOKDIR"))
    ap.add_argument("--out", default=str(HERE / "data")); ap.add_argument("--forced-row-fraction", type=float, default=0.5)
    ap.add_argument("--max-forced-groups", type=int, default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--equivalence-rows", type=int, default=24)
    a = ap.parse_args(argv)
    raw = F.read_jsonl(a.grpo); metas = F.read_jsonl(a.grpo_meta); forced = F.read_jsonl(a.groups)
    try:
        F.check_seeds(m["seed"] for m in metas); F.check_seeds(r["meta"]["seed"] for r in forced)
    except AssertionError as e:
        print(str(e), file=sys.stderr); return 3
    tok = F.load_tokenizer(a.tokdir); F.assert_special_ids(tok)
    grpo = prerender_grpo(raw, metas, stock_renderer(tok))
    forced = [dict(r, meta=uniform_meta(dict(r["meta"], source="forced_stop"))) for r in forced]
    rows, stats = mix(grpo, forced, a.forced_row_fraction, a.max_forced_groups, a.seed)
    eq = equivalence_check(raw, grpo, tok, n=a.equivalence_rows)
    assert eq["ok"], f"pre-rendered GRPO rows do not tokenize like the stock path: {eq}"
    gtok = [len(F.enc(tok, c)) for r in grpo for c in r["completions"]]
    out = Path(a.out); F.write_jsonl(out / "combined.jsonl", rows)
    rep = {"mix": stats, "table": mix_table(grpo, forced, max_forced_groups=a.max_forced_groups, seed=a.seed), "equivalence_check": eq,
           "grpo_rendered_completion_tokens": F.mmm(gtok), "grpo_prompt_tokens": F.mmm(len(F.enc(tok, r["prompt"])) for r in grpo),
           "inputs": {"grpo": a.grpo, "grpo_sha256": F.sha256_file(a.grpo), "groups": a.groups, "groups_sha256": F.sha256_file(a.groups)},
           "combined_sha256": F.sha256_file(out / "combined.jsonl"), "n_rows_file": len(rows),
           "why_0.5": "see module docstring: stop signal needs many forced groups; GRPO rows dominate dapo's token normaliser; 400 rows -> ~200 GRPO rows"}
    (out / "combined_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({"mix": stats, "equivalence_ok": eq["ok"], "sha": rep["combined_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

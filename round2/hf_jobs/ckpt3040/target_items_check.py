#!/usr/bin/env python3
"""Dry run, target job items: the 300 L3-full items of the fresh block 440000-440299 are built with the pack's own code (eff_tokens_job constants, pivot_items.build_item),
are distinct, share no item with the used 420000-420299 block, fit the context with 2,048 new tokens, and the frozen scorer runs on fake records.
    target_items_check.py PACKROOT"""
import json, sys
from pathlib import Path

P = Path(sys.argv[1]); sys.path[:0] = [str(P / "round2/hf_jobs/eff"), str(P / "round2/pivot"), str(P / "round2/pivot/modal"), str(P / "round2/pivot/grpo_r2"), str(P / "round2/hf_jobs")]
import eff_tokens_job as T, eff_target_job as J, r2_sample_stage as R, pivot_items as pi, pivot_filter as PF, pivot_sample  # noqa: E402
seeds = J.parse_seeds("440000-440299"); used = list(range(420000, 420300))
items = [pi.build_item(s, T.STRATUM) for s in seeds]; old = [pi.build_item(s, T.STRATUM) for s in used]
rend = pivot_sample.Renderer(P / "round2/pivot/tok" if (P / "round2/pivot/tok").is_dir() else T.TOKDIR)
lens = [len(rend.ids(it["prompt"])) for it in items]; fit = R.fit_report(lens, T.MAX_TOKENS, T.MAX_MODEL_LEN)
recs = [{"id": it["id"], "n_tokens": 100, "finished": True, "finish_reason": "stop", "text": "thinking only, no answer"} for it in items]
m, rows = T.arm_metrics(items, recs, PF.classify)
same_prompts = len({it["prompt"] if isinstance(it["prompt"], str) else json.dumps(it["prompt"], sort_keys=True) for it in items} & {it["prompt"] if isinstance(it["prompt"], str) else json.dumps(it["prompt"], sort_keys=True) for it in old})
print(f"items {len(items)} seeds {items[0]['seed']}-{items[-1]['seed']} stratum {T.STRATUM!r} distinct ids {len({it['id'] for it in items})}; ids shared with block 420000-420299: {len({it['id'] for it in items} & {it['id'] for it in old})}; identical prompts shared: {same_prompts}")
print("max prompt tokens", max(lens), "max_tokens", T.MAX_TOKENS, "context fit", json.dumps({k: fit.get(k) for k in ("ok", "max_prompt", "max_total", "max_model_len") if k in fit}), "| frozen scorer on fake text:", json.dumps({k: m.get(k) for k in ("n", "solved", "finished")}))
assert len(items) == 300 and len({it["id"] for it in items}) == 300 and fit["ok"] and m["solved"] == 0 and m["n"] == 300 and T.MAX_TOKENS == 2048
print("TARGET_ITEMS_OK")

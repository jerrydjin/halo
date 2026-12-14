#!/usr/bin/env python3
"""Build the stop-token probe inputs on CPU (token ids, no GPU). 10 training traces (distinct seeds, thinking prefix >= 1600 tokens) cut to
k = 0, 200, 800, 1600 thinking tokens, plus 8 dev L3 items at k = 0 rendered exactly as the eval does + '<|message_model|><|content_thinking|>'.
Output: probe/probe_inputs.json  [{id, k, src, input_ids}]"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
OPEN = "<|message_model|><|content_thinking|>"
KS = [0, 200, 800, 1600]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/workspace/halo-staging/round2/pivot/tok", trust_remote_code=True)
    rows = [json.loads(l) for l in open(HERE / "data" / "groups.jsonl")]
    seen, out = set(), []
    for r in rows:
        s = r["meta"]["seed"]
        if s in seen or r["meta"]["prefix_tokens"] < 1600: continue
        p = r["prompt"]; i = p.index(OPEN) + len(OPEN)
        head = tok(p[:i], add_special_tokens=False)["input_ids"]; pre = tok(p[i:], add_special_tokens=False)["input_ids"]
        if len(pre) < 1600: continue
        seen.add(s)
        for k in KS: out.append({"id": f"train-{s}", "k": k, "src": "train_trace", "input_ids": head + pre[:k]})
        if len(seen) == 10: break
    sys.path[:0] = [str(HERE.parent / "modal")] + [f"/workspace/halo-staging/{d}" for d in ("ladder", "interp", "eval", "round2", "hcr", "scripts")]
    import pivot_stage_eval as E
    for it in E.l3_items()[:8]:
        r = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort=0.1) + OPEN
        out.append({"id": it["id"], "k": 0, "src": "dev_eval_render", "input_ids": tok(r, add_special_tokens=False)["input_ids"]})
    assert all(o["input_ids"][-1] == 200008 for o in out if o["k"] == 0), "k=0 must end at <|content_thinking|>"
    (HERE / "probe").mkdir(exist_ok=True); json.dump(out, open(HERE / "probe" / "probe_inputs.json", "w"))
    print(len(out), "inputs; max len", max(len(o["input_ids"]) for o in out))


if __name__ == "__main__":
    main()

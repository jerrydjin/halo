#!/usr/bin/env python3
"""Variant P: prefix in the PROMPT (pre-rendered strings), completion = [END_TRIPLE + answer] (forced) or the next natural tokens (contrast). CPU-only check with Halo's own offline-GRPO tokenizer.
Stock Halo offline GRPO cannot do this (prompt must be List[Dict]; the Mini template always closes the assistant turn), so it needs a thin wrapper script that feeds these strings in place of render_offline_grpo_row."""
import json, os, random, sys, collections, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"; REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo"))
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
import pivot_items as PI, pivot_filter as PF
from ladder_score import gold_text, corrupt_text
from transformers import AutoTokenizer
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
tok = AutoTokenizer.from_pretrained(str(PIV / "tok")); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
MM, CT, END, CTX, EOS = 200001, 200008, 200010, 200004, 200006
render = lambda m: tok.apply_chat_template(m, tokenize=False, reasoning_effort="minimal")
cuts = json.load(open(OUT / "cuts_manifest.json"))["cuts"]; recs = {(r["id"], r["j"]): r for r in map(json.loads, open(STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")) if not r["finished"] and r["stratum"].startswith("L3")}
rng = random.Random(3); sub = rng.sample([c for c in cuts if c["sentence_snapped"]], 60); items = {}
TAIL = 96; MAXC = 64; MAXP = 3456
batch = {"prompt": [], "completions": [], "rewards": []}; notes = collections.Counter(); meta = []
for x in sub:
    it = items.setdefault(x["id"], PI.build_item(x["seed"], x["stratum"])); r = recs[(x["id"], x["j"])]; ids = enc(r["text"])[2:]; pre = ids[:x["cut"]]; tail = ids[x["cut"]:x["cut"] + TAIL]
    prompt = render([{"role": "user", "content": it["prompt"]}]) + "<|message_model|><|content_thinking|>" + tok.decode(pre)
    gold = gold_text(it).split("<|content_text|>")[1].rsplit("<|end_message|>", 1)[0]; wrong = corrupt_text(it, "wrong_gate").split("<|content_text|>")[1].rsplit("<|end_message|>", 1)[0]
    forced = [("<|end_message|><|message_model|><|content_text|>" + (gold if rng.random() < 0.5 else wrong) + "<|end_message|><|content_model_end_sampling|>") for _ in range(4)]
    rew = [1.0 if gold in f else 0.0 for f in forced]; nat = tok.decode(tail); notes["tail_roundtrip_ok"] += enc(nat) == tail; notes["n"] += 1
    batch["prompt"].append(prompt); batch["completions"].append(forced + [nat]); batch["rewards"].append(rew + [0.0])
out = tokenize_offline_grpo_rows(batch, list(range(len(sub))), processing_class=tok, max_prompt_length=MAXP, max_completion_length=MAXC, advantage_method="quantile_norm", best_completion_emphasis=0.0, eos_token_ids=frozenset([EOS]), drop_degenerate_groups=True)
pl = [len(p) for p in out["prompt_input_ids"]]; cl = [len(c) for c in out["completion_input_ids"]]
forced_rows = [c for c in out["completion_input_ids"] if c[:3] == [END, MM, CTX]]; nat_rows = [c for c in out["completion_input_ids"] if c[:3] != [END, MM, CTX]]
res = {"prompt_prefix_max_prompt_length": MAXP, "max_completion_length": MAXC, "groups_kept": len(set(out["group_id"])), "rows": len(cl), "prompt_len(min,median,max)": [min(pl), st.median(pl), max(pl)], "prompt_rows_at_cap(left-truncated)": sum(p >= MAXP for p in pl),
       "forced_rows": len(forced_rows), "forced_completion_len(min,max)": [min(map(len, forced_rows)), max(map(len, forced_rows))], "forced_rows_start_with_END_TRIPLE": sum(c[:3] == [END, MM, CTX] for c in forced_rows),
       "forced_rows_end_with_EOS": sum(c[-1] == EOS for c in forced_rows), "natural_rows": len(nat_rows), "natural_len(min,max)": [min(map(len, nat_rows)), max(map(len, nat_rows))], "natural_rows_with_any_end_tag_or_eos": sum((END in c) or (EOS in c) for c in nat_rows),
       "natural_tail_retokenizes_identically": f"{notes['tail_roundtrip_ok']}/{notes['n']}", "advantage(min,max)": [round(min(out['advantage']), 3), round(max(out['advantage']), 3)],
       "prompt_sequence_tokens_per_row(prompt+completion, max)": max(pl) + max(cl)}
json.dump(res, open(OUT / "VARIANT_P.json", "w"), indent=1); print(json.dumps(res, indent=1))

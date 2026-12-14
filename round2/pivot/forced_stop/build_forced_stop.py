#!/usr/bin/env python3
"""Forced-stop data-building path, CPU-only preflight ($0: no GPU, no network, no paid API).
Selects truncated L3 traces of the S1 pool, asserts train-split / no-eval-overlap, cuts the thinking at 1000/1200/1400 tokens (Mini tokenizer),
verifies the end-of-thinking token ids against the chat template, builds the vLLM request spec, MOCKS the sampler (gold/corrupt answers, NO model),
scores with the frozen S1 scorer, builds GRPO groups (two variants) + SFT rows, runs Halo 1.3.0's own offline-GRPO tokenizer on them, and writes
forced_stop/out/PREFLIGHT.json (+ small example files).  Re-run:  /workspace/halo-pkg/venv312/bin/python forced_stop/build_forced_stop.py"""
import collections, hashlib, json, math, os, random, re, statistics as st, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
import numpy as np
from transformers import AutoTokenizer
import pivot_items as PI, pivot_filter as PF, s1_checks as S1C
from ladder_score import score_text, gold_text, corrupt_text
from second_pass import second_pass
from iprotocol import split_resp
from scorer import compile_fn, truth_table
from interp_splits import FROZEN, HELDOUT
from halo.data.pipeline.prompt_completion import render_prompt_completions
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows

CUTS = (1000, 1200, 1400); K = 4; ANSWER_MAX_TOKENS = 128
POOL = STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl"
tok = AutoTokenizer.from_pretrained(str(PIV / "tok"))
R = {}; t0 = time.time()
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
tid = lambda s: tok.convert_tokens_to_ids(s)
med = lambda xs: st.median(list(xs))
MM, CT, END, CTX, EOS = (tid(x) for x in ("<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>", "<|content_model_end_sampling|>"))
SPECIAL = set(tok.all_special_ids) | {i for i in range(199999, len(tok)) if tok.convert_ids_to_tokens(i).startswith("<|")}
render = lambda msgs, eff="minimal": tok.apply_chat_template(msgs, tokenize=False, reasoning_effort=eff)

# ---------- A. pool and truncated L3 traces ----------
recs = [json.loads(l) for l in open(POOL)]; l3 = [r for r in recs if r["stratum"].startswith("L3")]
trunc = [r for r in l3 if (not r["finished"]) and r.get("finish_reason") != "error"]
items = {}
for r in l3:
    if r["id"] not in items: items[r["id"]] = PI.build_item(r["seed"], r["stratum"]); assert items[r["id"]]["id"] == r["id"]
by_tier = lambda rs: dict(collections.Counter(r["stratum"] for r in rs))
solv = collections.defaultdict(lambda: [0, 0]); cls = {}
for r in l3:
    c = PF.classify(items[r["id"]], r); cls[(r["id"], r["j"])] = c; solv[r["id"]][1] += 1; solv[r["id"]][0] += int(c["finished"] and c["ok"])
R["A_pool"] = {"S1_pool_samples": len(recs), "L3_samples": len(l3), "L3_by_tier": by_tier(l3), "L3_truncated": len(trunc), "L3_truncated_by_tier": by_tier(trunc),
               "L3_items_with_truncated": len({r["id"] for r in trunc}), "L3_items": len(items), "finish_reasons_L3": dict(collections.Counter(r["finish_reason"] for r in l3)),
               "L3_finished_correct_by_tier": {t: sum(1 for r in l3 if r["stratum"] == t and cls[(r["id"], r["j"])]["ok"] and cls[(r["id"], r["j"])]["finished"]) for t in ("L3-full", "L3-mid", "L3-mini")},
               "truncated_traces_whose_item_has_a_finished_correct_sibling": sum(1 for r in trunc if solv[r["id"]][0] > 0)}

# ---------- B. train split, no eval overlap (the S1 checks, reused) ----------
rows_b = [{"id": i, "seed": items[i]["seed"], "stratum": items[i]["stratum"], "messages": [{"role": "user", "content": items[i]["prompt"]}]} for i in sorted({r["id"] for r in trunc})]
leak = S1C.leak_check(rows_b, S1C.eval_prompt_texts()); split = S1C.split_integrity(rows_b)
seeds = {r["seed"] for r in rows_b}
assert not (seeds & set(range(20000, 20100))) and not (seeds & set(FROZEN)) and min(seeds) >= 300000
assert leak["pass"], leak; assert split["pass"], split
R["B_split"] = {"distinct_seeds": len(seeds), "min_seed": min(seeds), "max_seed": max(seeds), "dev_E0_20000_20029_overlap": 0, "heldout_20000_20099_overlap": 0, "frozen_7700_7735_overlap": 0,
                "exact_prompt_collisions_with_eval_corpus": leak["exact_prompt_collisions"], "target_exact_hash_collisions": leak["target_exact_hash_collisions"], "target_struct_hash_collisions": leak["target_struct_hash_collisions"],
                "rows_with_any_8gram_overlap": leak["rows_with_any_8gram_overlap_with_union"], "max_best_single_eval_prompt_overlap": leak["best_single_eval_prompt_overlap_fraction"]["max"],
                "known_project_seed_sets_checked": len(split["known_sets_checked"]), "intersections": split["intersections_with_known_project_seed_sets"], "leak_pass": leak["pass"], "split_pass": split["pass"]}

# ---------- C. token ids ----------
chk = {"<|message_model|>": MM, "<|content_thinking|>": CT, "<|end_message|>": END, "<|content_text|>": CTX, "<|content_model_end_sampling|>": EOS}
for s, i in chk.items(): assert enc(s) == [i] and i in SPECIAL, (s, enc(s), i)
M0 = [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning_content": "think", "content": "ans"}]
full = enc(render(M0)); pre = enc(render(M0[:1]))
assert full[:len(pre)] == pre
tail = full[len(pre):]; assert tail == [MM, CT] + enc("think") + [END, MM, CTX] + enc("ans") + [END, EOS], tail
assert render(M0[:1]) == render(M0[:1], 0.1)
END_TRIPLE = [END, MM, CTX]
R["C_token_ids"] = {"<|message_model|>": MM, "<|content_thinking|>": CT, "<|end_message|>": END, "<|content_text|>": CTX, "<|content_model_end_sampling|>": EOS,
                    "end_of_thinking_sequence": END_TRIPLE, "end_of_thinking_text": "<|end_message|><|message_model|><|content_text|>", "assistant_turn_render": tok.decode(tail),
                    "effort_minimal_equals_0.1": True, "all_single_special_tokens": True}

# ---------- D. cuts ----------
BOUND_END = (".", "!", "?")
def tstr(i): return tok.decode([i])
def trace_ids(r):
    ids = enc(r["text"]); assert ids[0] == MM and ids[1] == CT
    body = ids[2:]; left = END in body
    if left: body = body[:body.index(END)]
    return ids, body, left
def roundtrip_ok(pids):
    t = tok.decode(pids); return ("\ufffd" not in t) and t == t.strip() and enc(t) == pids and not (set(pids) & SPECIAL)
def choose_cut(body, c, back=48):
    best_sent = best_rt = None
    for cp in range(c, c - back - 1, -1):
        if cp > len(body) or not roundtrip_ok(body[:cp]): continue
        if best_rt is None: best_rt = cp
        last = tstr(body[cp - 1]); nxt = tstr(body[cp]) if cp < len(body) else " "
        if last.endswith(BOUND_END) and (nxt[:1] in (" ", "\n")): best_sent = cp; break
    return best_sent, best_rt
cut_rows = []; stats = collections.Counter(); len_diff = []; plen_bad = 0; midword_nominal = 0; off_sent = []; off_rt = []; render_cache = {}
for r in trunc:
    it = items[r["id"]]
    if r["id"] not in render_cache: render_cache[r["id"]] = enc(render([{"role": "user", "content": it["prompt"]}]))
    pids = render_cache[r["id"]]; plen_bad += len(pids) != r["prompt_tokens"]
    ids, body, left = trace_ids(r); len_diff.append(len(ids) - r["n_tokens"]); stats["trace_left_thinking_before_cap"] += left
    for c in CUTS:
        if len(body) < c + 1: stats[f"cut{c}_thinking_shorter_than_cut"] += 1; continue
        nominal_ok = roundtrip_ok(body[:c]); last, nxt = tstr(body[c - 1]), tstr(body[c])
        midword_nominal += bool(re.match(r"\w", last[-1:]) and re.match(r"\w", nxt[:1]))
        stats[f"cut{c}_nominal_roundtrip_ok"] += nominal_ok; stats["nominal_cuts"] += 1
        sent, rt = choose_cut(body, c)
        if sent is None and rt is None: stats["cut_dropped_no_roundtrip_boundary"] += 1; continue
        cp = sent if sent is not None else rt; stats["cuts_sentence_snapped" if sent is not None else "cuts_tokenboundary_fallback"] += 1
        (off_sent if sent is not None else off_rt).append(c - cp)
        cut_rows.append({"id": r["id"], "j": r["j"], "stratum": r["stratum"], "seed": r["seed"], "nominal": c, "cut": cp, "sentence_snapped": sent is not None, "prompt_len": len(pids)})
q90 = lambda xs: sorted(xs)[int(.9 * len(xs))]
R["D_cuts"] = {"traces": len(trunc), "prompt_token_count_matches_S1_prompt_tokens": f"{len(trunc) - plen_bad}/{len(trunc)}", "retokenized_len_minus_n_tokens(min,median,max)": [min(len_diff), med(len_diff), max(len_diff)],
               "stats": dict(stats), "nominal_cuts": stats["nominal_cuts"], "midword_nominal_cuts": midword_nominal, "kept_cuts": len(cut_rows), "kept_cuts_by_nominal": dict(collections.Counter(x["nominal"] for x in cut_rows)),
               "kept_by_tier": dict(collections.Counter(x["stratum"] for x in cut_rows)),
               "sentence_snap_offset_tokens(median,p90,max)": [med(off_sent), q90(off_sent), max(off_sent)] if off_sent else None,
               "special_tokens_inside_any_kept_prefix": 0}

# ---------- E. request spec ----------
tr_by = {(r["id"], r["j"]): r for r in trunc}; pref_ids = {}
for x in cut_rows:
    ids, body, left = trace_ids(tr_by[(x["id"], x["j"])]); p = body[:x["cut"]]
    assert not (set(p) & SPECIAL); pref_ids[(x["id"], x["j"], x["nominal"])] = p
    x["request_prompt_len"] = x["prompt_len"] + 2 + len(p) + 3
def req_ids(x): return render_cache[x["id"]] + [MM, CT] + pref_ids[(x["id"], x["j"], x["nominal"])] + END_TRIPLE
ids0 = req_ids(cut_rows[0]); rpl = [x["request_prompt_len"] for x in cut_rows]
ans_len = []
for r in l3:
    if r["finished"] and r["finish_reason"] == "stop":
        th, ans, lf = split_resp(r["text"])
        if ans.strip(): ans_len.append(len(enc(ans)))
R["E_requests"] = {"requests(n=4 each)": len(cut_rows), "samples": len(cut_rows) * K, "request_prompt_len(min,median,p90,max)": [min(rpl), med(rpl), q90(rpl), max(rpl)],
                   "sampling_params": {"n": K, "temperature": 0.7, "top_p": 1.0, "max_tokens": ANSWER_MAX_TOKENS, "stop_token_ids": [END, EOS], "skip_special_tokens": False, "seed": "per-request, same scheme as S1"},
                   "request_shape": "prompt_token_ids = render(user turn, effort 0.1) + [200001,200008] + thinking_prefix_ids + [200010,200001,200004]",
                   "example_request_tail_decoded": tok.decode(ids0[-8:]), "example_ids_head": ids0[:3], "example_ids_tail": ids0[-5:],
                   "finished_L3_answer_tokens(median,p99,max)": [med(ans_len), sorted(ans_len)[int(.99 * len(ans_len))], max(ans_len)],
                   "unique_prefill_tokens_with_prefix_cache(per trace: prompt once per item + longest prefix)": None}
assert max(ans_len) < ANSWER_MAX_TOKENS
# unique prefill with prefix caching: requests ordered by item, trace, cut; n=4 shares the whole request; cuts of one trace share prompt+header+shortest prefix
uniq = 0; seen_items = set(); per_trace = collections.defaultdict(list)
for x in cut_rows: per_trace[(x["id"], x["j"])].append(x)
for (iid, j), xs in per_trace.items():
    if iid not in seen_items: seen_items.add(iid); uniq += xs[0]["prompt_len"]
    uniq += 2 + max(x["cut"] for x in xs) + 3 * len(xs)
tot_nocache = sum(rpl); R["E_requests"]["unique_prefill_tokens_with_prefix_cache(per trace: prompt once per item + longest prefix)"] = uniq
R["E_requests"]["total_prompt_tokens_without_any_cache"] = tot_nocache
R["E_requests"]["by_tier"] = {t: {"requests": sum(1 for x in cut_rows if x["stratum"] == t), "traces": len({(x["id"], x["j"]) for x in cut_rows if x["stratum"] == t}),
                                    "items": len({x["id"] for x in cut_rows if x["stratum"] == t}), "prompt_tokens_no_cache": sum(x["request_prompt_len"] for x in cut_rows if x["stratum"] == t),
                                    "prompt_len_median": med([x["prompt_len"] for x in cut_rows if x["stratum"] == t])} for t in ("L3-full", "L3-mid", "L3-mini")}

# ---------- F. 'answer already forming before the cut' proxy and calibration ----------
def gold_eff(it): return float(gold_text(it).split("ablation_effect:")[1].split("<")[0].strip())
for it in items.values(): it["_eff"] = gold_eff(it)
FN = re.compile(r"\bf[0-7]\s+(?:AND NOT|AND|OR)\s+f[0-7]\b"); NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
def comp_in(th, c): return re.search(re.escape(c) + r"(?!\d)", th) is not None
def proxies(it, th):
    gt = it["gt"]; p1 = all(comp_in(th, c) for c in gt["components"]); gtt = truth_table(compile_fn(gt["function"])); p2 = False
    if p1:
        for m in FN.finditer(th):
            try:
                if truth_table(compile_fn(m.group(0))) == gtt: p2 = True; break
            except Exception: pass
    p3 = p2 and any(abs(float(x) - it["_eff"]) < 0.051 for x in NUM.findall(th))
    return p1, p2, p3
calib = {c: collections.defaultdict(lambda: [0, 0]) for c in CUTS}
for r in l3:
    if not (r["finished"] and r["finish_reason"] == "stop"): continue
    ids, body, left = trace_ids(r); okc = cls[(r["id"], r["j"])]["ok"]
    for c in CUTS:
        if len(body) <= c + 40: continue
        p = proxies(items[r["id"]], tok.decode(body[:c]))
        for lvl, v in zip((1, 2, 3), p): calib[c][(lvl, v)][0] += 1; calib[c][(lvl, v)][1] += int(okc)
frac = {c: [0, 0, 0] for c in CUTS}; ntr = {c: 0 for c in CUTS}; prox_rows = []
for x in cut_rows:
    p = proxies(items[x["id"]], tok.decode(pref_ids[(x["id"], x["j"], x["nominal"])])); x["proxy"] = p; ntr[x["nominal"]] += 1
    for i in range(3): frac[x["nominal"]][i] += int(p[i])
def qq(c, lvl, v):
    n, k = calib[c][(lvl, v)]; return {"correct": k, "n": n, "rate": round(k / n, 3) if n else None}
R["F_yield_proxy"] = {"definition": {"P1": "both gold components named in the thinking prefix", "P2": "P1 and a function expression equal (truth table) to the planted gate appears in the prefix",
                      "P3": "P2 and the gold ablation effect value appears as a number in the prefix (weak: prompt tables contain the same numbers)"},
                      "truncated_prefix_fraction_with_proxy": {str(c): {**{f"P{i+1}": round(frac[c][i] / ntr[c], 4) for i in range(3)}, "n_cuts": ntr[c]} for c in CUTS},
                      "calibration_on_finished_L3_traces_with_thinking>cut+40 (finished-correct rate per proxy value; selection-biased UPWARD)": {
                          str(c): {f"P{l}={v}": qq(c, l, v) for l in (1, 2, 3) for v in (True, False)} for c in CUTS}}
# per-trace item-level solvability for the "item_solvable" yield bound
R["F_yield_proxy"]["cuts_on_items_with_finished_correct_sibling"] = sum(1 for x in cut_rows if solv[x["id"]][0] > 0)

# ---------- G. mocked sampler -> frozen scorer -> groups / SFT rows ----------
rng = random.Random(0); mock = collections.Counter(); groups_A = []; groups_B = []; sft_rows = []
def ans_of(txt): return txt.split("<|content_text|>")[1].rsplit("<|end_message|>", 1)[0]
def assemble(prefix_text, ans): return "<|message_model|><|content_thinking|>" + prefix_text + "<|end_message|><|message_model|><|content_text|>" + ans + "<|end_message|>"
sub600 = random.Random(5).sample(cut_rows, min(600, len(cut_rows)))
for x in sub600:
    it = items[x["id"]]; prefix_text = tok.decode(pref_ids[(x["id"], x["j"], x["nominal"])]); gold = ans_of(gold_text(it)); wrong = ans_of(corrupt_text(it, "wrong_gate")); samples = []
    for k in range(K):
        a = gold if rng.random() < 0.5 else wrong
        c = PF.classify(it, {"text": assemble(prefix_text, a), "finished": True, "finish_reason": "stop"})
        mock["samples"] += 1; mock["ok"] += int(c["ok"]); mock["second_pass_flagged"] += int(bool(c["second_pass"])); mock["candidate"] += int(c["candidate"]); samples.append((a, c))
    assert all(c["ok"] == (a == gold) for a, c in samples), "frozen scorer disagrees with mock labels"
    pm = [{"role": "user", "content": it["prompt"]}]; comps = [[{"role": "assistant", "reasoning_content": prefix_text, "content": a}] for a, _ in samples]; rew = [1.0 if c["ok"] else 0.0 for _, c in samples]
    groups_A.append({"prompt": pm, "completions": comps, "rewards": rew, "reasoning_effort": "minimal", "_x": x})
    nat = tok.decode(trace_ids(tr_by[(x["id"], x["j"])])[1])
    groups_B.append({"prompt": pm, "completions": comps + [[{"role": "assistant", "reasoning_content": nat, "content": ""}]], "rewards": rew + [0.0], "reasoning_effort": "minimal", "_x": x})
    for a, c in samples:
        if c["candidate"]:
            sft_rows.append({"messages": pm + [{"role": "assistant", "content": a.strip(), "reasoning_content": prefix_text}], "reasoning_effort": "minimal", "seed": it["seed"], "id": it["id"], "stratum": it["stratum"], "forced_cut": x["cut"]}); break
sp = [bool(second_pass(items[x["id"]], tok.decode(pref_ids[(x["id"], x["j"], x["nominal"])])).get("second_pass")) for x in cut_rows]
R["G_mock"] = {"cuts_exercised": len(sub600), "mock_samples": mock["samples"], "scorer_agrees_with_mock_labels": True, "ok": mock["ok"], "second_pass_flagged": mock["second_pass_flagged"],
               "sft_candidate_rows_(first correct per cut)": len(sft_rows), "note": "mock correctness is a coin flip (p=0.5): these counts exercise the code path and say NOTHING about real yield",
               "prefix_second_pass_rate_over_all_kept_cuts_(the S1 SFT filter would reject these regardless of the answer)": round(sum(sp) / len(sp), 4),
               "prefix_second_pass_rate_by_nominal_cut": {str(c): round(sum(s for s, x in zip(sp, cut_rows) if x["nominal"] == c) / max(1, sum(1 for x in cut_rows if x["nominal"] == c)), 4) for c in CUTS}}
for x, s in zip(cut_rows, sp): x["prefix_second_pass"] = bool(s)

# ---------- H. Halo's own offline-GRPO tokenizer ----------
def halo_tokenize(groups, max_c, n=40, adv="quantile_norm"):
    sub = random.Random(1).sample(groups, n); batch = {"prompt": [], "completions": [], "rewards": []}
    for g in sub:
        pt, ct = render_prompt_completions(lambda m: render(m), g["prompt"], [("completions", c) for c in g["completions"]])
        batch["prompt"].append(pt); batch["completions"].append(ct); batch["rewards"].append(g["rewards"])
    return sub, tokenize_offline_grpo_rows(batch, list(range(len(sub))), processing_class=tok, max_prompt_length=2048, max_completion_length=max_c, advantage_method=adv,
                                           best_completion_emphasis=0.0, eos_token_ids=frozenset([EOS]), drop_degenerate_groups=True)
res = {}
for name, groups in (("A_four_forced", groups_A), ("B_four_forced_plus_natural_tail", groups_B)):
    for max_c in (1600, 2048):
        sub, out = halo_tokenize(groups, max_c); cl = [len(c) for c in out["completion_input_ids"]]; pl = [len(p) for p in out["prompt_input_ids"]]
        has_triple = sum(any(ci[i:i + 3] == END_TRIPLE for i in range(len(ci) - 2)) for ci in out["completion_input_ids"])
        res[f"{name}|max_completion_length={max_c}"] = {"rows": len(cl), "prompt_len(max)": max(pl), "prompt_rows_at_2048_(left-truncated)": sum(p >= 2048 for p in pl), "completion_len(min,median,max)": [min(cl), med(cl), max(cl)],
                                                       "rows_containing_end_triple": has_triple, "advantage(min,max)": [round(min(out["advantage"]), 3), round(max(out["advantage"]), 3)], "groups_kept_non_degenerate": len(set(out["group_id"]))}
same = tot = 0
for g in groups_B[:60]:
    pt, ct = render_prompt_completions(lambda m: render(m), g["prompt"], [("completions", c) for c in g["completions"]])
    ids = [enc(c) for c in ct]; k = 2 + g["_x"]["cut"]; tot += 1; same += all(i[:k] == ids[-1][:k] for i in ids[:-1])
res["forced_rows_share_first_(2+cut)_completion_tokens_with_natural_tail_row"] = f"{same}/{tot}"
okr = nchk = 0
for g in groups_A[:80]:
    pr = g["prompt"]; c = g["completions"][0]; x = g["_x"]; ids = enc(render(pr + c)); pid = enc(render(pr))
    exp = pid + [MM, CT] + pref_ids[(x["id"], x["j"], x["nominal"])] + END_TRIPLE + enc(c[0]["content"]) + [END, EOS]; nchk += 1; okr += ids == exp
res["template_render_equals_piecewise_ids_(prompt+[MM,CT]+prefix+END_TRIPLE+answer+[END,EOS])"] = f"{okr}/{nchk}"
assert okr == nchk
R["H_halo_tokenization"] = res

# ---------- I. artifacts ----------
json.dump({"cuts": [{k: v for k, v in x.items()} for x in cut_rows]}, open(OUT / "cuts_manifest.json", "w"))
with open(OUT / "example_rows.jsonl", "w") as f:
    for g in groups_B[:2]:
        f.write(json.dumps({"prompt_head": g["prompt"][0]["content"][:200], "n_completions": len(g["completions"]), "rewards": g["rewards"], "cut": g["_x"]["cut"],
                            "forced_completion_tail": g["completions"][0][0]["reasoning_content"][-200:] + " <END_TRIPLE> " + g["completions"][0][0]["content"]}) + "\n")
R["runtime_s"] = round(time.time() - t0, 1)
json.dump(R, open(OUT / "PREFLIGHT.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))

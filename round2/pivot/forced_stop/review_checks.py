#!/usr/bin/env python3
"""$0 CPU checks of the claims in /workspace/second-opinion/grpo_review.md against our code and data (read-only on the GRPO worker's files).
Run: /workspace/halo-pkg/venv312/bin/python forced_stop/review_checks.py   (needs halo, scipy, transformers; no GPU, no network)."""
import collections, json, math, os, sys, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo")); STG = Path("/workspace/halo-staging")
sys.path[:0] = [str(REPO), str(REPO / "round2/pivot/grpo")]
import numpy as np, torch
from transformers import AutoTokenizer
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.objective import offline_loss as OL
from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_prompt_completions
from halo.data.turn_markers import resolve_eos_token_ids
from scipy.stats import binom

TOK = AutoTokenizer.from_pretrained(str(STG / "round2/pivot/tok"))
G = REPO / "round2/pivot/grpo/data"
rows = [json.loads(l) for l in open(G / "grpo_offline_dataset.jsonl")]
meta = [json.loads(l) for l in open(G / "grpo_dataset_meta.jsonl")]
assert len(rows) == len(meta) == 311
OUT = {}

# ---- claim 1: truncated negatives lose their end tags (0/652 survive) ----
EOS = TOK.eos_token_id; END_MSG = TOK.convert_tokens_to_ids("<|end_message|>")
def render(msgs): return TOK.apply_chat_template(msgs, tokenize=False, reasoning_effort=0.1)
eos_ids = frozenset([EOS])
trunc_total = trunc_with_end = trunc_with_eos = 0; trunc_ct = []; fin_ct = []
by_trunc_len = collections.Counter(); end_pos = collections.Counter()
for r, m in zip(rows, meta):
    pt, ct = render_prompt_completions(render, r["prompt"], [("completions", c) for c in r["completions"]])
    pid, cids = tokenize_prompt_completions(pt, ct, TOK, max_prompt_length=2048, max_completion_length=2048, truncation_mode="keep_end", joint_boundary=False, eos_token_ids=eos_ids)
    for fin, ids in zip(m["finished"], cids):
        if not fin:
            trunc_total += 1; trunc_ct.append(len(ids)); trunc_with_end += END_MSG in ids[-4:]; end_pos.update([len(ids) - ids.index(END_MSG)] if END_MSG in ids else []); trunc_with_eos += EOS in ids
            by_trunc_len[len(ids)] += 1
        else: fin_ct.append(len(ids))
OUT["claim1_truncated_end_tags"] = {"truncated_rows": trunc_total, "rows_whose_last4_tokens_contain_end_message": trunc_with_end, "rows_with_eos": trunc_with_eos,
    "completion_len_hist(top)": by_trunc_len.most_common(4), "end_message_distance_from_row_end(tokens: rows)": sorted(end_pos.items()), "finished_rows": len(fin_ct), "finished_len_median": st.median(fin_ct)}

# ---- claims 3,4: dapo token mass in 1-of-4 groups, negative advantage on correct traces under quantile_norm ----
neg_on_correct = groups_multi_acc = one_of4 = 0; pos_mass = []; neg_mass = []; adv_examples = {}
for m in meta:
    rw = m["rewards"]; acc = m["accepted"]; n = m["n_tokens"]
    adv = compute_group_advantages(rw, "quantile_norm", 0.0)
    if sum(acc) >= 2:
        groups_multi_acc += 1
        neg_on_correct += any(a < 0 and ac for a, ac in zip(adv, acc))
    if sum(acc) == 1 and len(acc) == 4:
        one_of4 += 1
        pos_mass.append(sum(a * t for a, t, ac in zip(adv, n, acc) if ac)); neg_mass.append(-sum(a * t for a, t, ac in zip(adv, n, acc) if not ac))
strat_mass = {}
for strat in ("L3", "L1"):
    P_ = N_ = n_ = nn_ = 0
    for m in meta:
        if not m["stratum"].startswith(strat) or sum(m["accepted"]) != 1 or len(m["accepted"]) != 4: continue
        adv = compute_group_advantages(m["rewards"], "quantile_norm", 0.0); p_ = sum(a * t for a, t, ac in zip(adv, m["n_tokens"], m["accepted"]) if ac); q_ = -sum(a * t for a, t, ac in zip(adv, m["n_tokens"], m["accepted"]) if not ac)
        n_ += 1; P_ += p_; N_ += q_; nn_ += q_ > p_
    strat_mass[strat] = {"groups": n_, "pos_mean": round(P_ / n_), "neg_mean": round(N_ / n_), "neg_exceeds_pos": nn_}
OUT["claim3_dapo_1of4"] = {"by_stratum": strat_mass, "groups": one_of4, "pos_token_adv_mass_mean": round(st.mean(pos_mass)), "neg_token_adv_mass_mean": round(st.mean(neg_mass)),
    "neg_exceeds_pos_in_groups": sum(n > p for p, n in zip(pos_mass, neg_mass))}
OUT["claim4_quantile_norm_negative_on_correct"] = {"groups_total": len(meta), "groups_with_>=2_accepted": groups_multi_acc, "groups_where_an_accepted_row_has_negative_advantage": neg_on_correct,
    "example_rewards_[1.1,1.05,1.0,0]_advantages": [round(x, 3) for x in compute_group_advantages([1.1, 1.05, 1.0, 0.0], "quantile_norm", 0.0)]}

# ---- claim 2: prob_weighted shrinks the gradient on a rare token (autograd on real offline_token_objective) ----
def grad_scale(p_end, form, A=1.0):
    logits = torch.tensor([math.log(p_end), math.log(1 - p_end)], requires_grad=True)
    lp = torch.log_softmax(logits, 0)[0].reshape(1, 1)
    loss, _ = OL.offline_token_objective(lp, lp.detach(), torch.tensor([A]), policy_gradient_formulation=form)
    loss.sum().backward(); return float(logits.grad.abs().sum())
OUT["claim2_prob_weighted_grad_scale"] = {f"p={p}": {"prob_weighted": round(grad_scale(p, "prob_weighted"), 5), "reinforce": round(grad_scale(p, "reinforce"), 5)} for p in (0.5, 0.1, 0.01, 0.001)}

# ---- design check: shared tokens in a group cancel under zero-sum advantages (relevant to forced-stop groups) ----
def shared_token_net(form, clamp):
    adv = torch.tensor(compute_group_advantages([1.0, 1.0, 0.0, 0.0], "quantile_norm", 0.0)); lp0 = torch.tensor(-4.0 if clamp else -1.0, requires_grad=True)
    lp = lp0.expand(4, 1).clone(); lp.retain_grad()
    lpc = OL.clamp_negative_advantage_logps(lp, adv, -3.0) if clamp else lp
    pt, _ = OL.offline_token_objective(lpc, lp, adv, policy_gradient_formulation=form)
    mask = torch.ones(4, 1); num = OL.offline_loss_numerator(pt, mask, torch.full((4,), 4), loss_type="dapo"); num.backward(); return float(lp.grad.sum())
OUT["design_shared_token_net_gradient"] = {"adv": [round(a, 3) for a in compute_group_advantages([1.0, 1.0, 0.0, 0.0], "quantile_norm", 0.0)],
    "reinforce_no_clamp": shared_token_net("reinforce", False), "prob_weighted_no_clamp": shared_token_net("prob_weighted", False),
    "reinforce_logp_-4_with_min_log_prob_-3": shared_token_net("reinforce", True)}

# ---- design check: normalizer dilution of a short answer behind a long shared prefix (dapo vs grpo vs dr_grpo) ----
def per_answer_token_scale(loss_type, prefix, answer=60, max_len=2048, g=4):
    n = prefix + answer; counts = torch.full((g,), float(n)); gs = torch.full((g,), g)
    z = OL.offline_loss_normalizer(counts, gs, loss_type=loss_type, max_completion_length=max_len)
    # weight of ONE token of ONE row = (1/group_size)/divisor (times 1/row_len for 'grpo')
    w = (1.0 / g) / float(z) * (1.0 / n if loss_type == "grpo" else 1.0)
    return w
OUT["design_normalizer_per_token_weight"] = {lt: {f"prefix={p}": per_answer_token_scale(lt, p) for p in (0, 1000, 1400)} for lt in ("dapo", "grpo", "dr_grpo")}

# ---- claim 5: E0 power, exact ----
def pass_prob(p, n=30, k=16): return float(binom.sf(k - 1, n, p))
OUT["claim5_e0_power"] = {"P(finished>=16/30|true finish=11/30 (the base row))": round(pass_prob(11 / 30), 4), "P(>=16/30|true=16/30)": round(pass_prob(16 / 30), 4),
    "P(>=16/30|base 11/30 + 16pp = 0.5267)": round(pass_prob(11 / 30 + 0.16), 4), "P(>=16/30|base+15pp=0.5167)": round(pass_prob(11 / 30 + 0.15), 4),
    "P(>=16/30|true finish = 0.30 (S1 T=0.7 L3 mean))": round(pass_prob(0.30), 4)}

# ---- misc structural claims ----
n_rows = sum(len(r["completions"]) for r in rows); l3 = sum(1 for m in meta if m["stratum"].startswith("L3"))
OUT["claim_training_coverage"] = {"groups": len(rows), "rows": n_rows, "rows_seen_50steps_x_8": 400, "fraction_of_rows": round(400 / n_rows, 3), "L3_groups": l3, "L3_share_groups": round(l3 / len(rows), 3),
    "expected_L3_groups_worth_(400/4 groups x share)": round(100 * l3 / len(rows), 1),
    "sampler": "MultiGroupSampler shuffles ROW indices (group_sampler.py:26-40): a step's 8 rows come from different groups; advantages are precomputed per row so the group contrast is kept, but ~400 of 1,244 rows are seen, once each"}
(HERE / "out").mkdir(exist_ok=True); json.dump(OUT, open(HERE / "out/REVIEW_CHECKS.json", "w"), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str))

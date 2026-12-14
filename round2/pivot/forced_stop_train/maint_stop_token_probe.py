#!/usr/bin/env python3
"""CPU probe: the stop decision gets a nonzero gradient. Uses Halo's real pieces on one forced-stop group (variant P, prompt pre-rendered):
  tokenize_offline_grpo_rows (advantages), clamp_negative_advantage_logps + offline_token_objective (the loss), a tiny Inkling2Loop with the REAL Mini vocab and LoRA.
The loss is restricted to completion position 0 (the first completion token = <|end_message|> for forced rows, the next thinking token for the natural row).
Reports per row: reward, advantage, first token, logp; then d loss / d logits[pos 0, END] against the analytic value -sum(A_forced), for reinforce and prob_weighted, with and without the min_log_prob clamp, and the LoRA grad norm.
Usage: maint_stop_token_probe.py GROUPS.jsonl [--group-index N] [--prompt-tail 512] [--out out/STOP_TOKEN_GRAD.json]"""
import argparse, json, math, os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIV = HERE.parent; REPO = PIV.parent.parent
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
sys.path[:0] = [str(REPO), str(PIV / "modal"), str(PIV / "grpo"), str(REPO / "competition/interp_env"), str(HERE)]
import torch
from pivot_tiny_model import force_cpu_conv_reference, LORA_TARGETS
force_cpu_conv_reference()
END, MM, CTX, EOS = 200010, 200001, 200004, 200006


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("groups"); ap.add_argument("--group-index", type=int, default=None); ap.add_argument("--prompt-tail", type=int, default=512)
    ap.add_argument("--out", default=str(HERE / "out/STOP_TOKEN_GRAD.json")); ap.add_argument("--method", default="quantile_norm"); a = ap.parse_args()
    from transformers import AutoTokenizer
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
    from halo.trainers.grpo.objective.offline_loss import offline_token_objective, clamp_negative_advantage_logps
    from run_tiny_offline_grpo import build_tiny_model_dir
    import halo.data.pipeline.prompt_completion as PC
    from halo.models.introspection.context_window import is_bounded_length
    PC._close_completions = lambda ids, tok, eos, mx: ids if not is_bounded_length(mx) else [x[:mx] for x in ids]   # same as the wrapper's patch
    tokdir = Path(os.environ.get("PIVOT_TOKDIR") or STG / "round2/pivot/tok"); tok = AutoTokenizer.from_pretrained(str(tokdir))
    rows = [json.loads(l) for l in open(a.groups)]
    # choose a group with >=1 correct and >=1 wrong forced row if possible (shows the clamp), else the first non-degenerate one
    def mix(r): f = r["rewards"][:-1]; return 0 < sum(f) < len(f)
    cand = [i for i, r in enumerate(rows) if mix(r)] or [i for i, r in enumerate(rows) if max(r["rewards"]) > min(r["rewards"])]
    gi = a.group_index if a.group_index is not None else cand[0]; g = rows[gi]
    batch = {"prompt": [g["prompt"]], "completions": [g["completions"]], "rewards": [g["rewards"]]}
    t = tokenize_offline_grpo_rows(batch, [0], processing_class=tok, max_prompt_length=3840, max_completion_length=64, advantage_method=a.method, best_completion_emphasis=0.0, eos_token_ids=frozenset([EOS]), drop_degenerate_groups=True)
    P = [p[-a.prompt_tail:] for p in t["prompt_input_ids"]]; C = t["completion_input_ids"]; A = torch.tensor(t["advantage"], dtype=torch.float32)
    forced = [c[:3] == [END, MM, CTX] for c in C]
    work = Path(tempfile.mkdtemp(prefix="stopgrad_")); mdir = build_tiny_model_dir(work / "m", tokdir)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    base = Inkling2LoopForCausalLM.from_pretrained(str(mdir), dtype=torch.float32)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0))
    # make LoRA B nonzero so the LoRA path carries gradient to A as well
    for n, p in model.named_parameters():
        if "lora_B" in n: torch.nn.init.normal_(p, std=0.02)
    res = {"group_index": gi, "rewards": g["rewards"], "advantages": [round(float(x), 6) for x in A], "row_kinds": ["forced" if f else "natural" for f in forced],
           "first_tokens": [c[0] for c in C], "prompt_tokens_used_in_probe": [len(p) for p in P], "sum_A_forced": round(float(A[torch.tensor(forced)].sum()), 6), "A_natural": [round(float(x), 6) for x, f in zip(A, forced) if not f],
           "sum_A_forced_positive_only": round(float(A[torch.tensor(forced)].clamp(min=0).sum()), 6), "note": "probe left-truncates each prompt to the last %d tokens (CPU speed); the loss is on completion position 0 only" % a.prompt_tail}
    from halo.trainers.grpo.objective.advantages import compute_group_advantages
    nf = sum(forced); res["pattern_table_sum_A_forced"] = {}
    for kc in range(1, nf + 1):
        rw = [1.0] * kc + [0.0] * (nf - kc) + [0.0]; ad = compute_group_advantages(rw, a.method, 0.0); res["pattern_table_sum_A_forced"][f"{kc}_of_{nf}_forced_correct, natural=0"] = round(float(sum(ad[:nf])), 6); res.setdefault("pattern_table_A_natural", {})[f"{kc}_of_{nf}"] = round(float(ad[-1]), 6)
    res["sum_A_all(quantile_norm is not zero-sum)"] = round(float(A.sum()), 6)
    out = {}
    for pg in ("reinforce", "prob_weighted"):
        for minlp in (None, -3.0):
            model.zero_grad(); logits_list = []; loss = 0.0
            for p, c, adv in zip(P, C, A):
                ids = torch.tensor([p + c[:1]]); lg = model(input_ids=ids).logits[0, len(p) - 1].float(); lg.retain_grad(); logits_list.append(lg)
                logp = torch.log_softmax(lg, -1)[c[0]].reshape(1, 1)
                clamped = clamp_negative_advantage_logps(logp, adv.reshape(1), minlp)
                pt, _ = offline_token_objective(clamped, logp, adv.reshape(1), policy_gradient_formulation=pg)
                loss = loss + pt.sum() / len(C)           # 1/group_size weighting as in offline_loss_numerator
            loss.backward()
            g_end = sum(float(l.grad[END]) for l in logits_list)   # per-row grads on the END logit, summed over the group's rows
            lora = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for n, p in model.named_parameters() if p.grad is not None and "lora" in n))
            with torch.no_grad(): pend = [float(torch.softmax(l.detach(), -1)[END]) for l in logits_list]
            out[f"{pg}|min_log_prob={minlp}"] = {"loss": round(float(loss), 6), "grad_on_END_logit_sum_over_rows": g_end, "analytic_unclamped = -(sum_A_forced - pi_END*sum_A_all)/n_rows": -(res["sum_A_forced"] - (sum(pend) / len(pend)) * float(A.sum())) / len(C),
                                                    "analytic_clamped_all_negative_forced_rows = -(sum of positive forced A)/n_rows (natural row term is O(pi))": -res["sum_A_forced_positive_only"] / len(C), "mean_pi_END": sum(pend) / len(pend), "lora_grad_norm": lora}
    res["results"] = out
    r0 = out["reinforce|min_log_prob=None"]; res["checks"] = {"A_on_stop_token_nonzero": abs(res["sum_A_forced"]) > 1e-6, "stop_token_push_positive_in_all_k_correct_patterns": all(v > 0 for v in res["pattern_table_sum_A_forced"].values()),
        "reinforce_grad_matches_analytic": abs(r0["grad_on_END_logit_sum_over_rows"] - r0["analytic_unclamped = -(sum_A_forced - pi_END*sum_A_all)/n_rows"]) < 1e-6, "lora_grad_nonzero": r0["lora_grad_norm"] > 0,
        "prob_weighted_over_reinforce_ratio": abs(out["prob_weighted|min_log_prob=None"]["grad_on_END_logit_sum_over_rows"]) / max(1e-30, abs(r0["grad_on_END_logit_sum_over_rows"]))}
    Path(a.out).parent.mkdir(exist_ok=True, parents=True); json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))
    sys.exit(0 if all(v for k, v in res["checks"].items() if k != "prob_weighted_over_reinforce_ratio") else 1)


if __name__ == "__main__":
    main()

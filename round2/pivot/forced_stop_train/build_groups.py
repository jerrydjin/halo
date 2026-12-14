#!/usr/bin/env python3
"""Variant-P forced-stop GRPO groups from the finished pilot ($0, CPU, no network). One group per (trace, cut) = ONE dataset row:
    {"prompt": str, "completions": [str] * n, "rewards": [float] * n, "meta": {...}}   (pre-rendered strings; no chat template later)
prompt            = decode(rendered user turn) + "<|message_model|><|content_thinking|>" + prefix_text      (prefix = body_ids[:cut])
forced completion = "<|end_message|><|message_model|><|content_text|>" + answer + "<|end_message|><|content_model_end_sampling|>"
                    one per pilot sample that FINISHED (finish_reason 'stop'); 'length' samples (answer-channel overrun, no terminator) are dropped and counted
natural contrast  = decode(the next --tail-tokens S1 thinking tokens after the cut); no special token, re-tokenizes identically, never a terminator.

REWARDS. forced row = 1.0 if the frozen S1 scorer says ok else 0.0 (optional --length-bonus w <= 0.05: 1 + w*b for correct rows, b = in-group
shorter-is-better in [0,1], 0.5 for a single correct row or ties; default off). NATURAL row = --natural-reward (default 0.0). Why 0: every pilot trace
was truncated at the 2,048 cap in S1, so under the E0/screen budget continuing to think scores 0 in every case. Forced-wrong also scores 0, so a group is
non-degenerate iff >= 1 forced answer is correct (--min-correct). Under a zero-sum advantage method (z_norm) the advantage mass on the FIRST completion
token, which is <|end_message|> for every forced row and the next thinking token for the natural row, is  sum_forced A_i = -A_natural > 0  whenever any
forced answer is correct. quantile_norm (the configs' method) is rank based and NOT zero-sum under ties; advantage_probe() reports both the identity and
the quantity that matters for any method, the reinforce gradient on the <|end_message|> logit at the cut: S_f*(1-pi_end) - A_natural*pi_end, positive
whenever S_f > 0 and A_natural <= 0.  --reward-mode frac is kept for symmetry and leaves rewards binary.
HARD leak guard: every seed in [300000, 400000) and outside 20000..20099, 7700..7735, 400000..400119 (exit 3 otherwise)."""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as F  # noqa: E402

MAX_LENGTH_BONUS = 0.05
DEFAULT_TAIL = 64


# ---------------------------------------------------------------- scoring
def frozen_score_fn():
    """The frozen S1 scorer, same call as pilot_analyze.py. Needs the staging tree (HALO_STAGING, default /workspace/halo-staging)."""
    stg = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
    for p in (F.PIVOT, stg / "round2/pivot", stg / "interp", stg / "scripts", stg / "ladder", stg / "round2", F.REPO / "competition/interp_env", F.REPO):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import pivot_filter as PF
    import pivot_items as PI
    items = {}

    def score(trace, prefix_text, sample):
        key = (trace["seed"], trace["stratum"])
        if key not in items:
            items[key] = PI.build_item(trace["seed"], trace["stratum"])
        rec = {"text": F.HEADER + prefix_text + F.END_TRIPLE_TEXT + sample["text"], "finished": sample["finished"], "finish_reason": sample["finish_reason"]}
        c = PF.classify(items[key], rec)
        return {"ok": bool(c["ok"]), "candidate": c.get("candidate"), "reason": c.get("reason")}
    return score


def scored_lookup(rows):
    out = {}
    for r in rows:
        out[(r["tid"], int(r["nominal"]), int(r["k"]))] = r
    return out


# ---------------------------------------------------------------- S1 natural continuation
def s1_body_ids(tok, rec):
    ids = F.enc(tok, rec["text"])
    assert ids[:2] == F.HEADER_IDS, f"S1 record {rec['id']}|{rec['j']} does not start with the thinking header: {ids[:2]}"
    body = ids[2:]
    if F.END in body:
        body = body[:body.index(F.END)]
    return body


def length_bonus_rewards(correct, lengths, w):
    acc = [n for c, n in zip(correct, lengths) if c]
    lo, hi = (min(acc), max(acc)) if acc else (0, 0)
    out = []
    for c, n in zip(correct, lengths):
        if not c:
            out.append(0.0)
        else:
            b = 0.5 if (len(acc) < 2 or hi == lo) else (hi - n) / (hi - lo)
            out.append(round(1.0 + w * b, 6))
    return out


# ---------------------------------------------------------------- builder
def build_groups(traces, samples, s1_records, tok, *, score_fn=None, scored=None, cuts=None, tiers=None, tail_tokens=DEFAULT_TAIL,
                 natural_reward=0.0, wrong_reward=0.0, reward_mode="binary", length_bonus=0.0, min_correct=1, max_groups_per_trace=None, seed=0,
                 max_prompt_length=3712, max_completion_length=64):
    """-> (rows, report). Raises AssertionError on any broken invariant (leak guard, round trips, template-exact forced rows)."""
    assert reward_mode in ("binary", "frac"), reward_mode
    assert 0.0 <= length_bonus <= MAX_LENGTH_BONUS, f"--length-bonus must be in [0, {MAX_LENGTH_BONUS}]"
    assert tail_tokens <= max_completion_length, "the natural tail would be truncated by max_completion_length"
    assert (score_fn is None) != (scored is None), "give exactly one of score_fn / scored"
    rng = random.Random(seed)
    by_cut = collections.defaultdict(list)
    for s in samples:
        by_cut[(s["tid"], int(s["nominal"]))].append(s)
    s1 = {f'{r["id"]}|{r["j"]}': r for r in s1_records}
    cuts = set(int(c) for c in cuts) if cuts else None
    tiers = set(tiers) if tiers else None

    cell = collections.defaultdict(collections.Counter)   # (tier, nominal) -> counters
    rows = []
    n_traces = 0
    for t in traces:
        F.check_seed(t["seed"])
        if tiers and t["stratum"] not in tiers:
            continue
        n_traces += 1
        rec = s1.get(t["tid"])
        assert rec is not None, f"no S1 record for trace {t['tid']}"
        assert int(rec["seed"]) == int(t["seed"]) and rec["stratum"] == t["stratum"], f"S1 record mismatch for {t['tid']}"
        assert rec.get("finish_reason") == "length", f"S1 record {t['tid']} is not a truncated trace"
        body = s1_body_ids(tok, rec); bids = list(t["body_ids"])
        m = min(len(body), len(bids))
        assert body[:m] == bids[:m], f"S1 body and pilot body_ids disagree for {t['tid']}"
        prompt_ids = list(t["prompt_ids"])
        assert prompt_ids[-1] == F.END, f"prompt_ids of {t['tid']} do not end at the user's <|end_message|>"
        prompt_head = F.dec(tok, prompt_ids)
        assert F.enc(tok, prompt_head) == prompt_ids, f"rendered prompt of {t['tid']} does not re-encode to prompt_ids"
        trace_rows = []
        for c in t["cuts"]:
            nominal, cut = int(c["nominal"]), int(c["cut"]); C = cell[(t["stratum"], nominal)]
            if cuts and nominal not in cuts:
                continue
            C["trace_cuts"] += 1
            pre = bids[:cut]
            assert len(pre) == cut and not any(F.is_special(i, tok) for i in pre), f"prefix of {t['tid']}@{cut} is short or holds a special token"
            prefix_text = F.dec(tok, pre)
            assert F.enc(tok, prefix_text) == pre, f"prefix of {t['tid']}@{cut} does not round-trip"
            prompt = prompt_head + F.HEADER + prefix_text
            p_ids = F.enc(tok, prompt)
            assert p_ids == prompt_ids + F.HEADER_IDS + pre, f"pre-rendered prompt of {t['tid']}@{cut} does not tokenize piecewise"
            assert len(p_ids) <= max_prompt_length, f"prompt {t['tid']}@{cut} has {len(p_ids)} tokens > max_prompt_length {max_prompt_length} (would be left-truncated)"
            # ---- natural contrast tail
            tail = body[cut:cut + tail_tokens]
            if len(tail) < tail_tokens:
                C["skip_tail_short"] += 1; continue
            if any(F.is_special(i, tok) for i in tail):
                C["skip_tail_special"] += 1; continue
            tail_text = F.dec(tok, tail)
            if F.enc(tok, tail_text) != tail:
                C["skip_tail_roundtrip"] += 1; continue
            # ---- forced rows
            ss = sorted(by_cut.get((t["tid"], nominal), []), key=lambda s: int(s["k"]))
            forced, correct, flen, ks = [], [], [], []
            for s in ss:
                assert int(s["cut"]) == cut, f"sample cut {s['cut']} != trace cut {cut} for {t['tid']}@{nominal}"
                C["forced_sampled"] += 1
                if s["finish_reason"] != "stop" or not s.get("finished", True):
                    C["forced_dropped_length"] += 1; continue
                text = s["text"]
                assert text.endswith(F.END_TEXT), f"finished sample {t['tid']}@{nominal} k={s['k']} does not end with <|end_message|>"
                comp = F.END_TRIPLE_TEXT + text[:-len(F.END_TEXT)] + F.CLOSE_TEXT
                ids = F.enc(tok, comp)
                assert ids[:3] == F.END_TRIPLE and ids[-2:] == F.CLOSE_IDS, f"forced row {t['tid']}@{nominal} k={s['k']} is not template-exact: {ids[:3]}..{ids[-2:]}"
                if len(ids) > max_completion_length:
                    C["forced_dropped_too_long"] += 1; continue
                if scored is not None:
                    hit = scored.get((t["tid"], nominal, int(s["k"])))
                    assert hit is not None, f"scored_samples has no row for {t['tid']}@{nominal} k={s['k']}"
                    ok = bool(hit["ok"])
                else:
                    ok = bool(score_fn(t, prefix_text, s)["ok"])
                C["forced_finished"] += 1; C["forced_correct"] += ok
                forced.append(comp); correct.append(ok); flen.append(len(ids)); ks.append(int(s["k"]))
            if not forced:
                C["skip_no_finished_forced"] += 1; continue
            n_correct = sum(correct)
            if n_correct < min_correct:
                C["skip_degenerate_lt_min_correct"] += 1; continue
            rw = length_bonus_rewards(correct, flen, length_bonus) if length_bonus > 0 else [1.0 if ok else float(wrong_reward) for ok in correct]
            rewards = rw + [float(natural_reward)]
            if max(rewards) == min(rewards):
                C["skip_all_equal_rewards"] += 1; continue
            C["groups_built"] += 1; C["groups_all_forced_correct"] += n_correct == len(forced)
            trace_rows.append({"prompt": prompt, "completions": forced + [tail_text], "rewards": rewards,
                               "meta": {"source": "forced_stop", "tid": t["tid"], "id": t["id"], "seed": int(t["seed"]), "stratum": t["stratum"],
                                        "nominal": nominal, "cut": cut, "n_forced": len(forced), "n_correct": n_correct,
                                        "n_dropped_len": sum(1 for s in ss if s["finish_reason"] != "stop" or not s.get("finished", True)),
                                        "prefix_tokens": cut, "prompt_tokens": len(p_ids), "natural_tail_tokens": len(tail),
                                        "forced_completion_tokens": flen, "forced_k": ks, "group": -1}})
        if max_groups_per_trace and len(trace_rows) > max_groups_per_trace:
            keep = sorted(rng.sample(range(len(trace_rows)), max_groups_per_trace))
            for i, r in enumerate(trace_rows):
                if i not in keep:
                    C = cell[(r["meta"]["stratum"], r["meta"]["nominal"])]; m = r["meta"]
                    C["dropped_max_groups_per_trace"] += 1; C["groups_built"] -= 1
                    C["groups_all_forced_correct"] -= m["n_correct"] == m["n_forced"]
            trace_rows = [trace_rows[i] for i in keep]
        rows += trace_rows
    for i, r in enumerate(rows):
        r["meta"]["group"] = i
    return rows, make_report(rows, cell, n_traces, dict(tail_tokens=tail_tokens, natural_reward=natural_reward, wrong_reward=wrong_reward, reward_mode=reward_mode,
                                                        length_bonus=length_bonus, min_correct=min_correct, max_groups_per_trace=max_groups_per_trace,
                                                        seed=seed, max_prompt_length=max_prompt_length, max_completion_length=max_completion_length,
                                                        cuts=sorted(cuts) if cuts else "all", tiers=sorted(tiers) if tiers else "all"))


def make_report(rows, cell, n_traces, opts):
    per = {}
    for (tier, nominal), C in sorted(cell.items()):
        d = dict(C); d["rescue_rate(correct/finished)"] = round(C["forced_correct"] / C["forced_finished"], 4) if C["forced_finished"] else None
        per[f"{tier}@{nominal}"] = d
    tot = collections.Counter()
    for C in cell.values():
        tot.update(C)
    ptok = [r["meta"]["prompt_tokens"] for r in rows]
    ftok = [x for r in rows for x in r["meta"]["forced_completion_tokens"]]
    ntok = [r["meta"]["natural_tail_tokens"] for r in rows]
    nc = [r["meta"]["n_correct"] for r in rows]
    adv = [advantage_probe(r, "quantile_norm")["stop_token_mass"] for r in rows[:200]]
    return {
        "options": opts, "n_traces_considered": n_traces, "n_groups": len(rows), "n_rows": sum(len(r["completions"]) for r in rows),
        "totals": dict(tot), "rescue_rate_overall": round(tot["forced_correct"] / tot["forced_finished"], 4) if tot["forced_finished"] else None,
        "per_tier_cut": per, "mean_n_correct": round(sum(nc) / len(nc), 3) if nc else None,
        "groups_all_forced_correct": sum(1 for r in rows if r["meta"]["n_correct"] == r["meta"]["n_forced"]),
        "prompt_tokens": F.mmm(ptok), "completion_tokens": {"forced": F.mmm(ftok), "natural": F.mmm(ntok)},
        "max_prompt_length_ok": (max(ptok) <= opts["max_prompt_length"]) if ptok else None,
        "seeds": {"n": len({r["meta"]["seed"] for r in rows}), "min": min((r["meta"]["seed"] for r in rows), default=None), "max": max((r["meta"]["seed"] for r in rows), default=None),
                  "leak_guard": f"all in [{F.SEED_RANGE[0]}, {F.SEED_RANGE[1]}) and none in {F.RESERVED_SEED_RANGES} (asserted)"},
        "quantile_norm_stop_token_mass(first 200 groups)": F.mmm(round(a, 4) for a in adv),
        "natural_reward_justification": ("every pilot trace was truncated at the 2,048 cap in S1, so under the E0/screen budget continuing to think scores 0 "
                                         "in every case; forced-wrong is also 0, so a group is non-degenerate iff >= 1 forced answer is correct. Under z_norm "
                                         "advantages sum to zero in a group, so sum_forced A = -A_natural > 0 on the first completion token (<|end_message|> vs "
                                         "the next thinking token). quantile_norm is not zero-sum under ties, see advantage_probe."),
        "reward_mode_note": "frac leaves rewards binary (kept for symmetry); no other mode exists",
    }


# ---------------------------------------------------------------- advantage probe
def advantage_probe(group_row, advantage_method="quantile_norm", pi_end=0.01, min_log_prob=-3.0):
    """Per-row advantages from Halo's compute_group_advantages(rewards, method, 0.0) (local twin when halo/torch is absent) and the stop-token push.
    Forced rows are the completions that start with the end-of-thinking triple; the rest are natural rows.
    Returns: advantages, forced_index, natural_A (sum over natural rows), stop_token_mass = sum_forced A_i, group_sum,
    end_logit_push(pi_end) = d(-L)/dz_end under reinforce at the cut position = S_f*(1-pi_end) - A_nat*pi_end,
    stop_token_mass_after_clamp_if_all_clamped = sum of POSITIVE forced advantages: with min_log_prob the negative-advantage forced rows give no gradient
    once logp(<|end_message|>) < min_log_prob, so only the correct rows push the stop token up."""
    rewards = list(group_row["rewards"]); comps = list(group_row["completions"])
    assert len(rewards) == len(comps)
    adv, impl = F.group_advantages(rewards, advantage_method)
    forced = [i for i, c in enumerate(comps) if c.startswith(F.END_TRIPLE_TEXT)]
    nat = [i for i in range(len(comps)) if i not in forced]
    s_f = sum(adv[i] for i in forced); a_n = sum(adv[i] for i in nat)
    return {"method": advantage_method, "impl": impl, "rewards": rewards, "advantages": adv, "forced_index": forced, "natural_index": nat,
            "stop_token_mass": s_f, "natural_A": a_n, "group_sum": s_f + a_n, "zero_sum": abs(s_f + a_n) < 1e-9,
            "pi_end": pi_end, "end_logit_push": s_f * (1 - pi_end) - a_n * pi_end, "min_log_prob": min_log_prob,
            "stop_token_mass_after_clamp_if_all_clamped": sum(adv[i] for i in forced if adv[i] > 0)}


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot-dir", default=str(HERE / "fixtures"), help="holds pilot_data.json, samples.jsonl, optional scored_samples.jsonl")
    ap.add_argument("--s1", default=None, help="S1 records file (default <pilot-dir>/s1_records.jsonl)")
    ap.add_argument("--scored", default=None, help="precomputed scored_samples.jsonl {tid,nominal,k,ok}; default <pilot-dir>/scored_samples.jsonl if present, else the frozen scorer")
    ap.add_argument("--tokdir", default=os.environ.get("PIVOT_TOKDIR"))
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--cuts", default="1600,1800", help="comma list of nominal cuts (default 1600,1800: cuts <= 1400 mostly lack the answer in the prefix, FORCED_STOP_PILOT_REPORT.md; pass 'all' for every cut)")
    ap.add_argument("--tiers", default=None, help="comma list, e.g. L3-full,L3-mid,L3-mini (default all)")
    ap.add_argument("--tail-tokens", type=int, default=DEFAULT_TAIL)
    ap.add_argument("--natural-reward", type=float, default=0.0)
    ap.add_argument("--wrong-reward", type=float, default=0.0, help="reward of a WRONG forced answer (default 0.0 = tied with the natural contrast tail; < natural-reward ranks it below the tail: stronger correct-when-finished guard)")
    ap.add_argument("--reward-mode", choices=("binary", "frac"), default="binary")
    ap.add_argument("--length-bonus", type=float, default=0.0)
    ap.add_argument("--min-correct", type=int, default=1)
    ap.add_argument("--max-groups-per-trace", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-prompt-length", type=int, default=3712)
    ap.add_argument("--max-completion-length", type=int, default=64)
    a = ap.parse_args(argv)
    pdir = Path(a.pilot_dir)
    # the real pilot keeps pilot_data.json in <pilot>/data and samples/scored_samples in <pilot>/out: accept the pilot root, its out/ dir, or one flat dir
    def find(name, *cands):
        for c in cands:
            if (c / name).is_file(): return c / name
        raise FileNotFoundError(f"{name} not found under {[str(c) for c in cands]}")
    D = json.load(open(find("pilot_data.json", pdir, pdir / "data", pdir.parent / "data")))
    samples_p = find("samples.jsonl", pdir, pdir / "out")
    samples = F.read_jsonl(samples_p)
    if a.scored is None and not (pdir / "scored_samples.jsonl").is_file() and (samples_p.parent / "scored_samples.jsonl").is_file():
        a.scored = str(samples_p.parent / "scored_samples.jsonl")
    s1 = F.read_jsonl(a.s1 or pdir / "s1_records.jsonl")
    scored_path = Path(a.scored) if a.scored else (pdir / "scored_samples.jsonl")
    scored = scored_lookup(F.read_jsonl(scored_path)) if scored_path.is_file() else None
    try:
        F.check_seeds(t["seed"] for t in D["traces"])
    except AssertionError as e:
        print(str(e), file=sys.stderr); return 3
    tok = F.load_tokenizer(a.tokdir); F.assert_special_ids(tok)
    try:
        rows, rep = build_groups(D["traces"], samples, s1, tok, score_fn=None if scored else frozen_score_fn(), scored=scored,
                                 cuts=None if a.cuts in (None, "", "all") else [int(x) for x in a.cuts.split(",")], tiers=a.tiers.split(",") if a.tiers else None,
                                 tail_tokens=a.tail_tokens, natural_reward=a.natural_reward, wrong_reward=a.wrong_reward, reward_mode=a.reward_mode, length_bonus=a.length_bonus,
                                 min_correct=a.min_correct, max_groups_per_trace=a.max_groups_per_trace, seed=a.seed,
                                 max_prompt_length=a.max_prompt_length, max_completion_length=a.max_completion_length)
    except AssertionError as e:
        print("BUILD FAILED: " + str(e), file=sys.stderr); return 3 if "LEAK GUARD" in str(e) else 2
    if not rows:
        print("BUILD FAILED: no groups", file=sys.stderr); return 2
    out = Path(a.out); F.write_jsonl(out / "groups.jsonl", rows)
    rep["scoring"] = f"precomputed {scored_path}" if scored else "frozen scorer pivot_filter.classify (staging tree)"
    rep["inputs"] = {"pilot_dir": str(pdir), "s1": str(a.s1 or pdir / "s1_records.jsonl"), "pilot_meta": D.get("meta")}
    rep["groups_sha256"] = F.sha256_file(out / "groups.jsonl")
    (out / "groups_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("n_groups", "n_rows", "rescue_rate_overall", "mean_n_correct", "groups_all_forced_correct", "prompt_tokens", "groups_sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

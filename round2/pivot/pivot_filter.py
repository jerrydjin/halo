#!/usr/bin/env python3
"""Pivot acceptance filter + SFT-row builder + yield/length report.  Pure text, CPU only, no model, no network.

ACCEPTANCE (frozen in the preregistration; no second pass over the data, no hand-picking, no re-scoring with other rules):
  a sample is a CANDIDATE iff  finish_reason == 'stop' (EOS reached)  AND  the answer channel is non-empty  AND  the frozen ladder
  scorer (ladder/ladder_score.py score_text, real scorer for L3) says ok  AND  NOT second_pass (ladder/second_pass.py, frozen
  sha in LADDER2048_PREREG; L2 is N/A = never a second pass).
  Per item, ACCEPTED = the candidate with the fewest completion tokens (ties: lowest j).  Items with no candidate yield nothing.
  Counting toward the 300: informative strata count fully; L2 counts at most 60 (the first 60 by seed) so L2 cannot fill the quota.
  FULL (multi-turn) trajectory: candidate iff the real scorer says success, EVERY turn finished, and r2_second_pass.second_pass(rec)
  is False; per target the candidate with fewest total completion tokens; counts as 1 toward the 300; SFT rows = one row per turn (R1 rows_from).
SFT row format = R1: messages [user prompt, assistant{content, reasoning_content}], reasoning_effort 'minimal' (=0.1), loss on completion only."""
import collections, hashlib, json, math, os, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ST, "interp"), os.path.join(ST, "ladder"), os.path.join(ST, "round2")]
from ladder_score import score_text, wilson
from second_pass import second_pass as ladder_second_pass
from iprotocol import split_resp

L2_CAP = 60
TARGET_ACCEPTED = 300
INFORMATIVE = ("L3-full", "L3-mid", "L3-mini", "L1-full")


def classify(item, rec):
    """-> dict(candidate bool, reason str, ok, finished, second_pass)."""
    fin = bool(rec.get("finished")) and rec.get("finish_reason", "stop") == "stop"
    th, ans, left = split_resp(rec.get("text", ""))
    out = {"finished": fin, "ok": False, "second_pass": None, "candidate": False, "reason": ""}
    if rec.get("finish_reason") == "error": out["reason"] = "request_error"; return out
    if not fin: out["reason"] = "not_finished"; return out
    if not ans.strip(): out["reason"] = "empty_answer"; return out
    s = score_text(item, rec["text"], True); out["ok"] = bool(s["ok"]); out["bucket"] = s["bucket"]
    if not s["ok"]: out["reason"] = "wrong:" + s["bucket"]; return out
    sp = ladder_second_pass(item, rec["text"]); out["second_pass"] = bool(sp.get("second_pass")) if sp.get("applies") else False
    if out["second_pass"]: out["reason"] = "second_pass"; return out
    out["candidate"] = True; out["reason"] = "accepted_candidate"; return out


def quant(xs, q):
    xs = sorted(xs); 
    if not xs: return None
    i = (len(xs) - 1) * q; lo, hi = int(math.floor(i)), int(math.ceil(i)); return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def dist(xs):
    if not xs: return {"n": 0}
    return {"n": len(xs), "min": min(xs), "p10": round(quant(xs, .1)), "median": round(quant(xs, .5)), "p90": round(quant(xs, .9)), "max": max(xs), "mean": round(statistics.mean(xs), 1)}


def row_from_sample(item, rec):
    th, ans, left = split_resp(rec["text"]); assert left and th.strip() and ans.strip()
    return {"messages": [{"role": "user", "content": item["prompt"]},
                         {"role": "assistant", "content": ans.strip(), "reasoning_content": th.strip()}],
            "reasoning_effort": "minimal", "seed": item["seed"], "id": item["id"], "stratum": item["stratum"], "n_tokens": rec["n_tokens"]}


def rows_from_full(rec):
    """Copy of sft/build_round1.py rows_from (per-turn rows, eval-identical history)."""
    rows, msgs = [], rec["msgs"]; hist = [msgs[0]]
    for j, t in enumerate(rec["turns"]):
        th, ans, left = split_resp(t["text"]); assert left and th.strip() and ans.strip()
        nxt = msgs[2 * j + 2]["content"] if 2 * j + 2 < len(msgs) else ""
        if "ERROR:" not in nxt:
            rows.append({"messages": hist + [{"role": "assistant", "content": ans.strip(), "reasoning_content": th.strip()}],
                         "reasoning_effort": "minimal", "seed": rec["seed"], "turn": j, "id": rec["id"], "stratum": "FULL",
                         "recovery": "ERROR:" in hist[-1]["content"] if j else False})
        if 2 * j + 2 < len(msgs): hist = msgs[: 2 * j + 3]
    return rows


def classify_full(rec):
    from toy import make_target
    from scorer import score
    import r2_second_pass as r2
    t, g = make_target(rec["seed"]); s = score(t, g, rec)
    turns = rec.get("turns") or []
    allfin = bool(turns) and all(x["finished"] for x in turns)
    sp = r2.second_pass(rec); spb = bool(sp.get("second_pass")) if sp.get("applies") else False
    cand = s["bucket"] == "success" and allfin and not spb
    return {"candidate": cand, "bucket": s["bucket"], "all_finished": allfin, "second_pass": spb,
            "n_tokens": sum(x["n_tokens"] for x in turns)}


def filter_file(samples_path, items_by_id, outdir, k=4, full_path=None):
    os.makedirs(outdir, exist_ok=True)
    recs = [json.loads(l) for l in open(samples_path) if l.strip()]
    by_item = collections.defaultdict(list)
    for r in recs: by_item[r["id"]].append(r)
    per = collections.defaultdict(lambda: collections.Counter()); lens = collections.defaultdict(list); sel_lens = collections.defaultdict(list)
    cand_all = collections.defaultdict(list); hist = collections.defaultdict(collections.Counter); reasons = collections.defaultdict(collections.Counter)
    accepted, rows = [], []
    for iid, rs in sorted(by_item.items(), key=lambda kv: items_by_id[kv[0]]["seed"] if kv[0] in items_by_id else 0):
        it = items_by_id[iid]; st = it["stratum"]; cands = []
        for r in rs:
            c = classify(it, r); per[st]["samples"] += 1; per[st]["finished"] += c["finished"]; per[st]["correct_finished"] += c["finished"] and c["ok"]
            per[st]["second_pass"] += c["reason"] == "second_pass"; per[st]["candidate"] += c["candidate"]
            reasons[st][c["reason"]] += 1
            if c["candidate"]: cands.append(r); cand_all[st].append(r["n_tokens"])
        per[st]["items"] += 1; hist[st][len(cands)] += 1
        if cands:
            best = min(cands, key=lambda r: (r["n_tokens"], r["j"])); per[st]["items_accepted"] += 1
            accepted.append((it, best)); sel_lens[st].append(best["n_tokens"])
            if len(cands) > 1: per[st]["multi_cand_items"] += 1; lens[st].append((statistics.mean(r["n_tokens"] for r in cands), best["n_tokens"]))
    # L2 cap: first 60 by seed (accepted list is already seed-ordered)
    l2 = [a for a in accepted if a[0]["stratum"].startswith("L2")]; keep_l2 = {a[0]["id"] for a in l2[:L2_CAP]}
    final = [a for a in accepted if not a[0]["stratum"].startswith("L2") or a[0]["id"] in keep_l2]
    for it, r in final: rows.append(row_from_sample(it, r))
    full_acc = 0; full_rep = None
    if full_path and os.path.exists(full_path):
        fr = [json.loads(l) for l in open(full_path) if l.strip()]; g = collections.defaultdict(list)
        for r in fr: g[r["id"]].append(r)
        fc = {"targets": len(g), "trajectories": len(fr), "candidates": 0, "buckets": collections.Counter(), "second_pass": 0, "not_all_finished": 0}
        for iid, rs in g.items():
            cs = []
            for r in rs:
                c = classify_full(r); fc["buckets"][c["bucket"]] += 1; fc["second_pass"] += c["second_pass"] and c["bucket"] == "success"
                fc["not_all_finished"] += not c["all_finished"]
                if c["candidate"]: cs.append((c["n_tokens"], r["j"], r)); fc["candidates"] += 1
            if cs:
                _, _, best = min(cs, key=lambda x: (x[0], x[1])); full_acc += 1; rows += rows_from_full(best)
        fc["targets_accepted"] = full_acc; fc["buckets"] = dict(fc["buckets"]); full_rep = fc
    bs = {}
    for st, c in per.items():
        n = c["items"]; ns = c["samples"]
        bs[st] = {"items": n, "samples": ns, "finish_rate": round(c["finished"] / max(1, ns), 3), "correct_when_finished": [c["correct_finished"], c["finished"]],
                  "second_pass_among_correct": [c["second_pass"], c["correct_finished"]], "candidate_samples": c["candidate"],
                  "per_sample_accept_rate": round(c["candidate"] / max(1, ns), 4), "items_accepted": c["items_accepted"],
                  "per_item_yield": round(c["items_accepted"] / max(1, n), 4), "per_item_yield_wilson": [round(x, 3) for x in wilson(c["items_accepted"], n)],
                  "candidates_per_item_hist": {str(i): hist[st].get(i, 0) for i in range(k + 1)},
                  "candidate_len": dist(cand_all[st]), "selected_len": dist(sel_lens[st]),
                  "mean_len_gain_from_shortest_of_k": (round(statistics.mean(a - b for a, b in lens[st]), 1) if lens[st] else None),
                  "reasons": dict(reasons[st])}
    inf = [(it, r) for it, r in final if it["stratum"] in INFORMATIVE]; n_inf = len(inf); n_l2 = len(final) - n_inf
    inf_items = sum(per[s]["items"] for s in INFORMATIVE); inf_acc = sum(per[s]["items_accepted"] for s in INFORMATIVE)
    inf_samples = sum(per[s]["samples"] for s in INFORMATIVE); inf_cand = sum(per[s]["candidate"] for s in INFORMATIVE)
    tot = {"accepted_informative": n_inf, "accepted_l2_raw": len(l2), "accepted_l2_counted": min(len(l2), L2_CAP), "accepted_full_targets": full_acc,
           "accepted_total_counted": n_inf + min(len(l2), L2_CAP) + full_acc, "target": TARGET_ACCEPTED,
           "informative_item_yield": round(inf_acc / max(1, inf_items), 4), "informative_item_yield_wilson": [round(x, 3) for x in wilson(inf_acc, inf_items)],
           "informative_sample_accept_rate": round(inf_cand / max(1, inf_samples), 4),
           "informative_selected_len": dist([r["n_tokens"] for _, r in inf]),
           "stop_rule_300_met": n_inf + min(len(l2), L2_CAP) + full_acc >= TARGET_ACCEPTED,
           "sft_rows": len(rows), "rows_sha256": hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()}
    with open(os.path.join(outdir, "sft_pivot.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    with open(os.path.join(outdir, "accepted_index.json"), "w") as f:
        json.dump([{"id": it["id"], "stratum": it["stratum"], "seed": it["seed"], "j": r["j"], "n_tokens": r["n_tokens"], "req_seed": r["req_seed"]} for it, r in final], f)
    rep = {"by_stratum": bs, "totals": tot, "full": full_rep}
    json.dump(rep, open(os.path.join(outdir, "YIELD_REPORT.json"), "w"), indent=1)
    return rep


def contamination_check(sft_path):
    """No SFT user prompt may equal any eval/ladder prompt, and no SFT seed may be a project eval seed."""
    import pivot_seeds as ps
    prompts = set()
    for it in json.load(open(os.path.join(ST, "ladder", "items.json"))): prompts.add(hashlib.sha256(it["prompt"].encode()).hexdigest())
    from toy import make_target
    from iprotocol import first_prompt
    for s in list(ps.FROZEN) + list(ps.HELDOUT): prompts.add(hashlib.sha256(first_prompt(make_target(s)[0], 24, 4).encode()).hexdigest())
    bad_p = bad_s = 0; evals = set(ps.FROZEN) | set(ps.HELDOUT)
    for l in open(sft_path):
        r = json.loads(l); bad_p += hashlib.sha256(r["messages"][0]["content"].encode()).hexdigest() in prompts; bad_s += r["seed"] in evals
    return {"prompt_collisions": bad_p, "eval_seed_collisions": bad_s}


def projection(y_item_inf, mean_tokens_per_row, R, k=4, need_inf=240, inf_share=0.9, rate=0.001414, overhead_s=325.0, l2_tokens=0.0):
    """Sampling-cost projection from a MEASURED item yield, mean tokens/row and decode throughput R (tok/s)."""
    items = need_inf / max(1e-9, y_item_inf) / inf_share      # items incl. the 10% L2 share
    toks = items * k * mean_tokens_per_row
    secs = toks / R + overhead_s
    return {"items": round(items), "rows": round(items * k), "tokens": round(toks), "seconds": round(secs), "cost_usd": round(secs * rate, 2)}


def md_report(rep):
    L = ["| stratum | items | samples | finish | correct∧finished | 2nd-pass among correct | per-sample accept | items accepted (yield) | cand/item hist 0..4 | selected len median (p10-p90) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for st, b in sorted(rep["by_stratum"].items()):
        sl = b["selected_len"]
        L.append(f"| {st} | {b['items']} | {b['samples']} | {b['finish_rate']:.1%} | {b['correct_when_finished'][0]}/{b['correct_when_finished'][1]} | {b['second_pass_among_correct'][0]}/{b['second_pass_among_correct'][1]} | "
                 f"{b['per_sample_accept_rate']:.1%} | {b['items_accepted']}/{b['items']} = {b['per_item_yield']:.1%} | {list(b['candidates_per_item_hist'].values())} | "
                 f"{sl.get('median', '-')} ({sl.get('p10', '-')}-{sl.get('p90', '-')}) |")
    t = rep["totals"]
    L += ["", f"Counted accepted: informative {t['accepted_informative']} + L2 {t['accepted_l2_counted']} (raw {t['accepted_l2_raw']}, cap {L2_CAP}) + FULL {t['accepted_full_targets']} = **{t['accepted_total_counted']}** vs target {t['target']} -> stop rule 1 {'MET' if t['stop_rule_300_met'] else 'NOT MET'}",
          f"Informative item yield {t['informative_item_yield']:.1%} (Wilson {t['informative_item_yield_wilson']}); informative selected length {t['informative_selected_len']}"]
    return "\n".join(L)


if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("samples"); ap.add_argument("--pool", default="main"); ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default="filtered"); ap.add_argument("--full", default=None); a = ap.parse_args()
    import pivot_items as pi
    items = {i["id"]: i for i in pi.build_pool(a.pool, a.n)}
    rep = filter_file(a.samples, items, a.out, full_path=a.full); print(md_report(rep)); print(contamination_check(os.path.join(a.out, "sft_pivot.jsonl")))


class RunningCount:
    """Incremental version of the acceptance rule for the adaptive stop: feed completed items; met() when the counted accepted >= target."""
    def __init__(self, target=TARGET_ACCEPTED, l2_cap=L2_CAP):
        self.target, self.l2_cap = target, l2_cap; self.inf = 0; self.l2 = 0; self.items = 0; self.full = 0

    def add(self, item, recs):
        self.items += 1
        if any(classify(item, r)["candidate"] for r in recs):
            if item["stratum"] in INFORMATIVE: self.inf += 1
            elif item["stratum"].startswith("L2"): self.l2 += 1

    def counted(self): return self.inf + min(self.l2, self.l2_cap) + self.full
    def met(self): return self.counted() >= self.target

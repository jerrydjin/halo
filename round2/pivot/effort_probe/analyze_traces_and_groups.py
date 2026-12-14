#!/usr/bin/env python3
"""$0 local: (2) token breakdown of truncated vs correct-finished L3 traces; (3) offline-GRPO non-degenerate groups from the S1 merged pool."""
from __future__ import annotations
import collections, json, math, os, re, statistics, sys
from pathlib import Path

PIVOT = Path(__file__).resolve().parents[1]
STAGING = Path("/workspace/halo-staging")
sys.path[:0] = [str(PIVOT), str(STAGING / "ladder"), str(STAGING / "interp"), str(STAGING / "round2"),
                str(PIVOT.parent), str(PIVOT / "modal")]
import pivot_filter as pf
import pivot_items as pi
from iprotocol import split_resp

TOKDIR = "/workspace/halo-staging/round2/pivot/tok"
MERGED_S = Path("/workspace/halo-staging/proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")
MERGED_F = Path("/workspace/halo-staging/proof/real/pivot/s1_sample/sample/filtered/merged_full.jsonl")
E0_RECS = Path("/workspace/halo-staging/proof/real/pivot/e0_rerun/records.json")


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def quant(xs, q):
    return pf.quant(xs, q)


def dist(xs):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": min(xs), "p10": round(quant(xs, .1)), "p25": round(quant(xs, .25)),
            "median": round(quant(xs, .5)), "p75": round(quant(xs, .75)), "p90": round(quant(xs, .9)),
            "max": max(xs), "mean": round(statistics.mean(xs), 1)}


def ntok(tok, text):
    if not text:
        return 0
    return len(tok(text, add_special_tokens=False)["input_ids"])


# Segment a completion into reasoning / answer / tool_calls / tool_output / other specials.
THINK_RE = re.compile(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", re.S)
TEXT_RE = re.compile(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", re.S)
TOOL_RE = re.compile(r"<\|message_tool\|>(.*?)(?:<\|end_message\|>|$)", re.S)
CALL_RE = re.compile(r"^CALL\s+\S+.*?(?=^CALL\s|\Z)", re.M | re.S)


def breakdown(tok, text):
    reasoning = "".join(THINK_RE.findall(text or ""))
    answers = TEXT_RE.findall(text or "")
    tool_out = "".join(TOOL_RE.findall(text or ""))
    call_txt, ans_txt = [], []
    for a in answers:
        if CALL_RE.search(a) or a.lstrip().startswith("CALL "):
            # split CALL lines vs leftover prose
            calls = CALL_RE.findall(a) or ([a] if "CALL " in a else [])
            call_txt.append("".join(calls) if calls else a)
            # residual non-call text in the same channel
            residual = CALL_RE.sub("", a).strip()
            if residual and not residual.startswith("CALL "):
                ans_txt.append(residual)
        else:
            ans_txt.append(a)
    call_s = "".join(call_txt)
    ans_s = "".join(ans_txt)
    parts = {
        "reasoning": ntok(tok, reasoning),
        "tool_calls": ntok(tok, call_s),
        "tool_output": ntok(tok, tool_out),
        "answer": ntok(tok, ans_s),
        "total_recorded": None,
        "total_retokenized": ntok(tok, text or ""),
        "n_think_spans": len(THINK_RE.findall(text or "")),
        "n_text_spans": len(answers),
        "n_tool_spans": len(TOOL_RE.findall(text or "")),
        "n_call_spans": len(CALL_RE.findall(text or "")),
    }
    return parts


def col_dist(rows, key):
    return dist([r[key] for r in rows])


def summarize_set(name, recs, tok):
    parts = []
    for r in recs:
        b = breakdown(tok, r.get("text", ""))
        b["n_tokens"] = r.get("n_tokens")
        b["id"] = r.get("id")
        b["stratum"] = r.get("stratum")
        parts.append(b)
    residual = [ (p["total_retokenized"] - p["reasoning"] - p["tool_calls"] - p["tool_output"] - p["answer"]) for p in parts]
    return {
        "name": name, "n": len(parts),
        "n_tokens_recorded": col_dist(parts, "n_tokens") if parts and parts[0]["n_tokens"] is not None else None,
        "total_retokenized": col_dist(parts, "total_retokenized"),
        "reasoning": col_dist(parts, "reasoning"),
        "tool_calls": col_dist(parts, "tool_calls"),
        "tool_output": col_dist(parts, "tool_output"),
        "answer": col_dist(parts, "answer"),
        "unparsed_specials_residual": dist(residual),
        "n_with_any_tool_call": sum(1 for p in parts if p["tool_calls"] > 0),
        "n_with_any_tool_output": sum(1 for p in parts if p["tool_output"] > 0),
        "n_with_any_answer": sum(1 for p in parts if p["answer"] > 0),
        "n_reasoning_only": sum(1 for p in parts if p["reasoning"] > 0 and p["answer"] == 0 and p["tool_calls"] == 0),
    }


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKDIR, trust_remote_code=True)

    samples = load_jsonl(MERGED_S)
    full = load_jsonl(MERGED_F)
    print("loaded", len(samples), "ladder", len(full), "full")

    # Rebuild items for scoring
    items = {}
    for r in samples:
        k = r["id"]
        if k not in items:
            items[k] = pi.build_item(r["seed"], r["stratum"])

    # --- (2) L3 truncated vs correct-finished ---
    l3 = [r for r in samples if str(r.get("stratum","")).startswith("L3")]
    trunc, correct_fin, other_fin = [], [], []
    for r in l3:
        hit_cap = (not r.get("finished")) or r.get("finish_reason") == "length" or r.get("n_tokens", 0) >= 2048 and not r.get("finished")
        if hit_cap and not r.get("finished"):
            trunc.append(r)
            continue
        cl = pf.classify(items[r["id"]], r)
        if cl["candidate"]:
            correct_fin.append(r)
        elif r.get("finished"):
            other_fin.append(r)

    e0 = []
    if E0_RECS.is_file():
        recs = json.loads(E0_RECS.read_text())
        arm = recs.get("adapter_0") or next(iter(recs.values()))
        for r in arm:
            r = dict(r, stratum="L3-full")
            e0.append(r)
    e0_trunc = [r for r in e0 if not r.get("finished")]
    # E0 rows already scored in result; we only have ok in records? e0 records have finished, n_tokens, text, id. No ok.
    # Load E0 result for ok if present; else score via l3 items
    import build_ladder as bl
    from ladder_score import score_text
    e0_items = {f"L3-full-{s}": (lambda s=s: (lambda it: (it.update({"id": f"L3-full-{s}", "stratum": "L3-full"}) or it))(bl.l3_item(s, "full")))() for s in range(20000, 20030)}
    e0_correct = []
    for r in e0:
        if not r.get("finished"):
            continue
        it = e0_items[r["id"]]
        s = score_text(it, r["text"], True)
        if s.get("ok"):
            e0_correct.append(r)

    out2 = {
        "s1_l3_truncated": summarize_set("S1 L3 hit length cap (unfinished)", trunc, tok),
        "s1_l3_correct_finished": summarize_set("S1 L3 finished-correct (no second pass)", correct_fin, tok),
        "s1_l3_finished_other": summarize_set("S1 L3 finished but not accepted (wrong/empty/second_pass)", other_fin, tok),
        "e0_adapter_truncated": summarize_set("E0 adapter L3 hit length cap", e0_trunc, tok),
        "e0_adapter_correct_finished": summarize_set("E0 adapter L3 finished and scorer-ok", e0_correct, tok),
        "note": "L3 ladder items are single-turn evidence/ablation prompts with no tools. Tool-call and tool-output counts are therefore 0; the residual is special tokens (message/content tags, EOS). 'answer' is the <|content_text|> channel (the CLAIM).",
        "counts": {"s1_l3_total": len(l3), "s1_l3_truncated": len(trunc), "s1_l3_correct_finished": len(correct_fin),
                   "s1_l3_finished_other": len(other_fin), "e0_n": len(e0), "e0_truncated": len(e0_trunc), "e0_correct_finished": len(e0_correct)},
    }

    # --- (3) offline GRPO non-degenerate groups ---
    groups = collections.defaultdict(list)
    for r in samples:
        cl = pf.classify(items[r["id"]], r)
        groups[(r["stratum"], r["id"])].append({**r, "candidate": cl["candidate"], "reason": cl["reason"],
                                                "truncated": (not r.get("finished")) or r.get("finish_reason") == "length"})

    def group_row(key, recs):
        n_ok = sum(1 for r in recs if r["candidate"])
        n_bad = len(recs) - n_ok
        n_trunc = sum(1 for r in recs if r["truncated"])
        n_wrong = sum(1 for r in recs if (not r["candidate"]) and not r["truncated"])
        return {"stratum": key[0], "id": key[1], "k": len(recs), "n_finished_correct": n_ok,
                "n_truncated_or_wrong": n_bad, "n_truncated": n_trunc, "n_wrong_or_other": n_wrong,
                "nondeg": n_ok >= 1 and n_bad >= 1}

    grows = [group_row(k, v) for k, v in groups.items()]
    # FULL
    fgroups = collections.defaultdict(list)
    for r in full:
        cl = pf.classify_full(r)
        # classify_full returns dict with candidate
        cand = cl.get("candidate") if isinstance(cl, dict) else bool(cl)
        if isinstance(cl, dict):
            reason = cl.get("reason")
            # finished-correct vs not
        else:
            reason = "ok" if cand else "no"
        allfin = bool(r.get("turns")) and all(t.get("finished") for t in r["turns"])
        fgroups[r["id"]].append({**r, "candidate": bool(cand), "reason": reason if isinstance(cl, dict) else reason,
                                 "truncated": not allfin})
    frows = [group_row(("FULL", k), v) for k, v in fgroups.items()]

    def agg(rows, label):
        non = [r for r in rows if r["nondeg"]]
        ks = [r["k"] for r in rows]
        return {
            "level": label, "n_prompts": len(rows), "n_nondeg": len(non),
            "frac_nondeg": (round(len(non)/len(rows), 4) if rows else 0),
            "group_size_all": dist(ks),
            "group_size_nondeg": dist([r["k"] for r in non]),
            "n_correct_in_nondeg": dist([r["n_finished_correct"] for r in non]),
            "n_bad_in_nondeg": dist([r["n_truncated_or_wrong"] for r in non]),
            "n_trunc_in_nondeg": dist([r["n_truncated"] for r in non]),
            "n_wrong_other_in_nondeg": dist([r["n_wrong_or_other"] for r in non]),
            "n_all_correct_groups": sum(1 for r in rows if r["n_finished_correct"] == r["k"] and r["k"] > 0),
            "n_all_bad_groups": sum(1 for r in rows if r["n_finished_correct"] == 0),
        }

    levels = ["L1-full", "L2-full", "L2-mid", "L3-mini", "L3-mid", "L3-full"]
    by = {lv: [r for r in grows if r["stratum"] == lv] for lv in levels}
    # also L2 combined, L3 combined
    out3 = {
        "ladder_by_stratum": {lv: agg(by[lv], lv) for lv in levels},
        "L2_combined": agg(by["L2-full"] + by["L2-mid"], "L2"),
        "L3_combined": agg(by["L3-mini"] + by["L3-mid"] + by["L3-full"], "L3"),
        "ladder_all": agg(grows, "ladder"),
        "FULL": agg(frows, "FULL"),
        "definition": "A group is all k samples (or FULL trajectories) of one prompt/target. finished-correct = frozen S1 candidate (finished stop, non-empty answer, scorer ok, no second pass; FULL: scorer success, every turn finished, no r2 second pass). truncated/wrong = every other sample in the group. non-degenerate = at least one of each.",
    }

    dest = Path(__file__).with_name("TRACES_AND_GROUPS.json")
    dest.write_text(json.dumps({"item2": out2, "item3": out3}, indent=2, default=str))
    print("wrote", dest)

    # concise stdout tables
    def emit(s):
        r, t, a = s["reasoning"], s["tool_calls"], s["tool_output"]
        print(f"  {s['name']}: n={s['n']}")
        print(f"    reasoning  med={r.get('median')} p90={r.get('p90')} mean={r.get('mean')} (min {r.get('min')} max {r.get('max')})")
        print(f"    tool_calls med={t.get('median')} p90={t.get('p90')}  n_with={s['n_with_any_tool_call']}")
        print(f"    tool_out   med={a.get('median') if False else s['tool_output'].get('median')} p90={s['tool_output'].get('p90')} n_with={s['n_with_any_tool_output']}")
        print(f"    answer     med={s['answer'].get('median')} p90={s['answer'].get('p90')} n_with={s['n_with_any_answer']} reasoning_only={s['n_reasoning_only']}")

    print("=== ITEM 2 ===")
    for k in ("s1_l3_truncated", "s1_l3_correct_finished", "e0_adapter_truncated", "e0_adapter_correct_finished"):
        emit(out2[k])
    print("counts", out2["counts"])
    print("=== ITEM 3 ===")
    for block, obj in [("by stratum", out3["ladder_by_stratum"]), ("rollups", {"L2": out3["L2_combined"], "L3": out3["L3_combined"], "ladder": out3["ladder_all"], "FULL": out3["FULL"]})]:
        print(block)
        items_ = obj.items() if isinstance(obj, dict) and "n_prompts" not in obj else [(obj.get("level"), obj)]
        if block == "by stratum":
            items_ = obj.items()
        else:
            items_ = obj.items()
        for name, a in items_:
            print(f"  {name}: prompts={a['n_prompts']} nondeg={a['n_nondeg']} ({a['frac_nondeg']}) "
                  f"k_nondeg med={a['group_size_nondeg'].get('median')} all_correct={a['n_all_correct_groups']} all_bad={a['n_all_bad_groups']}")


if __name__ == "__main__":
    main()

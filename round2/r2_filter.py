#!/usr/bin/env python3
"""Round-2 trace filters (CPU only). Input: a loop.run() / r2_pilot record {seed, msgs, turns, final, ledger, calls_used} + scorer row.
Tiers, all computed from the transcript the agent saw (nothing from ground truth except the scorer verdict):
  scorer   : bucket == success (right components, right function, reproduced ablation)
  finished : every turn finished naturally (finished=True), none cut at the cap
  length   : per-turn <= TURN_MAX tokens (thinking+content), trajectory total <= TRAJ_MAX, final-turn thinking <= FINAL_THINK_MAX
  noloop   : no 6-gram repeated > 2 times inside any one thinking block; no thinking block that is mostly bitstring rows
  clean    : at most 1 turn answered with a tool ERROR (recovery allowed), no more than 24 calls
  evidence : (a) each claimed component was touched by an ablate/patch/steer call, (b) the gate is uniquely identified by the L1.n
             activations the agent read (derived with solver_r1.Obs, no ground truth): lucky guesses are rejected
  answer-first: the final turn's content starts with the CLAIM block (no prose before it)

Selection (select_per_seed), amended after the 2048 ladder: among scorer-correct traces of one seed, prefer no second
pass, then shortest (tokens_to_answer, else total tokens), then fewest calls. Fall back to a second-pass trace only
when the seed has no clean (correct AND no second pass) trace; those seeds are listed as fallbacks.

Secondary gate: median tokens_to_answer of the accepted (selected) traces must be <= MEDIAN_LEN (900). Above that,
flag 'rethink length target'. The primary gate (scorer success < 15% => stop) is unchanged.

Watch item: L4-style claim assembly — a parseable CLAIM built from tool evidence that is the wrong circuit or gate
(scorer wrong_circuit). Split in failure_kind as claim_assembly_wrong_gate / _wrong_components / _wrong_circuit.
"""
from __future__ import annotations
import re, sys, os, collections, statistics as st
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interp"),
                os.path.dirname(os.path.abspath(__file__))]
from solver_r1 import Obs, ALL_H, GF, distinct, tt, parse_results
from iprotocol import split_resp
import r2_second_pass as SP

TURN_MAX, TRAJ_MAX, FINAL_THINK_MAX, MAX_ERR = 450, 1500, 160, 1
MEDIAN_LEN = 900
BIT = re.compile(r"\b[01]{8}\b")


def tokens(rec):
    return sum(t["n_tokens"] for t in rec.get("turns") or [])


def noloop(text, n=6, k=2):
    w = text.split()
    c = collections.Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return not c or max(c.values()) <= k


def rowlike(text):
    """a thinking block that is mostly copied table rows: > 40% of its non-empty lines contain a bitstring"""
    ls = [l for l in text.split("\n") if l.strip()]
    return len(ls) >= 6 and sum(1 for l in ls if BIT.search(l)) / len(ls) > 0.4


def evidence_ok(rec, row):
    c = (rec.get("final") or {}).get("claim")
    if not c or row.get("bucket") != "success":
        return False
    comps = c["components_list"]
    touched = set()
    for e in rec.get("ledger", []):
        if e["tool"] in ("ablate", "patch", "steer") and e.get("ok", True):
            touched |= set(re.findall(r"L[12]\.[0-7]", str(e["args"].get("component", ""))))
    if not set(comps) <= touched:
        return False
    k = int(row["gt"]["output"][1])      # only the output index the prompt already names
    obs = Obs(k)
    for m in rec["msgs"][1:]:
        if m["role"] == "user" and m["content"].startswith("Results ("):
            obs.ingest(m["content"])
    l1 = [x for x in comps if x.startswith("L1.")]
    if len(l1) != 1:
        return False
    n = int(l1[0][3])
    seen = {x: int(v[n] > 0) for x, v in obs.acts["L1"].items()}
    if len(seen) < 3:
        return False
    H = [h for h in ALL_H if all(GF[h[2]](int(x[h[0]]), int(x[h[1]])) == v for x, v in seen.items())]
    return len(distinct(H)) == 1


def loop_turn(t):
    """Prereg loop: finish_reason is 'length', or any 6-gram occurs more than 5 times in thinking."""
    if t.get("finish_reason") == "length" or (not t.get("finished") and (t.get("n_tokens") or 0) >= 3072):
        return True
    th = split_resp(t.get("text") or "")[0]
    w = th.split()
    c = collections.Counter(tuple(w[i:i + 6]) for i in range(len(w) - 5))
    return bool(c) and max(c.values()) > 5


def failure_kind(rec, row=None):
    """Watch item: claim_assembly_* = a parseable CLAIM whose circuit or gate is wrong (L4-style assembly error)."""
    row = row if row is not None else rec.get("score") or {}
    b = row.get("bucket")
    looping = any(loop_turn(t) for t in rec.get("turns") or [])
    if b == "success":
        return "success"
    if b == "truncated":
        return "loop" if looping else "truncated"
    if b in ("malformed", None) and (rec.get("final") or {}).get("claim") is None and (rec.get("final") or {}).get("answer"):
        return "parse_error"
    if b == "distractor":
        return "distractor"
    if b == "not_reproduced":
        return "not_reproduced"
    if b == "wrong_circuit":
        comps_ok, fn_ok = row.get("comps_ok"), row.get("fn_ok")
        if comps_ok and not fn_ok:
            return "claim_assembly_wrong_gate"
        if (not comps_ok) and fn_ok:
            return "claim_assembly_wrong_components"
        return "claim_assembly_wrong_circuit"
    if b == "malformed":
        return "parse_error"
    return b or "other"


def is_claim_assembly(kind):
    return (kind or "").startswith("claim_assembly_")


def annotate(rec, row=None):
    """Attach tokens_to_answer, second_pass, failure_kind on the record (mutates and returns rec)."""
    row = row if row is not None else rec.get("score")
    rec["tokens_to_answer"] = SP.tokens_to_answer(rec)
    rec["second_pass"] = SP.second_pass(rec)
    rec["failure_kind"] = failure_kind(rec, row)
    rec["claim_assembly_error"] = is_claim_assembly(rec["failure_kind"])
    return rec


def check(rec, row):
    r = {"scorer": row.get("bucket") == "success"}
    turns = rec.get("turns") or []
    r["finished"] = bool(turns) and all(t["finished"] for t in turns)
    per = [t["n_tokens"] for t in turns]
    th_last = split_resp(turns[-1]["text"])[0] if turns else ""
    r["length"] = bool(per) and max(per) <= TURN_MAX and sum(per) <= TRAJ_MAX and len(th_last.split()) * 1.4 <= FINAL_THINK_MAX
    r["noloop"] = all(noloop(split_resp(t["text"])[0]) and not rowlike(split_resp(t["text"])[0]) for t in turns)
    nerr = sum(1 for m in (rec.get("msgs") or [])[1:] if m["role"] == "user" and "ERROR:" in m["content"])
    r["clean"] = nerr <= MAX_ERR and rec.get("calls_used", 0) <= 24
    fa = ((rec.get("final") or {}).get("answer") or "").lstrip().replace("**", "").replace("`", "")
    r["answer_first"] = fa.startswith("CLAIM")
    r["evidence"] = evidence_ok(rec, row)
    r["all"] = all(r.values())
    return r


def _length(rec):
    t = rec.get("tokens_to_answer")
    return t if t is not None else tokens(rec)


def _has_second_pass(rec):
    info = rec.get("second_pass") or {}
    return bool(info.get("second_pass"))


def select_per_seed(recs):
    """Among scorer-correct traces, per seed: prefer no second pass, then shortest, then fewest calls.
    Fallback to a second-pass trace only when the seed has no clean correct (correct AND no second pass) one.
    Returns (chosen: {seed: rec}, fallback_seeds: sorted list of seeds that used the fallback)."""
    by = collections.defaultdict(list)
    for rec in recs:
        row = rec.get("score") or {}
        if row.get("bucket") != "success":
            continue
        by[rec["seed"]].append(rec)
    chosen, fallback = {}, []
    for seed, xs in by.items():
        clean = [r for r in xs if not _has_second_pass(r)]
        pool, used_fb = (clean, False) if clean else (xs, True)
        pool = sorted(pool, key=lambda r: (_length(r), r.get("calls_used", 0)))
        chosen[seed] = pool[0]
        if used_fb:
            fallback.append(seed)
    return chosen, sorted(fallback)


def select_shortest(cands):
    """Back-compat wrapper: cands (seed, tokens, rec) that already pass check(); still prefers no second pass."""
    recs = []
    for item in cands:
        rec = item[2] if len(item) == 3 else item
        recs.append(rec)
    chosen, _ = select_per_seed(recs)
    return chosen


def length_gate(chosen, limit=MEDIAN_LEN):
    lens = [_length(r) for r in chosen.values()]
    med = st.median(lens) if lens else None
    flag = "rethink length target" if (med is not None and med > limit) else "pass"
    if not lens:
        flag = "no accepted traces"
    return {"n_accepted": len(lens), "median_tokens_to_answer": med, "limit": limit, "flag": flag}


def _unit_tests():
    def rec(seed, ntok, second, ok, calls=3, claim_at=None):
        r = {"seed": seed, "calls_used": calls, "score": {"bucket": "success" if ok else "wrong_circuit", "comps_ok": False, "fn_ok": False},
             "turns": [{"n_tokens": ntok, "text": "<|message_model|><|content_thinking|>x<|end_message|><|message_model|><|content_text|>CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0<|end_message|>",
                        "finished": True, "finish_reason": "stop"}],
             "final": {"answer": "CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0", "claim": {"components_list": ["L1.0", "L2.0"]}},
             "msgs": [], "tokens_to_answer": ntok if ok or claim_at else ntok,
             "second_pass": {"applies": True, "second_pass": second, "n_rows": 8, "full_walk": True, "rerefs_after_walk": 4 if second else 0}}
        return r

    cands = [
        rec(1, 200, False, True), rec(1, 100, False, True), rec(1, 50, True, True),   # prefer clean 100, not shorter 2nd-pass
        rec(2, 120, True, True), rec(2, 80, True, True),                             # only 2nd-pass: shortest 80, fallback
        rec(3, 10, False, False), rec(3, 11, True, False),                           # no correct: omitted, not a fallback
        rec(4, 40, False, False), rec(4, 90, True, True),                            # only correct is 2nd-pass: fallback 90
        rec(5, 300, False, True), rec(5, 70, True, True),                            # clean vs shorter 2nd-pass: clean 300
        rec(6, 150, False, True, calls=9), rec(6, 150, False, True, calls=2),        # tie on length: fewer calls
    ]
    chosen, fb = select_per_seed(cands)
    expect = {1: (100, False), 2: (80, True), 4: (90, True), 5: (300, False), 6: (150, False)}
    ok = 3 not in chosen and 3 not in fb and sorted(fb) == [2, 4]
    lines = ["unit test: selection order and fallback"]
    for s, (tok, sp) in expect.items():
        got, gsp = _length(chosen[s]), _has_second_pass(chosen[s])
        hit = got == tok and gsp == sp and ((s in fb) == sp)
        ok = ok and hit
        lines.append(f"  seed {s}: chose tokens={got} second_pass={gsp} fallback={s in fb}  expected tokens={tok} second_pass={sp}  {'OK' if hit else 'FAIL'}")
    lines.append(f"  omitted seed 3 (no correct): {'OK' if 3 not in chosen and 3 not in fb else 'FAIL'}")
    lines.append(f"  fallback seeds {fb} expected [2, 4]  {'OK' if sorted(fb)==[2,4] else 'FAIL'}")
    # seed 6 fewer calls
    hit6 = chosen[6]["calls_used"] == 2
    ok = ok and hit6
    lines.append(f"  seed 6 length tie broke on fewer calls (2): {'OK' if hit6 else 'FAIL'}")

    # second-pass detector on a constructed multi-turn transcript
    rows = [format(i, "08b") for i in range(8)]
    results = "Results (1 of 24 calls used):\n\n[1] read_activations {\"layer\": \"L1\", \"inputs\": [...]}\ninput: L1.0..L1.7\n" + "\n".join(f"{b}: 0.0 1.0" for b in rows)
    walk = " ".join(rows)
    reref4 = " again " + " ".join(rows[:4])
    rec_sp = {"msgs": [{"role": "user", "content": "prompt"}, {"role": "assistant", "content": "CALL x"},
                       {"role": "user", "content": results}],
              "turns": [{"n_tokens": 40, "text": "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>CALL x<|end_message|>"},
                        {"n_tokens": 200, "text": "<|message_model|><|content_thinking|>" + walk + reref4 + "<|end_message|><|message_model|><|content_text|>CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0<|end_message|>"}]}
    info = SP.second_pass(rec_sp)
    tta = SP.tokens_to_answer(rec_sp)
    hit_sp = info["applies"] and info["full_walk"] and info["second_pass"] and info["rerefs_after_walk"] == 4 and tta == 240
    rec_walk = {"msgs": rec_sp["msgs"], "turns": [{"n_tokens": 200, "text": "<|message_model|><|content_thinking|>" + walk + "<|end_message|><|message_model|><|content_text|>CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0<|end_message|>"}]}
    info2 = SP.second_pass(rec_walk)
    hit_n = info2["full_walk"] and not info2["second_pass"] and info2["rerefs_after_walk"] == 0
    rec_empty = {"msgs": [{"role": "user", "content": "Results (1 of 24 calls used):\n\n[1] run {\"inputs\": \"all\"}\nmeans only"}], "turns": []}
    info3 = SP.second_pass(rec_empty)
    hit_na = info3["applies"] is False
    ok = ok and hit_sp and hit_n and hit_na
    lines.append(f"  second_pass walk+4 rerefs (multi-turn, tta=240): {info} tta={tta}  {'OK' if hit_sp else 'FAIL'}")
    lines.append(f"  second_pass walk only, no rerefs: {info2}  {'OK' if hit_n else 'FAIL'}")
    lines.append(f"  second_pass no table rows -> applies False: {info3}  {'OK' if hit_na else 'FAIL'}")

    # length gate
    g_ok = length_gate({1: rec(1, 800, False, True), 2: rec(2, 900, False, True), 3: rec(3, 1000, False, True)})  # median 900 -> pass
    g_bad = length_gate({1: rec(1, 800, False, True), 2: rec(2, 1000, False, True), 3: rec(3, 1200, False, True)})  # median 1000
    hit_g = g_ok["flag"] == "pass" and g_ok["median_tokens_to_answer"] == 900 and g_bad["flag"] == "rethink length target"
    ok = ok and hit_g
    lines.append(f"  length gate median 900 => {g_ok['flag']}; median 1000 => {g_bad['flag']}  {'OK' if hit_g else 'FAIL'}")

    # failure_kind watch item
    wk = failure_kind({"turns": [], "final": {"claim": {}}}, {"bucket": "wrong_circuit", "comps_ok": True, "fn_ok": False})
    wc = failure_kind({"turns": [], "final": {"claim": {}}}, {"bucket": "wrong_circuit", "comps_ok": False, "fn_ok": True})
    hit_f = wk == "claim_assembly_wrong_gate" and wc == "claim_assembly_wrong_components" and is_claim_assembly(wk)
    ok = ok and hit_f
    lines.append(f"  failure_kind claim_assembly wrong_gate={wk} wrong_components={wc}  {'OK' if hit_f else 'FAIL'}")
    lines.append("unit test: " + ("all passed" if ok else "FAILED"))
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_unit_tests())

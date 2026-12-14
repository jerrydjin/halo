#!/usr/bin/env python3
"""Round-2 teacher PILOT 2 driver (thinkingmachines/Inkling-2-Small via OpenRouter).
Run from /workspace/halo-staging. ZERO spend unless the command is 'run' or 'balance'.

  python3 round2/r2_pilot2.py dryrun     -> render prompts for 2 seeds, no network
  python3 round2/r2_pilot2.py selftest   -> no network: fake transport, spend guard, mapping, gates
  python3 round2/r2_pilot2.py cost       -> project spend from pilot-1 usage.cost actuals + table overhead (no network)
  python3 round2/r2_pilot2.py report     -> rebuild PILOT2_REPORT.md from saved traj_*.json (no API)
  python3 round2/r2_pilot2.py balance    -> read-only GET /credits and /key (never prints the key)
  python3 round2/r2_pilot2.py run        -> 60 attempts after approval only (30 plain+gate-check, 30 hint+gate-check)

Key: env OPENROUTER_API_KEY only (never printed, never written). Spend guard: stop before any call
whose reserved worst-case (empirical usage.cost rates from pilot 1, not the price list, plus a safety
factor) would push cumulative spend over $0.40.

Teacher-only system prompts (not stored in msgs / training rows): a gate-check instruction on both
arms; the brevity hint is added only on the hint+gate-check arm (rewritten so it allows the one table).
Driver never reads ground truth for prompting. Logging matches pilot 1 (tokens, failure buckets
including claim assembly, second_pass, loops).
"""
import json, os, sys, time, threading, urllib.request, urllib.error, statistics as st, glob, math, hashlib
sys.path[:0] = ["interp", "scripts", "round2"]
from toy import make_target
from tools import InterpEnv
from iprotocol import first_prompt, results_msg, parse_calls, parse_claim, split_resp
from scorer import score
import r2_filter as F
import r2_second_pass as SP
from r2_pilot import Spend, http, wilson, _pct, _summ, MODEL, URL, MAX_TOKENS, ROUNDS, LIMIT, TEMP, EFFORT

# --- spend model: pilot-1 usage.cost actuals, not the OpenRouter price list ---
# OLS fit on 299 pilot-1 turns, after recovering prompt_tokens from cost_tally:
#   usage.cost ~ EMP_IN * prompt_tokens + EMP_OUT * completion_tokens
#   residual p99 = $0.000385; cost/pred max = 2.056, p90 = 1.447
EMP_IN = 1.261847232e-07
EMP_OUT = 8.140982928e-07
SAFETY = 2.10          # covers the observed max cost/pred of 2.056
PAD = 0.000385         # p99 residual
CHARS_PER_TOK = 1.7    # pessimistic vs pilot-1 last-turn chars/prompt_token (min 1.84, mean 2.09)
# Table overhead for the *projection* (the guard already reserves MAX_TOKENS of output):
# p90 of unique observed I/O rows in pilot 1 was 16; compact table = 12 tokens/row + 80 for the check.
TABLE_ROWS, TABLE_TOKENS = 16, 12 * 16 + 80
GUARD, CONC, LEN_LIMIT = 0.40, 4, 1100
OUT, P1_DIR = "round2/pilot2", "round2/pilot"
P2_SEEDS = list(range(200000, 200020))

GATE_CHECK = (
    "Before you emit the final CLAIM, write the observed input/output rows as one compact table "
    "(one line per row you have already seen in the tool results; do not query a new walk of inputs). "
    "Check that your chosen gate reproduces every row in that table. If any row fails, revise the gate "
    "and check again against the same table. Then emit the CLAIM. Write exactly one table; do not re-walk "
    "or copy the table a second time."
)
HINT = (
    "Be brief. Think in a few short lines per turn. The only table you write is the single pre-CLAIM "
    "gate-check table described below; do not write any other tables of inputs or outputs. After the "
    "check, begin your final message with the CLAIM block."
)


def system_msg(hint):
    return (HINT + "\n\n" + GATE_CHECK) if hint else GATE_CHECK


def arm_name(hint):
    return "hint_gc" if hint else "plain_gc"


def plan():
    """Same 20 seeds as pilot 1 (200000-200019). 30 plain+gate-check + 30 hint+gate-check.

    Mapping (paired with pilot 1 where a counterpart exists):
      - every seed: plain+gc attempt 1  <->  pilot 1 plain attempt 1
      - every seed: hint+gc  attempt 1  <->  pilot 1 hint  attempt 1
      - seeds 200000-200009: plain+gc attempt 2  <->  pilot 1 plain attempt 2
      - seeds 200010-200019: hint+gc  attempt 2  (no pilot-1 hint attempt 2; unpaired)
    """
    seeds = json.load(open("round2/r2_seeds.json"))["pilot"]
    if seeds != P2_SEEDS:
        raise SystemExit(f"pilot seed list mismatch: {seeds!r}")
    items = []
    for s in seeds:
        items.append((s, False, 1))
        items.append((s, True, 1))
    for s in seeds[:10]:
        items.append((s, False, 2))
    for s in seeds[10:]:
        items.append((s, True, 2))
    return items


def paired_with_p1(seed, hint, attempt):
    """Return (p1_arm, p1_attempt) if this slot has a pilot-1 counterpart, else None."""
    if hint and attempt == 2:
        return None
    return ("hint" if hint else "plain", attempt)


def worst_cost(msgs, hint):
    """Pessimistic reservation from pilot-1 usage.cost rates, not the price list.
    Table tokens sit inside the MAX_TOKENS output reservation."""
    sys_len = len(system_msg(hint))
    est_in = (sys_len + sum(len(m["content"]) for m in msgs)) / CHARS_PER_TOK
    return SAFETY * (est_in * EMP_IN + MAX_TOKENS * EMP_OUT) + PAD


def emp_tally(prompt_tokens, completion_tokens):
    return (prompt_tokens or 0) * EMP_IN + (completion_tokens or 0) * EMP_OUT


def api_call(msgs, key, sp, hint, transport=None):
    worst = worst_cost(msgs, hint)
    if not sp.reserve(worst):
        return None
    body = {"model": MODEL, "messages": [{"role": "system", "content": system_msg(hint)}] + msgs,
            "temperature": TEMP, "max_tokens": MAX_TOKENS, "reasoning": {"effort": EFFORT},
            "usage": {"include": True}}
    t0 = time.time(); fails = 0
    while True:
        try:
            r = (transport or (lambda b: http("/chat/completions", key, b)))(body); break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                sp.rl += 1
            fails += 1
            if fails >= 2 or e.code not in (429, 500, 502, 503, 504):
                sp.settle(worst, 0.0); sp.errs += 1
                if sp.errs >= 3 or e.code in (401, 402, 403):
                    sp.stop = f"HTTP {e.code} (errs {sp.errs}); stopping, no retry storm"
                return {"error": e.code, "latency": time.time() - t0}
            time.sleep(5 * fails)
        except Exception as e:
            sp.settle(worst, 0.0); sp.errs += 1
            if sp.errs >= 3:
                sp.stop = f"transport errors x{sp.errs}: {type(e).__name__}"
            return {"error": type(e).__name__, "latency": time.time() - t0}
    u = r.get("usage") or {}; ch = r["choices"][0]; m = ch["message"]
    cost = u.get("cost")
    tally = emp_tally(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
    sp.settle(worst, cost if cost is not None else tally)
    reasoning = m.get("reasoning") or ""
    if not reasoning and m.get("reasoning_details"):
        reasoning = "".join(d.get("text", "") or d.get("summary", "") for d in m["reasoning_details"])
    return {"id": r.get("id"), "content": m.get("content") or "", "reasoning": reasoning,
            "finish": ch.get("finish_reason"), "usage": u, "cost_api": cost, "cost_tally": tally,
            "latency": time.time() - t0, "completion_tokens": u.get("completion_tokens", 0),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}


def run_traj(seed, hint, attempt, key, sp, transport=None):
    t, g = make_target(seed); env = InterpEnv(t, LIMIT)
    msgs = [{"role": "user", "content": first_prompt(t, LIMIT, ROUNDS)}]
    rec = {"seed": seed, "hint": hint, "gate_check": True, "arm": arm_name(hint), "attempt": attempt,
           "msgs": None, "turns": [], "calls": [], "final": None, "status": "ok",
           "teacher_system": system_msg(hint)}
    for rnd in range(ROUNDS + 1):
        r = api_call(msgs, key, sp, hint, transport)
        if r is None:
            rec["status"] = "stopped_by_guard"; break
        if "error" in r:
            rec["status"] = f"error_{r['error']}"; rec["calls"].append(r); break
        text = ("<|message_model|><|content_thinking|>" + r["reasoning"] +
                "<|end_message|><|message_model|><|content_text|>" + r["content"] + "<|end_message|>")
        th, ans, left = split_resp(text)
        n_tok = r["completion_tokens"]; fin = r["finish"] == "stop"
        rec["turns"].append({"round": rnd, "text": text, "n_tokens": n_tok,
                             "reasoning_tokens": r["reasoning_tokens"], "finished": fin,
                             "finish_reason": r["finish"], "left_thinking": left and bool(r["reasoning"]),
                             "latency": r["latency"], "cost_api": r["cost_api"], "cost_tally": r["cost_tally"],
                             "empty_reasoning": not r["reasoning"]})
        calls = parse_calls(ans) if rnd < ROUNDS else []
        claim = parse_claim(ans)
        if rnd == ROUNDS or (not calls and claim is not None):
            rec["final"] = {"round": rnd, "answer": ans, "claim": claim, "left_thinking": left,
                            "finished": fin, "n_tokens": n_tok}
            break
        res = [(tool, a, env.call(tool, a) if "__unparsed__" not in a else
                'ERROR: arguments are not valid JSON; write CALL <tool> {"key": value}. Not counted.')
               for tool, a in calls]
        msgs = msgs + [{"role": "assistant", "content": ans.strip() or "(no response)"},
                       {"role": "user", "content": results_msg(res, env.used, LIMIT, ROUNDS - rnd - 1)}]
    rec["msgs"] = msgs; rec["ledger"] = env.ledger; rec["calls_used"] = env.used
    if rec["final"] is None:
        rec["final"] = {"round": len(rec["turns"]) - 1, "answer": "", "claim": None,
                        "left_thinking": False, "finished": False, "n_tokens": 0}
    rec["score"] = score(t, g, rec)
    F.annotate(rec)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(f"{OUT}/traj_{seed}_{arm_name(hint)}_{attempt}.json", "w"))
    return rec


def run_all(key, transport=None, items=None, guard=GUARD):
    os.makedirs(OUT, exist_ok=True)
    sp = Spend(guard); items = items or plan(); done = []; lk = threading.Lock(); q = list(items)
    def worker():
        while True:
            with lk:
                if not q or sp.stop:
                    return
                it = q.pop(0)
            done.append(run_traj(*it, key, sp, transport))
    th = [threading.Thread(target=worker) for _ in range(CONC)]
    [x.start() for x in th]; [x.join() for x in th]
    return sp, done


def gate_verdict(n_ok, n, median_tta, len_limit=LEN_LIMIT):
    if not n:
        return "no trajectories"
    rate = n_ok / n
    if rate < 0.20:
        return "STOP (scorer success < 20%)"
    if rate >= 0.35 and median_tta is not None and median_tta <= len_limit:
        return "GO to a full-run proposal (success >= 35% and median accepted length <= 1100)"
    return "middle band (needs a new approval to proceed)"


def load_saved(folder=None):
    folder = folder or OUT
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, "traj_*.json"))):
        r = json.load(open(p))
        if "second_pass" not in r or "tokens_to_answer" not in r or "failure_kind" not in r:
            F.annotate(r)
        recs.append(r)
    return recs


def load_p1(folder=P1_DIR):
    recs = {}
    for p in sorted(glob.glob(os.path.join(folder, "traj_*.json"))):
        r = json.load(open(p))
        recs[("hint" if r.get("hint") else "plain", r["seed"], r["attempt"])] = r
    return recs


def project_cost(p1=None):
    """Expected and upper spend from pilot-1 usage.cost, plus table overhead. No network."""
    p1 = p1 if p1 is not None else load_p1()
    def traj_cost(r):
        return sum((t.get("cost_api") or 0) for t in (r.get("turns") or []))
    base, rows, missing = 0.0, [], []
    for seed, hint, attempt in plan():
        pair = paired_with_p1(seed, hint, attempt)
        key = (("hint" if hint else "plain"), seed, attempt if pair else 1)
        r = p1.get(key)
        if r is None:
            missing.append(key); continue
        base += traj_cost(r)
        rows.append((arm_name(hint), seed, attempt, traj_cost(r), pair is not None, key[2]))
    table = 60 * TABLE_TOKENS * EMP_OUT
    plain = [x[3] for x in rows if x[0] == "plain_gc"]
    hint = [x[3] for x in rows if x[0] == "hint_gc"]
    # p90 / max use the empirical slot costs themselves
    def p90(xs):
        return sorted(xs)[int(round(0.9 * (len(xs) - 1)))] if xs else 0.0
    return {
        "n_slots": len(rows), "missing": missing,
        "baseline_usage_cost": base,
        "table_rows_assumed": TABLE_ROWS, "table_tokens": TABLE_TOKENS,
        "table_overhead": table, "emp_out": EMP_OUT,
        "expected": base + table,
        "plain_sum": sum(plain), "hint_sum": sum(hint),
        "p90_slots_plus_table": (30 * p90(plain) + 30 * p90(hint) + table) if plain and hint else None,
        # arm-max of the mapped slots, plus the same 16-row table (not a 256-row extreme)
        "armmax_plus_table": (30 * max(plain) + 30 * max(hint) + table) if plain and hint else None,
        "guard": GUARD, "rows": rows,
    }


def _paired_lines(done, p1):
    lines = []
    both = p1_only = p2_only = neither = 0
    per_arm = {"plain_gc": [0, 0, 0, 0], "hint_gc": [0, 0, 0, 0]}  # both, p1_only, p2_only, neither
    unpaired = []
    detail = []
    by = {(r["seed"], bool(r.get("hint")), r["attempt"]): r for r in done}
    for seed, hint, attempt in plan():
        r2 = by.get((seed, hint, attempt))
        pair = paired_with_p1(seed, hint, attempt)
        s2 = (r2.get("score") or {}).get("bucket") == "success" if r2 else None
        if pair is None:
            unpaired.append((seed, arm_name(hint), attempt, s2, r2.get("failure_kind") if r2 else None,
                             r2.get("tokens_to_answer") if r2 else None))
            continue
        r1 = p1.get((pair[0], seed, pair[1]))
        s1 = (r1.get("score") or {}).get("bucket") == "success" if r1 else None
        if s1 and s2:
            both += 1; per_arm[arm_name(hint)][0] += 1; tag = "both"
        elif s1 and not s2:
            p1_only += 1; per_arm[arm_name(hint)][1] += 1; tag = "p1_only"
        elif (not s1) and s2:
            p2_only += 1; per_arm[arm_name(hint)][2] += 1; tag = "p2_only"
        else:
            neither += 1; per_arm[arm_name(hint)][3] += 1; tag = "neither"
        detail.append((seed, arm_name(hint), attempt, s1, s2, tag,
                       (r1 or {}).get("failure_kind"), (r2 or {}).get("failure_kind"),
                       (r1 or {}).get("tokens_to_answer"), (r2 or {}).get("tokens_to_answer")))
    n = both + p1_only + p2_only + neither
    lines.append(f"- paired slots: {n} (50 expected: 20 plain att1 + 20 hint att1 + 10 plain att2)")
    lines.append(f"- overall: both {both}, pilot1-only {p1_only}, pilot2-only {p2_only}, neither {neither}")
    if n:
        lines.append(f"- pilot 1 solve on paired slots: {both+p1_only}/{n}; pilot 2: {both+p2_only}/{n}; net (p2-p1) = {p2_only-p1_only}")
    for name, xs in per_arm.items():
        m = sum(xs)
        lines.append(f"- {name} paired: n={m} both {xs[0]}, p1-only {xs[1]}, p2-only {xs[2]}, neither {xs[3]}"
                     + (f"; p1 {xs[0]+xs[1]}/{m}, p2 {xs[0]+xs[2]}/{m}, net {xs[2]-xs[1]}" if m else ""))
    lines.append("- per-seed (paired): seed arm att  p1 p2 tag  p1_kind p2_kind  p1_tta p2_tta")
    for d in detail:
        seed, arm, att, s1, s2, tag, k1, k2, t1, t2 = d
        lines.append(f"  {seed} {arm} att{att}  {int(bool(s1))} {int(bool(s2))} {tag}  {k1} {k2}  {t1} {t2}")
    if unpaired:
        lines.append("- unpaired (hint+gc attempt 2; no pilot-1 hint attempt 2):")
        for u in unpaired:
            lines.append(f"  seed={u[0]} {u[1]} att{u[2]} solved={u[3]} kind={u[4]} tta={u[5]}")
    return lines, {"both": both, "p1_only": p1_only, "p2_only": p2_only, "neither": neither}


def write_report(done, sp=None, balance_before=None, balance_after=None, path=None, p1=None):
    path = path or os.path.join(OUT, "PILOT2_REPORT.md")
    arms = {"plain_gc": [r for r in done if not r.get("hint")],
            "hint_gc": [r for r in done if r.get("hint")],
            "pooled": list(done)}
    chosen, fallback = F.select_per_seed(done)
    gate_len = F.length_gate(chosen, limit=LEN_LIMIT)
    n_ok = sum(1 for r in done if (r.get("score") or {}).get("bucket") == "success")
    p, lo, hi = wilson(n_ok, len(done))
    primary = gate_verdict(n_ok, len(done), gate_len.get("median_tokens_to_answer"))
    lines = ["# Round-2 teacher pilot 2 report", "",
             "Model: thinkingmachines/Inkling-2-Small. 60 attempts (30 plain+gate-check + 30 hint+gate-check) on seeds 200000-200019.",
             "Teacher change: before the final CLAIM, write one compact table of already-observed I/O rows and verify the chosen gate; revise if needed. One table only, no re-walk.",
             "Selection: correct, then no second pass, then shortest; fallback seeds listed below.",
             "Gates: GO to a full-run proposal if solve >= 35% AND median accepted length <= 1100; STOP if solve < 20%; otherwise middle band.",
             "Watch item: L4-style claim assembly (failure_kind claim_assembly_*).", ""]
    lines.append("## Gate verdict")
    lines.append(f"- Trajectories recorded: {len(done)}. Scorer success: {n_ok}/{len(done)}"
                 + (f" rate={p} Wilson95=[{lo}, {hi}]" if p is not None else ""))
    lines.append(f"- Primary: {primary}")
    lines.append(f"- Length (accepted n={gate_len['n_accepted']}, median tokens-to-answer={gate_len['median_tokens_to_answer']}, limit {gate_len['limit']}): **{gate_len['flag']}**")
    lines.append(f"- Fallback seeds (no clean correct trace; kept a second-pass correct one): {fallback or 'none'}")
    lines.append("")
    lines.append("## Solve rate per arm (Wilson 95%)")
    for name, xs in arms.items():
        k = sum(1 for r in xs if (r.get("score") or {}).get("bucket") == "success")
        pp, llo, hhi = wilson(k, len(xs))
        lines.append(f"- {name}: {k}/{len(xs)}" + (f" rate={pp} Wilson95=[{llo}, {hhi}]" if pp is not None else ""))
    lines.append("")
    lines.append("## Median accepted length (selected traces)")
    lines.append(f"- overall: n={gate_len['n_accepted']} median={gate_len['median_tokens_to_answer']}")
    for name, xs in (("plain_gc", arms["plain_gc"]), ("hint_gc", arms["hint_gc"])):
        ch, _ = F.select_per_seed(xs)
        g = F.length_gate(ch, limit=LEN_LIMIT)
        lines.append(f"- {name}: n={g['n_accepted']} median={g['median_tokens_to_answer']} flag={g['flag']}")
    lines.append("")
    if p1 is None and os.path.isdir(P1_DIR):
        try:
            p1 = load_p1()
        except Exception:
            p1 = {}
    lines.append("## Paired comparison with pilot 1")
    if p1:
        plines, _ = _paired_lines(done, p1)
        lines.extend(plines)
    else:
        lines.append("- pilot 1 records not available")
    lines.append("")
    def turns_of(xs):
        return [t for r in xs for t in r.get("turns") or []]
    lines.append("## Tokens")
    for name, xs in arms.items():
        per_turn = [t.get("n_tokens") or 0 for t in turns_of(xs)]
        per_traj = [sum(t.get("n_tokens") or 0 for t in r.get("turns") or []) for r in xs]
        tta = [r["tokens_to_answer"] for r in xs if r.get("tokens_to_answer") is not None]
        lines.append(f"- {name} per turn: {_summ(per_turn)}")
        lines.append(f"- {name} per trajectory: {_summ(per_traj)}")
        lines.append(f"- {name} tokens-to-answer (turns through first CLAIM): {_summ(tta)}")
    lines.append("")
    lines.append("## Second pass")
    for name, xs in arms.items():
        appl = [r for r in xs if (r.get("second_pass") or {}).get("applies")]
        spn = sum(1 for r in appl if r["second_pass"].get("second_pass"))
        fw = sum(1 for r in appl if r["second_pass"].get("full_walk"))
        lines.append(f"- {name}: applies {len(appl)}/{len(xs)}; full walk {fw}/{len(appl) or 0}; second_pass {spn}/{len(appl) or 0}")
    if chosen:
        acc_sp = sum(1 for r in chosen.values() if (r.get("second_pass") or {}).get("second_pass"))
        lines.append(f"- among accepted (selected) traces: second_pass {acc_sp}/{len(chosen)}")
    lines.append("")
    loop_turns = sum(1 for t in turns_of(done) if F.loop_turn(t))
    loop_traj = sum(1 for r in done if any(F.loop_turn(t) for t in r.get("turns") or []))
    n_turns = len(turns_of(done))
    solved = [r for r in done if (r.get("score") or {}).get("bucket") == "success"]
    calls_ok = [r.get("calls_used", 0) for r in solved]
    lines.append("## Loops and calls")
    lines.append(f"- loop rate: {loop_turns}/{n_turns} turns; {loop_traj}/{len(done)} trajectories with >= 1 looping turn")
    lines.append(f"- calls per solve: {_summ(calls_ok)}")
    lines.append("")
    kinds = {}
    for r in done:
        k = r.get("failure_kind") or F.failure_kind(r)
        kinds[k] = kinds.get(k, 0) + 1
    ca = sum(v for k, v in kinds.items() if str(k).startswith("claim_assembly_"))
    lines.append("## Failure buckets")
    lines.append(f"- counts: {kinds}")
    lines.append(f"- watch item, L4-style claim assembly (wrong_circuit with a parseable CLAIM): {ca}/{len(done)}")
    lines.append("")
    lats = [t.get("latency") for t in turns_of(done) if t.get("latency") is not None]
    lines.append("## Latency and errors")
    lines.append(f"- per-turn latency seconds: {_summ(lats)}")
    lines.append(f"- rate-limit hits (HTTP 429): {getattr(sp, 'rl', 'n/a')}; stop reason: {getattr(sp, 'stop', None)}; transport errors: {getattr(sp, 'errs', 'n/a')}")
    empty = sum(1 for t in turns_of(done) if t.get("empty_reasoning"))
    lines.append(f"- empty-reasoning turns: {empty}/{n_turns}")
    lines.append("")
    tally = sum((t.get("cost_tally") or 0) for t in turns_of(done))
    api_c = [t.get("cost_api") for t in turns_of(done) if t.get("cost_api") is not None]
    lines.append("## Spend")
    lines.append(f"- empirical tally (pilot-1 usage.cost rates x usage tokens): ${tally:.4f}")
    lines.append(f"- sum of per-response usage.cost: ${sum(api_c):.4f} over {len(api_c)} turns" if api_c else
                 "- sum of per-response usage.cost: not present on these records")
    lines.append(f"- Spend.total after settlements: ${sp.total:.4f}" if sp is not None else
                 "- Spend.total: n/a (report rebuilt offline)")
    lines.append(f"- guard: ${GUARD:.2f}; stop before any reserved call could pass this (rates from pilot-1 usage.cost, not the price list)")
    lines.append(f"- balance before: {balance_before}")
    lines.append(f"- balance after: {balance_after}")
    lines.append("")
    def cond(r, n=400):
        th = " | ".join(split_resp(t["text"])[0].replace("\n", " ")[:200] for t in r.get("turns") or [])
        ans = ((r.get("final") or {}).get("answer") or "")[:n]
        return (f"seed={r.get('seed')} arm={r.get('arm')} hint={r.get('hint')} attempt={r.get('attempt')} "
                f"bucket={((r.get('score') or {}).get('bucket'))} kind={r.get('failure_kind')} "
                f"tta={r.get('tokens_to_answer')} second_pass={r.get('second_pass')}\n"
                f"  thinking: {th[:500]}\n  answer: {ans}")
    ok_one = next((r for r in done if (r.get("score") or {}).get("bucket") == "success"), None)
    bad_one = next((r for r in done if (r.get("score") or {}).get("bucket") != "success"), None)
    lines.append("## Examples")
    lines.append("### Solved" if ok_one else "### Solved: none")
    if ok_one:
        lines.append(cond(ok_one))
    lines.append("### Failed" if bad_one else "### Failed: none")
    if bad_one:
        lines.append(cond(bad_one))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")
    return path, gate_len, primary, fallback


def dryrun(seeds=(200000, 200019), path=None):
    """Render teacher system + first_prompt for 2 seeds, both arms. No network, no key."""
    path = path or os.path.join(OUT, "DRYRUN_PROMPTS.md")
    os.makedirs(OUT, exist_ok=True)
    lines = ["# Pilot 2 dry run — rendered prompts (no network)", "",
             f"Model (not called): {MODEL}. Seeds: {list(seeds)}.",
             "Teacher system messages are not part of the eval transcript (`msgs`).", ""]
    rendered = []
    for s in seeds:
        t, g = make_target(s)
        user = first_prompt(t, LIMIT, ROUNDS)
        # ground truth is computed by make_target but MUST NOT appear in the rendered prompt
        for hint in (False, True):
            sys_t = system_msg(hint)
            arm = arm_name(hint)
            att = 1
            pair = paired_with_p1(s, hint, att)
            block = [f"## seed={s} arm={arm} attempt={att}  paired_with_p1={pair}",
                     "### system (teacher-only)", sys_t, "",
                     "### user (first_prompt, same as eval)", user, ""]
            lines.extend(block)
            rendered.append({"seed": s, "arm": arm, "hint": hint, "attempt": att,
                             "system": sys_t, "user": user, "paired_with_p1": pair,
                             "target_output_in_user_only": t["target_output"]})
        # also show the attempt-2 slot that this seed actually has
        hint2 = s >= 200010
        sys_t = system_msg(hint2)
        user = first_prompt(t, LIMIT, ROUNDS)
        pair = paired_with_p1(s, hint2, 2)
        lines.extend([f"## seed={s} arm={arm_name(hint2)} attempt=2  paired_with_p1={pair}",
                      "### system (teacher-only)", sys_t, "",
                      "### user (first_prompt, same as eval)", user, ""])
        rendered.append({"seed": s, "arm": arm_name(hint2), "hint": hint2, "attempt": 2,
                         "system": sys_t, "user": user, "paired_with_p1": pair})
    open(path, "w").write("\n".join(lines) + "\n")
    return path, rendered


def selftest():
    global OUT
    os.makedirs(OUT + "_selftest", exist_ok=True)
    OUT = OUT + "_selftest"
    walk = " ".join(format(i, "08b") for i in range(8))
    def fake(body):
        msgs = body["messages"]
        assert msgs[0]["role"] == "system", "system message missing"
        assert "one compact table" in msgs[0]["content"]
        assert body["model"] == MODEL
        last = msgs[-1]["content"]
        n = sum(len(m["content"]) for m in msgs)
        hint = HINT[:20] in msgs[0]["content"]
        if hint:
            assert "The only table you write is the single pre-CLAIM" in msgs[0]["content"]
        else:
            assert HINT[:20] not in msgs[0]["content"]
        if "Results" not in last:
            txt, th = ('CALL read_activations {"layer": "L1", "inputs": '
                       '["00000000","00000001","00000010","00000011",'
                       '"00000100","00000101","00000110","00000111"]}'), "need a table"
        else:
            th = walk if hint else (walk + " again " + " ".join(format(i, "08b") for i in range(4)))
            # include one compact table in thinking, then CLAIM first in content
            th = th + "\n" + "\n".join(f"{format(i,'08b')}  0" for i in range(8)) + "\ngate ok"
            txt = "CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0"
        pt = int(n / 3)
        ct = 30 + len(th.split())
        return {"id": "x", "choices": [{"message": {"content": txt, "reasoning": th}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "cost": emp_tally(pt, ct)}}
    items = plan()
    assert len(items) == 60, len(items)
    assert sum(1 for s, h, a in items if h) == 30 and sum(1 for s, h, a in items if not h) == 30
    assert [(s, h, a) for s, h, a in items if a == 2 and not h] == [(s, False, 2) for s in P2_SEEDS[:10]]
    assert [(s, h, a) for s, h, a in items if a == 2 and h] == [(s, True, 2) for s in P2_SEEDS[10:]]
    assert all(paired_with_p1(s, h, a) is None for s, h, a in items if h and a == 2)
    assert all(paired_with_p1(s, h, a) == ("hint" if h else "plain", a) for s, h, a in items if not (h and a == 2))
    print("selftest plan: 60 items, 30/30, mapping OK")

    # reservation uses empirical rates, not the list price
    msgs = [{"role": "user", "content": "x" * 1000}]
    w = worst_cost(msgs, False)
    list_w = (len(system_msg(False)) + 1000) / 2.5 * 0.15e-6 + MAX_TOKENS * 0.50e-6
    assert abs(w - list_w) > 1e-6, (w, list_w)
    assert w > 0 and w < 0.05, w
    print(f"selftest reservation: worst=${w:.5f} (list-price formula would be ${list_w:.5f})")

    # gates
    assert gate_verdict(11, 60, 800).startswith("STOP")
    assert "middle" in gate_verdict(12, 60, 800)
    assert "middle" in gate_verdict(20, 60, 800)
    assert "middle" in gate_verdict(21, 60, 1101)
    assert gate_verdict(21, 60, 1100).startswith("GO")
    assert gate_verdict(21, 60, None).startswith("middle")
    print("selftest gates: STOP / middle / GO thresholds OK")

    sp, done = run_all("k", fake, items[:6])
    print("selftest: trajectories", len(done), "spend $%.5f" % sp.total, "stop", sp.stop,
          "statuses", sorted({d["status"] for d in done}),
          "buckets", sorted({(d.get("score") or {}).get("bucket") for d in done}),
          "arms", sorted({d.get("arm") for d in done}))
    print("selftest annotate: tta", [d.get("tokens_to_answer") for d in done],
          "second_pass", [d.get("second_pass", {}).get("second_pass") for d in done],
          "kinds", sorted({d.get("failure_kind") for d in done}))
    # fake p1 for paired section
    p1 = {}
    for d in done:
        p1[("hint" if d["hint"] else "plain", d["seed"], d["attempt"])] = {
            "seed": d["seed"], "hint": d["hint"], "attempt": d["attempt"],
            "score": {"bucket": "wrong_circuit"}, "failure_kind": "claim_assembly_wrong_gate",
            "tokens_to_answer": 1000, "turns": []}
    path, gate_len, primary, fb = write_report(done, sp, path=os.path.join(OUT, "PILOT2_REPORT.md"), p1=p1)
    print("selftest report:", path, "primary:", primary, "length gate:", gate_len, "fallback:", fb)

    sp2, done2 = run_all("k", fake, plan(), guard=0.003)
    print("guard test: guard $0.003 -> trajectories started", len(done2), "stop reason:", sp2.stop,
          "spend $%.5f" % sp2.total)
    assert sp2.stop and "guard" in (sp2.stop or ""), sp2.stop
    assert len(done2) < 60

    dpath, rendered = dryrun(path=os.path.join(OUT, "DRYRUN_PROMPTS.md"))
    assert len(rendered) >= 4
    assert any(r["arm"] == "plain_gc" and "one compact table" in r["system"] and HINT[:20] not in r["system"] for r in rendered)
    assert any(r["arm"] == "hint_gc" and HINT[:20] in r["system"] and "one compact table" in r["system"] for r in rendered)
    print("selftest dryrun:", dpath, "rendered", len(rendered), "prompts")
    return 0


def _print_cost():
    proj = project_cost()
    print("Pilot 2 cost projection (no network; from pilot-1 usage.cost + table overhead)")
    print(f"  mapped slots: {proj['n_slots']} (missing {proj['missing'] or 'none'})")
    print(f"  baseline (pilot-1 usage.cost on mapped/proxy slots): ${proj['baseline_usage_cost']:.4f}")
    print(f"    plain+gc slots: ${proj['plain_sum']:.4f}; hint+gc slots: ${proj['hint_sum']:.4f}")
    print(f"    hint+gc att2 uses that seed's pilot-1 hint att1 as proxy (no p1 hint att2)")
    print(f"  table overhead: {proj['table_rows_assumed']} rows * 12 + 80 = {proj['table_tokens']} toks/traj")
    print(f"    * 60 * EMP_OUT ${proj['emp_out']:.6e} = ${proj['table_overhead']:.4f}")
    print(f"  expected: ${proj['expected']:.4f}")
    print(f"  p90-slots + table: ${proj['p90_slots_plus_table']:.4f}")
    print(f"  arm-max + table: ${proj['armmax_plus_table']:.4f}")
    print(f"  guard: ${proj['guard']:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        rc = selftest()
        print("---")
        sys.path[:0] = ["round2"]
        import r2_filter
        sys.exit(r2_filter._unit_tests() or rc)
    if cmd == "dryrun":
        path, rendered = dryrun()
        print("wrote", path)
        for r in rendered:
            print(f"  seed={r['seed']} arm={r['arm']} att={r['attempt']} paired={r['paired_with_p1']} "
                  f"system_chars={len(r['system'])} user_chars={len(r['user'])}")
        sys.exit()
    if cmd == "cost":
        _print_cost(); sys.exit()
    if cmd == "report":
        recs = load_saved()
        path, gate_len, primary, fb = write_report(recs)
        print("wrote", path, "n", len(recs), "primary:", primary, "length gate:", gate_len, "fallback:", fb)
        sys.exit()
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        sys.exit("OPENROUTER_API_KEY not set: stopping (no key search, no auth loop).")
    if cmd == "balance":
        c = http("/credits", key); k = http("/key", key)
        print(json.dumps({"credits": c.get("data"),
                          "key": {x: (k.get("data") or {}).get(x)
                                  for x in ("usage", "limit", "limit_remaining", "is_free_tier")}}, indent=1))
    elif cmd == "run":
        sp, done = run_all(key)
        path, gate_len, primary, fb = write_report(done, sp, path=os.path.join(OUT, "PILOT2_REPORT.md"))
        print("done", len(done), "tally $%.4f" % sp.total, "stop", sp.stop, "rate-limit hits", sp.rl)
        print("report", path, "primary:", primary, "length gate:", gate_len, "fallback:", fb)
    else:
        sys.exit(__doc__)

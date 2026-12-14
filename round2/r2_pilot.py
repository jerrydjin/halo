#!/usr/bin/env python3
"""Round-2 teacher PILOT driver (thinkingmachines/Inkling-2-Small via OpenRouter). Run from /workspace/halo-staging.
  python3 round2/r2_pilot.py balance            -> read-only GET /credits and /key, prints balance/usage (never the key)
  python3 round2/r2_pilot.py run                -> 60 attempts (40 plain: 2 per seed; 20 hint: 1 per seed) on seeds 200000-200019
  python3 round2/r2_pilot.py report             -> rebuild PILOT_REPORT.md from saved traj_*.json (no API)
  python3 round2/r2_pilot.py selftest           -> no network: fake transport, spend guard, then filter unit tests
Key: env OPENROUTER_API_KEY only (never printed, never written). Spend guard: stop before any call whose worst case would push cumulative spend over $0.60.
Driver never reads the target/env metadata for prompting: the model sees only first_prompt() and tool results (same transcript as eval).
Each saved record includes tokens_to_answer and second_pass (round2/r2_second_pass.py). Report includes the secondary length gate and claim-assembly bucket."""
import json, os, sys, time, threading, urllib.request, urllib.error, statistics as st, glob, math
sys.path[:0] = ["interp", "scripts", "round2"]
from toy import make_target
from tools import InterpEnv
from iprotocol import first_prompt, results_msg, parse_calls, parse_claim, split_resp, TOOL_ROUNDS
from scorer import score
import r2_filter as F
import r2_second_pass as SP

MODEL, URL = "thinkingmachines/inkling-2-small", "https://openrouter.ai/api/v1"
PIN, POUT = 0.15e-6, 0.50e-6          # $/token (OpenRouter list price, 5 Dec)
MAX_TOKENS, ROUNDS, LIMIT, TEMP, EFFORT = 3072, 4, 24, 1.0, "low"
GUARD, CONC, CHARS_PER_TOK = 0.60, 4, 2.5   # input estimate is deliberately pessimistic (2.5 chars/token)
HINT = ("Be brief. Think in a few short lines per turn, do not write out tables of inputs or outputs, "
        "and begin your final message with the CLAIM block.")
OUT = "round2/pilot"


class Spend:
    def __init__(self, guard): self.g, self.total, self.lock, self.stop, self.errs, self.rl = guard, 0.0, threading.Lock(), None, 0, 0
    def reserve(self, worst):
        with self.lock:
            if self.stop: return False
            if self.total + worst > self.g: self.stop = f"guard: ${self.total:.4f} + worst ${worst:.4f} > ${self.g}"; return False
            self.total += worst; return True          # pessimistic reservation, corrected on completion
    def settle(self, worst, actual):
        with self.lock: self.total += actual - worst


def http(path, key, body=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r: return json.loads(r.read())


def api_call(msgs, key, sp, hint, transport=None):
    est_in = sum(len(m["content"]) for m in msgs) / CHARS_PER_TOK
    worst = est_in * PIN + MAX_TOKENS * POUT
    if not sp.reserve(worst): return None
    body = {"model": MODEL, "messages": ([{"role": "system", "content": HINT}] if hint else []) + msgs, "temperature": TEMP,
            "max_tokens": MAX_TOKENS, "reasoning": {"effort": EFFORT}, "usage": {"include": True}}
    t0 = time.time(); fails = 0
    while True:
        try:
            r = (transport or (lambda b: http("/chat/completions", key, b)))(body); break
        except urllib.error.HTTPError as e:
            if e.code == 429: sp.rl += 1
            fails += 1
            if fails >= 2 or e.code not in (429, 500, 502, 503, 504):
                sp.settle(worst, 0.0); sp.errs += 1
                if sp.errs >= 3 or e.code in (401, 402, 403): sp.stop = f"HTTP {e.code} (errs {sp.errs}); stopping, no retry storm"
                return {"error": e.code, "latency": time.time() - t0}
            time.sleep(5 * fails)
        except Exception as e:
            sp.settle(worst, 0.0); sp.errs += 1
            if sp.errs >= 3: sp.stop = f"transport errors x{sp.errs}: {type(e).__name__}"
            return {"error": type(e).__name__, "latency": time.time() - t0}
    u = r.get("usage") or {}; ch = r["choices"][0]; m = ch["message"]
    cost = u.get("cost")
    tally = (u.get("prompt_tokens", 0)) * PIN + (u.get("completion_tokens", 0)) * POUT
    sp.settle(worst, cost if cost is not None else tally)
    reasoning = m.get("reasoning") or ""
    if not reasoning and m.get("reasoning_details"):
        reasoning = "".join(d.get("text", "") or d.get("summary", "") for d in m["reasoning_details"])
    return {"id": r.get("id"), "content": m.get("content") or "", "reasoning": reasoning, "finish": ch.get("finish_reason"),
            "usage": u, "cost_api": cost, "cost_tally": tally, "latency": time.time() - t0, "completion_tokens": u.get("completion_tokens", 0),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}


def run_traj(seed, hint, attempt, key, sp, transport=None):
    t, g = make_target(seed); env = InterpEnv(t, LIMIT)
    msgs = [{"role": "user", "content": first_prompt(t, LIMIT, ROUNDS)}]       # only target_output is in the prompt
    rec = {"seed": seed, "hint": hint, "attempt": attempt, "msgs": None, "turns": [], "calls": [], "final": None, "status": "ok"}
    for rnd in range(ROUNDS + 1):
        r = api_call(msgs, key, sp, hint, transport)
        if r is None: rec["status"] = "stopped_by_guard"; break
        if "error" in r: rec["status"] = f"error_{r['error']}"; rec["calls"].append(r); break
        text = ("<|message_model|><|content_thinking|>" + r["reasoning"] + "<|end_message|><|message_model|><|content_text|>" + r["content"] + "<|end_message|>")
        th, ans, left = split_resp(text)
        n_tok = r["completion_tokens"]; fin = r["finish"] == "stop"
        rec["turns"].append({"round": rnd, "text": text, "n_tokens": n_tok, "reasoning_tokens": r["reasoning_tokens"], "finished": fin, "finish_reason": r["finish"],
                             "left_thinking": left and bool(r["reasoning"]), "latency": r["latency"], "cost_api": r["cost_api"], "cost_tally": r["cost_tally"],
                             "empty_reasoning": not r["reasoning"]})
        calls = parse_calls(ans) if rnd < ROUNDS else []
        claim = parse_claim(ans)
        if rnd == ROUNDS or (not calls and claim is not None):
            rec["final"] = {"round": rnd, "answer": ans, "claim": claim, "left_thinking": left, "finished": fin, "n_tokens": n_tok}; break
        res = [(tool, a, env.call(tool, a) if "__unparsed__" not in a else 'ERROR: arguments are not valid JSON; write CALL <tool> {"key": value}. Not counted.') for tool, a in calls]
        msgs = msgs + [{"role": "assistant", "content": ans.strip() or "(no response)"}, {"role": "user", "content": results_msg(res, env.used, LIMIT, ROUNDS - rnd - 1)}]
    rec["msgs"] = msgs; rec["ledger"] = env.ledger; rec["calls_used"] = env.used
    if rec["final"] is None: rec["final"] = {"round": len(rec["turns"]) - 1, "answer": "", "claim": None, "left_thinking": False, "finished": False, "n_tokens": 0}
    rec["score"] = score(t, g, rec)
    F.annotate(rec)
    json.dump(rec, open(f"{OUT}/traj_{seed}_{'hint' if hint else 'plain'}_{attempt}.json", "w"))
    return rec


def plan():
    seeds = json.load(open("round2/r2_seeds.json"))["pilot"]
    return [(s, False, a) for s in seeds for a in (1, 2)] + [(s, True, 1) for s in seeds]


def run_all(key, transport=None, items=None, guard=GUARD):
    os.makedirs(OUT, exist_ok=True)
    sp = Spend(guard); items = items or plan(); done = []; lk = threading.Lock(); q = list(items)
    def worker():
        while True:
            with lk:
                if not q or sp.stop: return
                it = q.pop(0)
            done.append(run_traj(*it, key, sp, transport))
    th = [threading.Thread(target=worker) for _ in range(CONC)]; [x.start() for x in th]; [x.join() for x in th]
    return sp, done


def wilson(k, n):
    if not n: return (None, None, None)
    p = k / n; z = 1.96
    d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(p, 3), round((c - h) / d, 3), round((c + h) / d, 3))


def _pct(xs, p):
    if not xs: return None
    s = sorted(xs); return s[min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))]


def _summ(xs):
    if not xs: return "n=0"
    return f"n={len(xs)} median={st.median(xs):.1f} p90={_pct(xs, 90):.1f} mean={st.mean(xs):.1f}"


def write_report(done, sp=None, balance_before=None, balance_after=None, path=None):
    path = path or os.path.join(OUT, "PILOT_REPORT.md")
    arms = {"plain": [r for r in done if not r.get("hint")], "hint": [r for r in done if r.get("hint")], "pooled": list(done)}
    chosen, fallback = F.select_per_seed(done)
    gate_len = F.length_gate(chosen)
    n_ok = sum(1 for r in done if (r.get("score") or {}).get("bucket") == "success")
    p, lo, hi = wilson(n_ok, len(done))
    primary = "STOP round 2 (scorer success < 15%)" if (len(done) and (n_ok / len(done) < 0.15)) else (
        "eligible to proceed (success >= 30%)" if (len(done) and n_ok / len(done) >= 0.30) else
        "15-30%: k=3 + a reference teacher would need a new approval" if done else "no trajectories")
    lines = ["# Round-2 teacher pilot report", "",
             "Model: thinkingmachines/Inkling-2-Small. 60-attempt design (40 plain + 20 hint) on seeds 200000-200019.",
             "Second-pass and tokens-to-answer: see round2/r2_second_pass.py (adaptation of ladder/second_pass.py).",
             "Selection: correct, then no second pass, then shortest; fallback seeds listed below.",
             "Primary gate (unchanged): pooled scorer success < 15% => STOP round 2. Secondary: median tokens-to-answer of accepted traces > 900 => flag 'rethink length target'.",
             "Watch item: L4-style claim assembly (failure_kind claim_assembly_*).", ""]
    lines.append(f"## Gate verdict")
    lines.append(f"- Trajectories recorded: {len(done)}. Scorer success: {n_ok}/{len(done)}" + (f" rate={p} Wilson95=[{lo}, {hi}]" if p is not None else ""))
    lines.append(f"- Primary: {primary}")
    lines.append(f"- Secondary (accepted n={gate_len['n_accepted']}, median tokens-to-answer={gate_len['median_tokens_to_answer']}, limit {gate_len['limit']}): **{gate_len['flag']}**")
    lines.append(f"- Fallback seeds (no clean correct trace; kept a second-pass correct one): {fallback or 'none'}")
    lines.append("")
    lines.append("## Solve rate per arm (Wilson 95%)")
    for name, xs in arms.items():
        k = sum(1 for r in xs if (r.get("score") or {}).get("bucket") == "success")
        p, lo, hi = wilson(k, len(xs))
        lines.append(f"- {name}: {k}/{len(xs)}" + (f" rate={p} Wilson95=[{lo}, {hi}]" if p is not None else ""))
    lines.append("")
    def turns_of(xs): return [t for r in xs for t in r.get("turns") or []]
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
    ca = sum(v for k, v in kinds.items() if k.startswith("claim_assembly_"))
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
    lines.append(f"- local tally (price list x usage tokens): ${tally:.4f}")
    lines.append(f"- sum of per-response usage.cost: ${sum(api_c):.4f} over {len(api_c)} turns" if api_c else "- sum of per-response usage.cost: not present on these records")
    lines.append(f"- Spend.total after settlements: ${sp.total:.4f}" if sp is not None else "- Spend.total: n/a (report rebuilt offline)")
    lines.append(f"- balance before: {balance_before}")
    lines.append(f"- balance after: {balance_after}")
    lines.append("")
    def cond(r, n=400):
        th = " | ".join(split_resp(t["text"])[0].replace("\n", " ")[:200] for t in r.get("turns") or [])
        ans = ((r.get("final") or {}).get("answer") or "")[:n]
        return f"seed={r.get('seed')} hint={r.get('hint')} attempt={r.get('attempt')} bucket={((r.get('score') or {}).get('bucket'))} kind={r.get('failure_kind')} tta={r.get('tokens_to_answer')} second_pass={r.get('second_pass')}\n  thinking: {th[:500]}\n  answer: {ans}"
    ok_one = next((r for r in done if (r.get("score") or {}).get("bucket") == "success"), None)
    bad_one = next((r for r in done if (r.get("score") or {}).get("bucket") != "success"), None)
    lines.append("## Examples")
    lines.append("### Solved" if ok_one else "### Solved: none")
    if ok_one: lines.append(cond(ok_one))
    lines.append("### Failed" if bad_one else "### Failed: none")
    if bad_one: lines.append(cond(bad_one))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")
    return path, gate_len, primary, fallback


def load_saved(folder=None):
    folder = folder or OUT
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, "traj_*.json"))):
        r = json.load(open(p))
        if "second_pass" not in r or "tokens_to_answer" not in r or "failure_kind" not in r:
            F.annotate(r)
        recs.append(r)
    return recs


def selftest():
    global OUT
    os.makedirs(OUT + "_selftest", exist_ok=True)
    OUT = OUT + "_selftest"
    tables = "\n".join(f"{format(i,'08b')}: 0.0 1.0" for i in range(8))
    walk = " ".join(format(i, "08b") for i in range(8))
    def fake(body):
        last = body["messages"][-1]["content"]
        n = sum(len(m["content"]) for m in body["messages"])
        if "Results" not in last:
            txt, th = "CALL read_activations {\"layer\": \"L1\", \"inputs\": [\"00000000\",\"00000001\",\"00000010\",\"00000011\",\"00000100\",\"00000101\",\"00000110\",\"00000111\"]}", "need a table"
        else:
            # one arm walks once; the other walks then rereferences 4 rows (second pass)
            hint = any(m.get("role") == "system" for m in body["messages"])
            th = walk if hint else (walk + " again " + " ".join(format(i, "08b") for i in range(4)))
            txt = "CLAIM\noutput: y0\ncomponents: L1.0, L2.0\nfunction: f0 AND f1\nablation_effect: 1.0"
        return {"id": "x", "choices": [{"message": {"content": txt, "reasoning": th}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": int(n / 3), "completion_tokens": 30 + len(th.split()), "cost": int(n / 3) * PIN + (30 + len(th.split())) * POUT}}
    sp, done = run_all("k", fake, plan()[:6])
    print("selftest: trajectories", len(done), "spend $%.5f" % sp.total, "stop", sp.stop,
          "statuses", sorted({d["status"] for d in done}), "buckets", sorted({(d.get("score") or {}).get("bucket") for d in done}))
    print("selftest annotate: tta", [d.get("tokens_to_answer") for d in done],
          "second_pass", [d.get("second_pass", {}).get("second_pass") for d in done],
          "applies", [d.get("second_pass", {}).get("applies") for d in done],
          "kinds", sorted({d.get("failure_kind") for d in done}))
    path, gate_len, primary, fb = write_report(done, sp, path=os.path.join(OUT, "PILOT_REPORT.md"))
    print("selftest report:", path, "primary:", primary, "length gate:", gate_len, "fallback:", fb)
    sp, done2 = run_all("k", fake, plan(), guard=0.003)
    print("guard test: guard $0.003 -> trajectories started", len(done2), "stop reason:", sp.stop, "spend $%.5f" % sp.total)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
        print("---")
        sys.path[:0] = ["round2"]
        import r2_filter
        sys.exit(r2_filter._unit_tests())
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if cmd == "report":
        recs = load_saved()
        path, gate_len, primary, fb = write_report(recs)
        print("wrote", path, "n", len(recs), "primary:", primary, "length gate:", gate_len, "fallback:", fb); sys.exit()
    if not key: sys.exit("OPENROUTER_API_KEY not set: stopping (no key search, no auth loop).")
    if cmd == "balance":
        c = http("/credits", key); k = http("/key", key)
        print(json.dumps({"credits": c.get("data"), "key": {x: (k.get("data") or {}).get(x) for x in ("usage", "limit", "limit_remaining", "is_free_tier")}}, indent=1))
    elif cmd == "run":
        sp, done = run_all(key)
        path, gate_len, primary, fb = write_report(done, sp, path=os.path.join(OUT, "PILOT_REPORT.md"))
        print("done", len(done), "tally $%.4f" % sp.total, "stop", sp.stop, "rate-limit hits", sp.rl)
        print("report", path, "primary:", primary, "length gate:", gate_len, "fallback:", fb)
    else: sys.exit(__doc__)

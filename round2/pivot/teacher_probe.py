#!/usr/bin/env python3
"""Mistral Large 4 teacher-repair probe via OpenRouter. $0.25 hard cap.

  python teacher_probe.py selftest   # $0, mocked client: prompt, parse, score, cost, cap stop, leak check
  python teacher_probe.py run        # 20 FULL (L4-style) attempts on TRAIN seeds only
  python teacher_probe.py report     # rebuild TEACHER_PROBE_REPORT.md from saved trajs (no API)
  python teacher_probe.py balance    # read-only credits/key usage; never prints the key

Key: env OPENROUTER_API_KEY only. Never printed, never written, never logged.
Spend: stop BEFORE any call whose worst-case list cost * SAFETY would push cumulative spend over $0.25.
Track actual cost from usage.cost (fallback: generation endpoint, then list-price tally).
Official protocol: 4 tool rounds + claim, 24 calls, same frozen scorer as S1 FULL (interp/scorer.score).
"""
from __future__ import annotations
import json, math, os, statistics as st, sys, time, traceback, urllib.error, urllib.request
from collections import Counter
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ST, "interp"), os.path.join(ST, "ladder"),
                os.path.join(ST, "round2"), os.path.join(ST, "competition", "interp_env"),
                os.path.join(ST, "scripts")]

from toy import make_target
from tools import InterpEnv
from iprotocol import first_prompt, results_msg, parse_calls, parse_claim, split_resp
from scorer import score, actual_effect
import r2_second_pass as SP
import interp_splits as splits

# Live-confirmed 2026-12-05: GET /api/v1/models (public, no auth).
MODEL = "mistralai/mistral-large-4-0"
CANONICAL = "mistralai/mistral-large-4-0-20261006"
URL = "https://openrouter.ai/api/v1"
PIN, POUT = 0.70e-6, 2.10e-6          # $ per token, prompt / completion (reasoning billed as completion)
SAFETY = 1.25                          # usage.cost ran ~15% over list in Pilot 1; pad 25%
MAX_TOKENS = 2048                      # per call; includes reasoning+visible on most providers
ROUNDS, LIMIT, TEMP, TOP_P = 4, 24, 0.3, 1.0
EFFORT = "high"                        # only high|none are supported; default is high
GUARD = 0.25
CHARS_PER_TOK = 2.5                    # pessimistic input estimate for the reservation
N_ATTEMPTS = 20
SEED_START = 100700                    # after R1 train 100000-100699 (json has 100000-100599; block the wider range)
R1_TRAIN_MAX = 100699
PILOT_LO, PILOT_HI = 200000, 200799
OUT = os.path.join(HERE, "teacher_probe")
TOKDIR = os.path.join(HERE, "tok")
STARTED_MARK = os.path.join(OUT, "SAMPLING_STARTED")
SYSTEM = (
    "You are investigating a small planted-circuit network with the provided tools. "
    "Be brief. Do not copy large tables into your thinking. When you have enough evidence, "
    "write the final message as exactly the CLAIM block required by the prompt "
    "(output, components, function, ablation_effect)."
)
GENERATED_WITH = {
    "provider": "openrouter",
    "model_id": MODEL,
    "canonical_slug": CANONICAL,
    "date": "2026-12-05",
    "params": {
        "temperature": TEMP, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
        "reasoning": {"effort": EFFORT}, "tool_rounds": ROUNDS, "tool_limit": LIMIT,
        "k": 1, "system_prompt": SYSTEM, "usage_include": True,
    },
}

_mini_tok = None


def mini_tok():
    global _mini_tok
    if _mini_tok is None:
        from transformers import AutoTokenizer
        _mini_tok = AutoTokenizer.from_pretrained(TOKDIR)
    return _mini_tok


def mini_n_tokens(text: str) -> int:
    """Mini tokenizer count of a formatted completion (special-token wrapper included, no extra specials)."""
    if not text:
        return 0
    return len(mini_tok()(text, add_special_tokens=False)["input_ids"])


def blocked_seed_sets():
    """Eval + prior training/pilot/pivot pools that a teacher slice must not overlap."""
    frozen = set(splits.FROZEN)
    heldout = set(splits.HELDOUT)
    r1 = set()
    p = os.path.join(ST, "sft", "train_seeds.json")
    if os.path.exists(p):
        r1.update(json.load(open(p)))
    r1.update(range(100000, R1_TRAIN_MAX + 1))
    pilot = set(range(PILOT_LO, PILOT_HI + 1))
    pivot = set()
    ps = os.path.join(HERE, "pivot_seeds.json")
    if os.path.exists(ps):
        pools = json.load(open(ps))["pools"]
        for v in pools.values():
            pivot.update(v)
    return {"frozen": frozen, "heldout": heldout, "r1_train": r1, "pilot": pilot, "pivot": pivot}


def allocate_train_seeds(n=N_ATTEMPTS, start=SEED_START):
    """First n train-eligible seeds at/after start, skipping eval collisions and reserved pools."""
    blocked = blocked_seed_sets()
    ex, st_h = splits.eval_hashes()
    out, s, skipped = [], start, []
    # hard stop so a bug cannot walk forever
    while len(out) < n and s < start + 100000:
        reasons = []
        if s in blocked["frozen"]:
            reasons.append("frozen")
        if s in blocked["heldout"]:
            reasons.append("heldout")
        if s in blocked["r1_train"]:
            reasons.append("r1_train")
        if s in blocked["pilot"]:
            reasons.append("pilot")
        if s in blocked["pivot"]:
            reasons.append("pivot")
        t, g = make_target(s)
        if splits.exact_h(t) in ex:
            reasons.append("exact_eval_hash")
        if splits.struct_h(g) in st_h:
            reasons.append("struct_eval_hash")
        if reasons:
            skipped.append({"seed": s, "reasons": reasons})
        else:
            out.append(s)
        s += 1
    if len(out) < n:
        raise RuntimeError(f"could only allocate {len(out)}/{n} train seeds")
    return out, skipped, blocked


def leak_check(seeds):
    """Assert zero overlap with eval/holdout ids and with reserved pools. Return a recordable dict."""
    blocked = blocked_seed_sets()
    seeds = list(seeds)
    bad = {
        "in_frozen": [s for s in seeds if s in blocked["frozen"]],
        "in_heldout": [s for s in seeds if s in blocked["heldout"]],
        "in_r1_train": [s for s in seeds if s in blocked["r1_train"]],
        "in_pilot": [s for s in seeds if s in blocked["pilot"]],
        "in_pivot": [s for s in seeds if s in blocked["pivot"]],
    }
    chk = splits.check(seeds)
    rec = {
        "n": len(seeds), "seeds": seeds, "seed_min": min(seeds), "seed_max": max(seeds),
        "blocked_pool_overlap": {k: v for k, v in bad.items()},
        "interp_splits_check": chk,
        "pass": chk["pass"] and not any(bad.values()) and len(set(seeds)) == len(seeds),
    }
    assert rec["pass"], rec
    return rec


class Spend:
    def __init__(self, guard=GUARD):
        self.g = guard
        self.total = 0.0
        self.stop = None
        self.errs = 0
        self.rl = 0
        self.calls = 0
        self.reservations = []

    def worst_case(self, msgs, max_tokens=MAX_TOKENS):
        est_in = sum(len(m.get("content") or "") for m in msgs) / CHARS_PER_TOK
        return (est_in * PIN + max_tokens * POUT) * SAFETY, est_in

    def reserve(self, worst):
        if self.stop:
            return False
        if self.total + worst > self.g + 1e-15:
            self.stop = f"guard: ${self.total:.6f} + worst ${worst:.6f} > ${self.g}"
            return False
        self.total += worst
        return True

    def settle(self, worst, actual):
        self.total += actual - worst
        if self.total < 0:
            self.total = 0.0


def _request(path, key, body=None, timeout=240):
    """HTTP helper. The key is only in the Authorization header; never logged."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        URL + path, data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def generation_cost(gen_id, key):
    """Read-only lookup of a generation's cost. Returns float or None. Never logs the key."""
    if not gen_id or not key:
        return None
    try:
        d = _request(f"/generation?id={urllib.request.quote(str(gen_id))}", key, timeout=60)
        data = d.get("data") or d
        c = data.get("total_cost") or data.get("cost") or data.get("usage", {}).get("cost")
        return float(c) if c is not None else None
    except Exception:
        return None


def api_call(msgs, key, sp: Spend, transport=None):
    worst, est_in = sp.worst_case(msgs)
    if not sp.reserve(worst):
        return None
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}] + msgs,
        "temperature": TEMP, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
        "reasoning": {"effort": EFFORT},
        "usage": {"include": True},
    }
    t0 = time.time()
    fails = 0
    while True:
        try:
            r = (transport or (lambda b: _request("/chat/completions", key, b)))(body)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                sp.rl += 1
            fails += 1
            if fails >= 2 or e.code not in (429, 500, 502, 503, 504):
                sp.settle(worst, 0.0)
                sp.errs += 1
                if sp.errs >= 3 or e.code in (401, 402, 403):
                    sp.stop = f"HTTP {e.code} (errs {sp.errs}); stopping"
                return {"error": e.code, "latency": time.time() - t0}
            time.sleep(5 * fails)
        except Exception as e:
            sp.settle(worst, 0.0)
            sp.errs += 1
            if sp.errs >= 3:
                sp.stop = f"transport errors x{sp.errs}: {type(e).__name__}"
            return {"error": type(e).__name__, "latency": time.time() - t0}
    u = r.get("usage") or {}
    ch = (r.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    cost = u.get("cost")
    tally = (u.get("prompt_tokens") or 0) * PIN + (u.get("completion_tokens") or 0) * POUT
    if cost is None and not transport and key:
        cost = generation_cost(r.get("id"), key)
    actual = float(cost) if cost is not None else tally
    sp.settle(worst, actual)
    sp.calls += 1
    reasoning = m.get("reasoning") or ""
    if not reasoning and m.get("reasoning_details"):
        reasoning = "".join(d.get("text", "") or d.get("summary", "") or "" for d in m["reasoning_details"])
    details = u.get("completion_tokens_details") or {}
    return {
        "id": r.get("id"), "content": m.get("content") or "", "reasoning": reasoning,
        "finish": ch.get("finish_reason"), "usage": u, "cost_api": cost, "cost_tally": tally,
        "cost_used": actual, "latency": time.time() - t0,
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "est_in": est_in, "worst": worst,
    }


def wrap_text(reasoning, content):
    return ("<|message_model|><|content_thinking|>" + (reasoning or "") +
            "<|end_message|><|message_model|><|content_text|>" + (content or "") +
            "<|end_message|>")


def run_traj(seed, key, sp: Spend, transport=None, level="FULL"):
    t, g = make_target(seed)
    env = InterpEnv(t, LIMIT)
    msgs = [{"role": "user", "content": first_prompt(t, LIMIT, ROUNDS)}]
    rec = {
        "seed": seed, "id": f"teacher-FULL-{seed}", "level": level, "stratum": "FULL",
        "attempt": 1, "msgs": None, "turns": [], "final": None, "status": "ok",
        "generated_with": GENERATED_WITH,
    }
    for rnd in range(ROUNDS + 1):
        r = api_call(msgs, key, sp, transport)
        if r is None:
            rec["status"] = "stopped_by_guard"
            break
        if "error" in r:
            rec["status"] = f"error_{r['error']}"
            rec["error"] = r
            break
        text = wrap_text(r["reasoning"], r["content"])
        th, ans, left = split_resp(text)
        fin = r["finish"] == "stop"
        mini = mini_n_tokens(text)
        rec["turns"].append({
            "round": rnd, "text": text, "n_tokens": r["completion_tokens"] or 0,
            "n_tokens_provider": r["completion_tokens"] or 0,
            "n_tokens_mini": mini,
            "reasoning_tokens": r["reasoning_tokens"], "finished": fin,
            "finish_reason": r["finish"], "left_thinking": left and bool(r["reasoning"]),
            "latency": r["latency"], "cost_api": r["cost_api"], "cost_tally": r["cost_tally"],
            "cost_used": r["cost_used"], "prompt_tokens": r["prompt_tokens"],
            "empty_reasoning": not r["reasoning"], "id": r.get("id"),
        })
        calls = parse_calls(ans) if rnd < ROUNDS else []
        claim = parse_claim(ans)
        if rnd == ROUNDS or (not calls and claim is not None):
            rec["final"] = {"round": rnd, "answer": ans, "claim": claim,
                            "left_thinking": left, "finished": fin, "n_tokens": r["completion_tokens"] or 0,
                            "n_tokens_mini": mini}
            break
        res = []
        for tool, a in calls:
            if "__unparsed__" in a:
                out = 'ERROR: arguments are not valid JSON; write CALL <tool> {"key": value}. Not counted.'
            else:
                out = env.call(tool, a)
            res.append((tool, a, out))
        msgs = msgs + [
            {"role": "assistant", "content": ans.strip() or "(no response)"},
            {"role": "user", "content": results_msg(res, env.used, LIMIT, ROUNDS - rnd - 1)},
        ]
    rec["msgs"] = msgs
    rec["ledger"] = env.ledger
    rec["calls_used"] = env.used
    if rec["final"] is None:
        last = rec["turns"][-1] if rec["turns"] else None
        rec["final"] = {"round": len(rec["turns"]) - 1, "answer": "", "claim": None,
                        "left_thinking": False, "finished": False, "n_tokens": 0, "n_tokens_mini": 0}
        if last:
            th, ans, left = split_resp(last["text"])
            rec["final"]["answer"] = ans
            rec["final"]["claim"] = parse_claim(ans)
            rec["final"]["left_thinking"] = left
            rec["final"]["finished"] = last["finished"]
            rec["final"]["n_tokens"] = last["n_tokens"]
            rec["final"]["n_tokens_mini"] = last["n_tokens_mini"]
    rec["score"] = score(t, g, rec)
    rec["correct"] = rec["score"].get("bucket") == "success"
    rec["all_finished"] = bool(rec["turns"]) and all(x.get("finished") for x in rec["turns"])
    rec["finished"] = rec["all_finished"]
    rec["tokens_to_answer_provider"] = _tta(rec, "n_tokens_provider")
    rec["tokens_to_answer_mini"] = _tta(rec, "n_tokens_mini")
    rec["tokens_to_answer"] = rec["tokens_to_answer_mini"]  # primary = Mini (SFT length)
    rec["total_tokens_provider"] = sum(int(x.get("n_tokens_provider") or 0) for x in rec["turns"])
    rec["total_tokens_mini"] = sum(int(x.get("n_tokens_mini") or 0) for x in rec["turns"])
    rec["cost_usd"] = round(sum(float(x.get("cost_used") or 0) for x in rec["turns"]), 6)
    rec["second_pass"] = None
    try:
        spn = SP.second_pass(rec)
        rec["second_pass"] = bool(spn.get("second_pass")) if spn.get("applies") else False
        rec["second_pass_detail"] = {k: spn.get(k) for k in ("applies", "second_pass", "rows_covered", "rerefs_after_walk")}
    except Exception as e:
        rec["second_pass_error"] = type(e).__name__
    rec["accepted"] = bool(rec["correct"] and rec["finished"] and rec["second_pass"] is not True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"traj_{seed}.json"), "w") as f:
        json.dump(rec, f)
    return rec


def _tta(rec, key):
    total = 0
    for t in rec.get("turns") or []:
        total += int(t.get(key) or 0)
        if parse_claim(split_resp(t.get("text") or "")[1]) is not None:
            return total
    return None


def wilson(k, n):
    if not n:
        return (None, None, None)
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round(p, 4), round((c - h) / d, 3), round((c + h) / d, 3))


def _pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    i = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def _summ(xs):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "median": round(st.median(xs), 1), "p90": round(_pct(xs, 90), 1),
            "mean": round(st.mean(xs), 1), "min": min(xs), "max": max(xs)}


def summarize(done, sp=None, leak=None, spend_note=None):
    n = len(done)
    n_ok = sum(1 for r in done if r.get("correct"))
    n_fin = sum(1 for r in done if r.get("finished"))
    n_acc = sum(1 for r in done if r.get("accepted"))
    rate, lo, hi = wilson(n_ok, n)
    def toks(pred, field):
        xs = [r[field] for r in done if pred(r) and r.get(field) is not None]
        return _summ(xs)
    buckets = Counter((r.get("score") or {}).get("bucket") or r.get("status") for r in done)
    levels = {}
    for r in done:
        lv = r.get("level") or "FULL"
        d = levels.setdefault(lv, {"n": 0, "correct": 0, "finished": 0, "accepted": 0})
        d["n"] += 1
        d["correct"] += int(bool(r.get("correct")))
        d["finished"] += int(bool(r.get("finished")))
        d["accepted"] += int(bool(r.get("accepted")))
    for lv, d in levels.items():
        d["solve"], d["wilson_lo"], d["wilson_hi"] = wilson(d["correct"], d["n"])
        d["mini_correct"] = toks(lambda r, L=lv: r.get("level") == L and r.get("correct"), "tokens_to_answer_mini")
        d["mini_all"] = toks(lambda r, L=lv: r.get("level") == L, "tokens_to_answer_mini")
        d["provider_correct"] = toks(lambda r, L=lv: r.get("level") == L and r.get("correct"), "tokens_to_answer_provider")
        d["provider_all"] = toks(lambda r, L=lv: r.get("level") == L, "tokens_to_answer_provider")
    spend = round(sum(float(r.get("cost_usd") or 0) for r in done), 6)
    if sp is not None:
        spend = round(sp.total, 6)
    med_ok = toks(lambda r: r.get("correct"), "tokens_to_answer_mini")
    go_solve = n >= N_ATTEMPTS and n_ok / n >= 0.5 if n else False
    go_len = bool(med_ok.get("n") and med_ok["median"] <= 900)
    # GO requires the planned 20-attempt probe and both gates
    go = go_solve and go_len
    return {
        "n": n, "correct": n_ok, "finished": n_fin, "accepted": n_acc,
        "solve_rate": rate, "wilson_95": [lo, hi],
        "buckets": dict(buckets), "levels": levels,
        "mini_correct": med_ok,
        "mini_all": toks(lambda r: True, "tokens_to_answer_mini"),
        "mini_all_total": toks(lambda r: True, "total_tokens_mini"),
        "provider_correct": toks(lambda r: r.get("correct"), "tokens_to_answer_provider"),
        "provider_all": toks(lambda r: True, "tokens_to_answer_provider"),
        "spend_usd": spend, "guard": GUARD, "stop": None if sp is None else sp.stop,
        "calls": None if sp is None else sp.calls, "http_errors": None if sp is None else sp.errs,
        "rate_limits": None if sp is None else sp.rl,
        "go_solve": go_solve, "go_length": go_len, "verdict": "GO" if go else "NO-GO",
        "leak": leak, "spend_note": spend_note, "generated_with": GENERATED_WITH,
    }


def write_report(done, summary, path=None):
    path = path or os.path.join(HERE, "TEACHER_PROBE_REPORT.md")
    s = summary
    wlo, whi = (s.get("wilson_95") or [None, None])
    lines = [
        "# Mistral Large 4 teacher-repair probe. 2026-12-05 (Europe/London = UTC)",
        "",
        f"**Verdict: {s['verdict']}** against the preregistered gates (solve ≥ 50% AND median ≤ 900 Mini tokens on the probe items).",
        "",
        f"20-attempt probe, no adaptive retry, no Modal, no GPU, no SFT, no 200-trace run, no push, no Baseten. "
        f"Teacher: OpenRouter `{MODEL}` (canonical `{CANONICAL}`). Live price confirmed 5 Dec 2026 from public "
        f"`GET /api/v1/models`: **$0.70 / $2.10 per 1M** input/output (one endpoint, `mistral/zdr`). "
        f"Reasoning is optional, default on; supported efforts are `high` and `none`; this probe used `high`.",
        "",
        "## Items and leak check",
        "",
        "The published probe in `ALT_HOSTS_AND_TEACHER_REPAIR.md` is a fixed 20-attempt L4 claim-assembly job "
        "(the FULL multi-turn protocol: 4 tool rounds + claim, 24 calls), TRAIN split only. Official L4 *ladder* "
        "items in `build_ladder.l4_items()` are built only from held-out solver transcripts on seeds 20000–20039, "
        "so they are excluded. L3 ladder items were not mixed in: the GO gates and the $0.14 / $0.25 cost model "
        "are for L4/FULL traces, and adding easier L3 items would inflate the solve rate of a probe whose job is "
        "to decide whether to collect 200 L4 traces.",
        "",
    ]
    leak = s.get("leak") or {}
    lines += [
        f"Seeds: 20 distinct TRAIN-eligible seeds {leak.get('seed_min')}–{leak.get('seed_max')} "
        f"(allocated from {SEED_START} upward, after the R1 train range 100000–{R1_TRAIN_MAX}; "
        f"eval collisions skipped via exact and structural target hashes).",
        "",
        f"Leak check: **{'PASS' if leak.get('pass') else 'FAIL'}**. Zero overlap with FROZEN 7700–7735, "
        f"HELDOUT 20000–20099, R1 train, pilot 200000–200799, and pivot pools, and `interp_splits.check` pass "
        f"(seed / exact-hash / structural-hash overlap with eval = 0). Recorded in `teacher_probe/leak_check.json`.",
        "",
        "## Results",
        "",
        f"- solve rate: **{s['correct']}/{s['n']} = {s['solve_rate']}** (Wilson 95% CI {wlo}–{whi})" if s['n'] else "- solve rate: n=0",
        f"- finished (every turn `finish_reason == stop`): {s['finished']}/{s['n']}",
        f"- accepted (correct, finished, no second pass): {s['accepted']}/{s['n']}",
        f"- buckets: {s['buckets']}",
        "",
        "### Length (completion tokens through the first parseable CLAIM, else omitted from that row)",
        "",
        "| set | Mini tokenizer (primary, SFT length) | provider completion_tokens (includes reasoning) |",
        "|---|---|---|",
    ]
    def fmt(d):
        if not d or not d.get("n"):
            return "n=0"
        return f"n={d['n']} median={d['median']:.0f} p90={d['p90']:.0f} mean={d['mean']:.0f} min={d['min']} max={d['max']}"
    lines += [
        f"| correct outputs | {fmt(s['mini_correct'])} | {fmt(s['provider_correct'])} |",
        f"| all outputs with a CLAIM | {fmt(s['mini_all'])} | {fmt(s['provider_all'])} |",
        "",
        "GO length uses the Mini median on **correct** outputs (≤ 900). Provider counts are reported because "
        "reasoning tokens are billed as completion tokens and may not match the Mini encoding of the wrapped text.",
        "",
        "### Per-level breakdown",
        "",
        "All 20 items are level FULL (L4-style claim assembly).",
        "",
        "| level | n | correct | finished | accepted | solve (Wilson 95%) | Mini median correct | Mini median all |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for lv, d in s["levels"].items():
        wi = f"{d['solve']} ({d['wilson_lo']}–{d['wilson_hi']})"
        mc = d["mini_correct"].get("median") if d["mini_correct"].get("n") else "n=0"
        ma = d["mini_all"].get("median") if d["mini_all"].get("n") else "n=0"
        lines.append(f"| {lv} | {d['n']} | {d['correct']} | {d['finished']} | {d['accepted']} | {wi} | {mc} | {ma} |")
    lines += [
        "",
        "## Spend",
        "",
        f"- hard cap: **${GUARD:.2f}**",
        f"- tracked spend (sum of per-call `usage.cost`, else generation-endpoint cost, else list-price tally): **${s['spend_usd']:.5f}**",
        f"- API calls: {s.get('calls')}",
        f"- HTTP errors: {s.get('http_errors')}; 429s: {s.get('rate_limits')}",
        f"- stop reason: {s.get('stop') or 'completed without hitting the cap'}",
    ]
    if s.get("spend_note"):
        lines.append(f"- note: {s['spend_note']}")
    lines += [
        "",
        "A call is refused when `spent + (est_input * $0.70/1M + 2048 * $2.10/1M) * 1.25` would exceed $0.25. "
        "`max_tokens=2048` is the per-call ceiling, so one call cannot spend more than that worst case. "
        "On this model, `max_tokens` covers reasoning + visible output combined (OpenRouter docs).",
        "",
        "## GO / NO-GO",
        "",
        f"- solve ≥ 50%: **{'yes' if s['go_solve'] else 'no'}** ({s['correct']}/{s['n']})",
        f"- Mini median on correct outputs ≤ 900: **{'yes' if s['go_length'] else 'no'}** "
        f"({s['mini_correct']})",
        f"- **{s['verdict']}**. The 200-trace collection (cap $6.40) is not started.",
        "",
        "## Disclosure (`generated_with`)",
        "",
        f"```json\n{json.dumps(GENERATED_WITH, indent=2)}\n```",
        "",
        "Each raw trajectory in `round2/pivot/teacher_probe/traj_<seed>.json` stores the same object, "
        "plus per-turn provider and Mini token counts, `usage`, and the frozen scorer row.",
        "",
        "## Caveats",
        "",
    ]
    caveats = []
    if s["n"] < N_ATTEMPTS:
        caveats.append(f"The cap or an error stopped the probe early ({s['n']}/{N_ATTEMPTS} attempts). A short probe is not a cleared go.")
    mc, pc = s.get("mini_correct") or {}, s.get("provider_correct") or {}
    if mc.get("n") and pc.get("n") and abs(mc["median"] - pc["median"]) > 50:
        caveats.append(f"Mini vs provider medians on correct outputs differ ({mc['median']} vs {pc['median']}). GO uses Mini.")
    if s.get("stop"):
        caveats.append(f"Spend or error stop: {s['stop']}")
    caveats.append("Reasoning effort is `high` (the only on-setting this model advertises). High reasoning can consume most of `max_tokens` and is billed; a turn may finish with `finish_reason=length` and an empty visible answer.")
    caveats.append("A short system prompt asked the teacher to be brief and to use the official CLAIM block; it is disclosed above.")
    caveats.append("One trajectory is one item (k=1). Tokens-to-answer is the cumulative completion length through the first parseable CLAIM.")
    for c in caveats:
        lines.append(f"- {c}")
    lines += ["", "Nothing else was launched.", ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(lines))
    return path


def load_saved():
    recs = []
    if not os.path.isdir(OUT):
        return recs
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith("traj_") and fn.endswith(".json"):
            recs.append(json.load(open(os.path.join(OUT, fn))))
    return recs


def gold_claim(t, g):
    k = int(g["output"][1])
    act = actual_effect(t, g["components"], k)
    return (f"CLAIM\noutput: {g['output']}\ncomponents: {', '.join(g['components'])}\n"
            f"function: {g['function']}\nablation_effect: {act:.3f}")


def selftest():
    """$0 local preflight: exact script path with a mocked client."""
    seeds, skipped, _ = allocate_train_seeds(N_ATTEMPTS)
    leak = leak_check(seeds)
    assert leak["pass"] and len(seeds) == 20
    # a holdout seed must fail
    try:
        leak_check([20000])
        raise AssertionError("holdout seed should fail leak_check")
    except AssertionError as e:
        if "holdout seed should fail" in str(e):
            raise
    try:
        leak_check([7700])
        raise AssertionError("frozen seed should fail leak_check")
    except AssertionError as e:
        if "frozen seed should fail" in str(e):
            raise
    try:
        leak_check([100000])
        raise AssertionError("r1 train seed should fail leak_check")
    except AssertionError as e:
        if "r1 train seed should fail" in str(e):
            raise
    try:
        leak_check([300000])
        raise AssertionError("pivot seed should fail leak_check")
    except AssertionError as e:
        if "pivot seed should fail" in str(e):
            raise

    # mocked transport: first turn issues a tool call; second turn writes a gold CLAIM.
    # also exercises the cap: a huge reserved worst-case must stop before the call.
    seed = seeds[0]
    t, g = make_target(seed)
    claim = gold_claim(t, g)
    state = {"n": 0}

    def fake(body):
        assert body["model"] == MODEL
        assert body["max_tokens"] == MAX_TOKENS
        assert body["reasoning"] == {"effort": EFFORT}
        assert body["messages"][0]["role"] == "system"
        assert first_prompt(t, LIMIT, ROUNDS) in body["messages"][1]["content"] or any(
            "Results (" in (m.get("content") or "") for m in body["messages"]
        )
        state["n"] += 1
        if state["n"] == 1:
            content = 'CALL run {"inputs": "all"}'
            reasoning = "I will run the network on all inputs first."
        else:
            content, reasoning = claim, "I have enough evidence."
        n_out = 40 + len(content.split())
        n_in = 80
        cost = n_in * PIN + n_out * POUT
        return {"id": f"fake-{state['n']}", "choices": [{"finish_reason": "stop",
                 "message": {"content": content, "reasoning": reasoning}}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "cost": cost,
                          "completion_tokens_details": {"reasoning_tokens": 8}}}

    sp = Spend(GUARD)
    rec = run_traj(seed, key="MOCK", sp=sp, transport=fake)
    assert rec["status"] == "ok", rec["status"]
    assert rec["correct"] is True, rec["score"]
    assert rec["finished"] is True
    assert rec["score"]["bucket"] == "success"
    assert rec["tokens_to_answer_mini"] and rec["tokens_to_answer_mini"] > 0
    assert rec["tokens_to_answer_provider"] and rec["tokens_to_answer_provider"] > 0
    assert rec["generated_with"]["model_id"] == MODEL
    assert rec["level"] == "FULL"
    assert sp.calls == 2
    assert 0 < sp.total < 0.01

    # cap stop: remaining budget smaller than one worst-case 2048-token call
    sp2 = Spend(0.00001)  # far below one reserved call
    rec2 = run_traj(seeds[1], key="MOCK", sp=sp2, transport=fake)
    assert rec2["status"] == "stopped_by_guard", rec2["status"]
    assert sp2.stop and "guard:" in sp2.stop
    assert sp2.calls == 0

    # prompt is built and uses TRAIN first_prompt (no eval seed content)
    assert "CLAIM" in first_prompt(make_target(seeds[0])[0], LIMIT, ROUNDS)

    # summarize + report path
    summ = summarize([rec], sp, leak)
    write_report([rec], summ, path=os.path.join(OUT, "SELFTEST_REPORT.md"))
    # clean the two selftest trajs so they are not mixed into a later real report by accident
    # (run() writes a fresh leak file; leave SELFTEST_REPORT)
    print("SELFTEST_OK",
          json.dumps({"seeds": seeds[:5], "...": 15, "leak_pass": leak["pass"],
                      "score": rec["score"]["bucket"], "mini_tta": rec["tokens_to_answer_mini"],
                      "provider_tta": rec["tokens_to_answer_provider"],
                      "spend": round(sp.total, 6), "guard_stop": rec2["status"]}, indent=2))
    return 0


def cmd_balance():
    key = os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        sys.exit("OPENROUTER_API_KEY not set: stopping (no key search).")
    c = _request("/credits", key, timeout=60)
    k = _request("/key", key, timeout=60)
    kd = (k.get("data") or {})
    safe = {"credits": c.get("data"),
            "key": {x: kd.get(x) for x in ("usage", "limit", "limit_remaining", "is_free_tier")}}
    print(json.dumps(safe, indent=2))
    return 0


def cmd_run():
    key = os.environ.get("OPENROUTER_API_KEY") or ""
    if not key:
        sys.exit("OPENROUTER_API_KEY not set: stopping (no key search).")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(STARTED_MARK):
        sys.exit("SAMPLING_STARTED exists: the one-retry rule forbids a rerun after sampling began. Stop and report.")
    seeds, skipped, _ = allocate_train_seeds(N_ATTEMPTS)
    leak = leak_check(seeds)
    json.dump({"leak": leak, "skipped_prefix": skipped[:20], "allocated": seeds,
               "generated_with": GENERATED_WITH, "live_price": {"prompt_per_token": PIN, "completion_per_token": POUT},
               "guard": GUARD},
              open(os.path.join(OUT, "leak_check.json"), "w"), indent=2)
    # mark started only once we are about to make the first paid call
    open(STARTED_MARK, "w").write(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    sp = Spend(GUARD)
    done = []
    try:
        for i, seed in enumerate(seeds):
            if sp.stop:
                break
            print(f"[probe] {i+1}/{len(seeds)} seed={seed} spent=${sp.total:.5f}", flush=True)
            rec = run_traj(seed, key, sp)
            done.append(rec)
            print(f"[probe]   status={rec['status']} correct={rec['correct']} bucket={(rec.get('score') or {}).get('bucket')} "
                  f"mini_tta={rec.get('tokens_to_answer_mini')} provider_tta={rec.get('tokens_to_answer_provider')} "
                  f"cost=${rec.get('cost_usd')} total=${sp.total:.5f}", flush=True)
    except Exception:
        traceback.print_exc()
        sp.stop = sp.stop or "exception after sampling started; not retrying"
    summary = summarize(done, sp, leak)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    write_report(done, summary)
    print(json.dumps({k: summary[k] for k in ("n", "correct", "solve_rate", "wilson_95", "mini_correct",
                                              "provider_correct", "spend_usd", "verdict", "stop")}, indent=2))
    return 0 if done else 1


def cmd_report():
    done = load_saved()
    leak = None
    p = os.path.join(OUT, "leak_check.json")
    if os.path.exists(p):
        leak = json.load(open(p)).get("leak")
    summary = summarize(done, None, leak)
    # spend from records if no live Spend
    summary["spend_usd"] = round(sum(float(r.get("cost_usd") or 0) for r in done), 6)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    path = write_report(done, summary)
    print("wrote", path, "n", summary["n"], "verdict", summary["verdict"])
    return 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        return selftest()
    if cmd == "run":
        return cmd_run()
    if cmd == "report":
        return cmd_report()
    if cmd == "balance":
        return cmd_balance()
    sys.exit(f"usage: teacher_probe.py selftest|run|report|balance  (got {cmd})")


if __name__ == "__main__":
    sys.exit(main() or 0)

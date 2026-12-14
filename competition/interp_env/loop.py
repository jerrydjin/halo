"""Multi-turn driver (shared by mocks and Modal). gen(msgs_list, max_new, metas) -> [(text, ntok, finished)]."""
from __future__ import annotations
from tools import InterpEnv
from iprotocol import first_prompt, results_msg, parse_calls, parse_claim, split_resp, TOOL_ROUNDS

LIMIT = 12


def run(targets, gen, caps, log=print, rounds=TOOL_ROUNDS, limit=LIMIT, on_round=None):
    envs = [InterpEnv(t, limit) for t in targets]
    recs = [{"seed": t["seed"], "msgs": [{"role": "user", "content": first_prompt(t, limit, rounds)}], "turns": [], "final": None} for t in targets]
    live = list(range(len(targets)))
    for rnd in range(rounds + 1):
        if not live:
            break
        cap = caps(rnd, len(live))
        outs = gen([recs[i]["msgs"] for i in live], cap, [(targets[i], envs[i], rnd) for i in live])
        nxt = []
        for i, (text, ntok, fin) in zip(live, outs):
            th, ans, left = split_resp(text); r = recs[i]
            r["turns"].append({"round": rnd, "text": text, "n_tokens": ntok, "finished": fin, "left_thinking": left, "cap": cap})
            calls = parse_calls(ans) if rnd < rounds else []
            claim = parse_claim(ans)
            if rnd == rounds or (not calls and claim is not None):
                r["final"] = {"round": rnd, "answer": ans, "claim": claim, "left_thinking": left, "finished": fin, "n_tokens": ntok}
                continue
            res = []
            for tool, args in calls:
                out = envs[i].call(tool, args) if "__unparsed__" not in args else 'ERROR: arguments are not valid JSON; write CALL <tool> {"key": value}. Not counted.'
                res.append((tool, args, out))
            r["msgs"] = r["msgs"] + [{"role": "assistant", "content": ans.strip() or "(no response)"},
                                     {"role": "user", "content": results_msg(res, envs[i].used, limit, rounds - rnd - 1)}]
            nxt.append(i)
        log(f"[interp] round {rnd}: {len(live)} live, cap {cap}, -> {len(nxt)} continue")
        live = nxt
        if on_round:  # snapshot after every round (records + ledgers so far)
            for r, e in zip(recs, envs):
                r["ledger"] = e.ledger; r["calls_used"] = e.used
            on_round(rnd, recs)
    for r, e in zip(recs, envs):
        r["ledger"] = e.ledger; r["calls_used"] = e.used
    return recs

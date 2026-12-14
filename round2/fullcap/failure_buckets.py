#!/usr/bin/env python3
"""FULL@2048 failure diagnosis ($0, CPU only). Reads the e6371479 records of the official
competition/interp_env/eval_interp.py run (base vs GRPO ckpt-50, seeds 20000-20029) and buckets every episode with the
scorer's OWN bucket and component checks (competition/interp_env/scorer.py, eval_metrics.py). Nothing is re-generated.

Usage (from the repo root):
    python3 round2/fullcap/failure_buckets.py [--run-dir round2/fullcap/cap2048_20261208] \
        [--l4-scores /workspace/halo-staging/proof/real/ladder/LADDER2048_SCORES.json] \
        [--l4-records /workspace/halo-staging/proof/real/ladder/run2048/ladder2048/records.jsonl] \
        [--ladder-items /workspace/halo-staging/ladder/items.json] [--json-out PATH]

Definitions used (all from the scorer):
  eval_metrics.bucket: success | wrong_circuit | distractor | truncated | malformed (CLAIM header written but unparseable)
                       | other (scorer's not_reproduced: circuit right, effect not reproduced)
  scorer booleans per parsed claim: comps_ok (claimed set == planted set), fn_ok (truth-table equivalent function),
  distractor (any distractor component claimed), reproduced (claimed ablation_effect matches the re-run ablation).
  Sub-bucket = bucket, then the combination of those booleans (first failing check in the scorer's order).
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, re, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ENV = REPO / "competition" / "interp_env"
sys.path.insert(0, str(ENV))
import eval_metrics as M                      # noqa: E402
from toy import make_target, ALL_X            # noqa: E402
from scorer import compile_fn, truth_table    # noqa: E402
from iprotocol import split_resp, parse_claim  # noqa: E402

ARMS = ("base", "trained")
ARM_LABEL = {"base": "base", "trained": "ckpt-50"}
IDX = {"".join(str(int(v)) for v in ALL_X[i]): i for i in range(256)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- two-feature gate family (the planted family, toy.py)
CANDS = []
for a, b in itertools.combinations(range(8), 2):
    CANDS += [("AND", a, b), ("OR", a, b)]
for a, b in itertools.permutations(range(8), 2):
    CANDS.append(("AND_NOT", a, b))


def gate_tt(g, a, b):
    X = ALL_X
    if g == "AND":
        return tuple(bool(v) for v in (X[:, a] > 0) & (X[:, b] > 0))
    if g == "OR":
        return tuple(bool(v) for v in (X[:, a] > 0) | (X[:, b] > 0))
    return tuple(bool(v) for v in (X[:, a] > 0) & (X[:, b] == 0))


GATE_TTS = sorted({gate_tt(*c) for c in CANDS})          # 112 distinct two-feature gates
TT_FAMILY = defaultdict(set)
for c in CANDS:
    TT_FAMILY[gate_tt(*c)].add(c[0])
for i in range(8):
    TT_FAMILY[tuple(bool(v) for v in ALL_X[:, i] > 0)].add("single")
    TT_FAMILY[tuple(bool(v) for v in ALL_X[:, i] == 0)].add("not_single")


def fn_form(fn_text, fn_ok):
    """Descriptive form of the claimed function (not a scorer bucket)."""
    if fn_ok:
        return "function correct"
    e = compile_fn(fn_text)
    if e is None:
        return "function unparseable (prose)"
    fam = TT_FAMILY.get(truth_table(e))
    if fam and fam <= {"single", "not_single"}:
        return "function wrong: single feature"
    if fam:
        return "function wrong: two-feature gate"
    return "function wrong: other boolean"


# ---------------------------------------------------------------- function confusion patterns + DPO-pair candidates
CONF_CANDS = []
for a, b in itertools.combinations(range(8), 2):
    CONF_CANDS += [("AND", a, b), ("OR", a, b)]
for a, b in itertools.permutations(range(8), 2):
    CONF_CANDS.append(("AND_NOT", a, b))
CONF_TT = [gate_tt(*c) for c in CONF_CANDS]
SINGLE_TT = [(tuple(bool(v) for v in ALL_X[:, i] > 0), i, "") for i in range(8)] + \
            [(tuple(bool(v) for v in ALL_X[:, i] == 0), i, "negated ") for i in range(8)]


def confusion(gt, fn_text):
    """How the claimed function differs from the planted gate (descriptive; truth-table based, uses the scorer's compile_fn)."""
    e = compile_fn(fn_text)
    if e is None:
        return "prose / unparseable"
    ct = truth_table(e)
    if ct == truth_table(compile_fn(gt["function"])):
        return "correct"
    gf, gg = set(gt["features"]), gt["gate"]
    singles = [(i, neg) for tt, i, neg in SINGLE_TT if ct == tt]
    if singles:
        i, neg = singles[0]
        return f"{neg}single feature, " + ("one of the planted two" if i in gf else "not planted")
    if ct in CONF_TT:
        opts = [c for c, tt in zip(CONF_CANDS, CONF_TT) if tt == ct]
        best = max(len(set(o[1:]) & gf) for o in opts)
        if gg == "AND_NOT" and best == 2 and any(o[0] == "AND" for o in opts):
            return "dropped NOT (AND of both planted features)"
        same = any(o[0] == gg for o in opts)
        return f"two-feature gate, {best}/2 planted features, {'same' if same else 'different'} gate type"
    return "other boolean (3+ features / mixed operators)"


# ---------------------------------------------------------------- per-input evidence shown to the agent
def tool_blocks(msgs):
    for m in msgs:
        if m["role"] != "user" or not m["content"].startswith("Results ("):
            continue
        for b in re.split(r"\n(?=\[\d+\] )", m["content"]):
            h = re.match(r"\[(\d+)\] (\w+) (\{.*\})", b)
            if not h:
                continue
            try:
                args = json.loads(h.group(3).split("\n")[0])
            except Exception:
                args = {}
            yield h.group(2), args, b


def per_input_rows(tool, args, block):
    """-> list of (input_idx, values) for per-input rows; for 'before -> after' rows the BEFORE values are used."""
    out = []
    for line in block.split("\n")[1:]:
        mm = re.match(r"^\s*([01]{8}):\s*(.*)$", line)
        if not mm:
            continue
        rest = mm.group(2).split("->")[0]
        try:
            vals = [float(v) for v in rest.split()]
        except ValueError:
            continue
        out.append((IDX[mm.group(1)], vals))
    return out


def circuit_rows(msgs, gl1, gl2):
    """Per-input on/off observations of the circuit's L1 neuron (or its L2 relay, same on/off pattern) that the agent saw."""
    obs = {}
    for tool, args, block in tool_blocks(msgs):
        if tool != "read_activations":
            continue
        want = gl1 if args.get("layer") == "L1" else (gl2 if args.get("layer") == "L2" else None)
        if want is None:
            continue
        j = int(want[3:])
        for i, vals in per_input_rows(tool, args, block):
            if len(vals) > j:
                obs.setdefault(i, vals[j])
    return obs


def evidence_class(obs):
    cons = [tt for tt in GATE_TTS if all(bool(tt[i]) == (v > 1e-9) for i, v in obs.items())]
    if not obs:
        return "no per-input rows of circuit", len(cons)
    return ("rows identify gate uniquely" if len(cons) == 1 else "rows leave >=2 gates"), len(cons)


# ---------------------------------------------------------------- scorer-mapped sub-bucket
def sub_bucket(row, bucket):
    if bucket in ("truncated", "malformed"):
        return f"{bucket}: {row.get('trunc_kind')}"
    flags = []
    if row["distractor"]:
        flags.append("distractor claimed")
    if not row["comps_ok"]:
        flags.append("components wrong")
    if not row["fn_ok"]:
        flags.append("function wrong")
    if not row["reproduced"]:
        flags.append("effect not reproduced")
    return bucket + (": " + " + ".join(flags) if flags else "")


def comp_relation(row):
    if "claim" not in row:
        return "no claim"
    comps = set(re.findall(r"L[12]\.[0-7]", row["claim"].get("components") or ""))
    g = set(row["gt"]["components"])
    gl1 = [x for x in g if x[1] == "1"][0]
    gl2 = [x for x in g if x[1] == "2"][0]
    if comps == g:
        rel = "exact"
    elif g < comps:
        rel = "superset (extras)"
    elif comps < g:
        rel = "missing only (" + ("L1 missing" if gl1 not in comps else "L2 missing") + ")"
    else:
        miss = [n for n, x in (("L1", gl1), ("L2", gl2)) if x not in comps]
        rel = "substituted " + "+".join(miss)
    if set(comps) & set(row["gt"]["distractor"]):
        rel += " + distractor claimed"
    return rel


def episode_rows(run_dir: Path):
    out = {}
    for arm in ARMS:
        recs = json.load(open(run_dir / arm / "records.json"))
        rows, buckets = M.score_records(recs)           # official scoring path
        stored = {s["seed"]: s for s in json.load(open(run_dir / arm / "scored.json"))}
        rec_by = {r["seed"]: r for r in recs}
        eps = []
        for s, b in zip(rows, buckets):
            sd = s["seed"]
            assert stored[sd]["bucket"] == s["bucket"], (arm, sd)
            r = rec_by[sd]
            g = s["gt"]
            gl1 = [x for x in g["components"] if x.startswith("L1")][0]
            gl2 = [x for x in g["components"] if x.startswith("L2")][0]
            has = "claim" in s
            comps = set(re.findall(r"L[12]\.[0-7]", (s.get("claim") or {}).get("components") or ""))
            obs = circuit_rows(r["msgs"], gl1, gl2)
            ev, ncons = evidence_class(obs)
            fin = r.get("final") or {}
            ans = fin.get("answer") or ""
            tools = Counter(e["tool"] for e in r["ledger"])
            per_in = sum(1 for e in r["ledger"] if e["tool"] == "patch" or isinstance((e.get("args") or {}).get("inputs"), list))
            eps.append({
                "seed": sd, "bucket": b, "sub_bucket": sub_bucket(s, b),
                "claim_parsed": has,
                "comps_ok": s.get("comps_ok") if has else None, "fn_ok": s.get("fn_ok") if has else None,
                "distractor": s.get("distractor") if has else None, "reproduced": s.get("reproduced") if has else None,
                "partial_L1": s.get("partial_L1") if has else None,
                "circuit_L1_claimed": (gl1 in comps) if has else None, "circuit_L2_claimed": (gl2 in comps) if has else None,
                "comp_relation": comp_relation(s),
                "claimed_function": (s.get("claim") or {}).get("function"),
                "fn_form": fn_form((s.get("claim") or {}).get("function"), bool(s.get("fn_ok"))) if has else "no claim",
                "confusion": confusion(g, (s.get("claim") or {}).get("function")) if has else "no claim",
                "dpo_candidate": bool(has and s.get("comps_ok") and not s.get("fn_ok")),
                "output_field_matches": ((s.get("claim") or {}).get("output") or "").strip() == g["output"] if has else None,
                "claimed_effect": s.get("claimed_effect"), "actual_effect": s.get("actual_effect"),
                "gate": g["gate"],
                "calls_used": r.get("calls_used", 0), "ledger_entries": len(r["ledger"]),
                "rejected_calls": sum(1 for e in r["ledger"] if e.get("ok") is False),
                "tools": dict(tools), "per_input_calls": per_in,
            "per_input_read_activations_calls": sum(1 for e in r["ledger"] if e["tool"] == "read_activations"
                                                    and isinstance((e.get("args") or {}).get("inputs"), list)),
            "turn_finished": [t["finished"] for t in r["turns"]], "turn_tokens": [t["n_tokens"] for t in r["turns"]],
                "n_turns": len(r["turns"]), "final_round": fin.get("round"),
                "final_turn_unfinished": (not r["turns"][-1]["finished"]) if r["turns"] else None,
                "circuit_per_input_rows_seen": len(obs), "consistent_two_feature_gates": ncons, "evidence": ev,
                "answer_has_claim_header": bool(re.search(r"(?m)^\s*#*\s*\**CLAIM", ans)),
            })
        out[arm] = eps
    return out


def counterfactual(eps):
    """For each failed episode, which scorer checks fail. 'sole' = fixing that one check would make it success."""
    res = Counter()
    for e in eps:
        if e["bucket"] == "success":
            continue
        if not e["claim_parsed"]:
            res["no parseable CLAIM"] += 1
            continue
        fails = [n for n, bad in (("components wrong", not e["comps_ok"]), ("function wrong", not e["fn_ok"]),
                                  ("distractor claimed", e["distractor"]), ("effect not reproduced", not e["reproduced"])) if bad]
        res["sole failing check: " + fails[0] if len(fails) == 1 else "multiple failing checks: " + " + ".join(fails)] += 1
    return res


def tool_stats(eps):
    used = [e["calls_used"] for e in eps]
    tools = Counter()
    for e in eps:
        tools.update(e["tools"])
    by_bucket = {}
    for b in sorted({e["bucket"] for e in eps}):
        u = [e["calls_used"] for e in eps if e["bucket"] == b]
        by_bucket[b] = {"n": len(u), "mean_calls": round(st.mean(u), 2)}
    return {"calls_used_mean": round(st.mean(used), 2), "median": st.median(used), "min": min(used), "max": max(used),
            "hit_24_call_limit": sum(1 for u in used if u >= 24), "rejected_calls": sum(e["rejected_calls"] for e in eps),
            "tool_mix": dict(tools), "per_input_calls": sum(e["per_input_calls"] for e in eps),
            "total_calls": sum(sum(e["tools"].values()) for e in eps),
            "episodes_with_any_per_input_call": sum(1 for e in eps if e["per_input_calls"]),
            "episodes_claiming_before_round_4": sum(1 for e in eps if e["final_round"] is not None and e["final_round"] < 4),
            "by_bucket": by_bucket}


def component_rates(eps):
    n = len(eps)
    cl = [e for e in eps if e["claim_parsed"]]
    def k(key):
        return sum(1 for e in cl if e[key])
    return {"n": n, "parseable CLAIM": len(cl),
            "comps_ok (exact planted set)": k("comps_ok"),
            "circuit L1 neuron claimed (any)": k("circuit_L1_claimed"),
            "circuit L2 neuron claimed (any)": k("circuit_L2_claimed"),
            "partial_L1 (scorer: >=1 planted component claimed)": k("partial_L1"),
            "no distractor component claimed": sum(1 for e in cl if not e["distractor"]),
            "fn_ok (truth-table equal)": k("fn_ok"),
            "function parseable as boolean expr": sum(1 for e in cl if compile_fn(e["claimed_function"]) is not None),
            "reproduced (effect)": k("reproduced"),
            "output: line equals target (not checked by scorer)": k("output_field_matches")}


# ---------------------------------------------------------------- L4 ladder comparison (optional, external to this repo)
def l4_compare(scores_p: Path, records_p: Path, items_p: Path):
    if not (scores_p.exists() and records_p.exists() and items_p.exists()):
        return None
    scores = {r["seed"]: r for r in json.load(open(scores_p))["rows"] if r.get("rung") == "L4"}
    items = {it["seed"]: it for it in json.load(open(items_p)) if it["rung"] == "L4"}
    recs = [json.loads(l) for l in open(records_p)]
    recs = {int(r["id"].split("-")[-1]): r for r in recs if str(r.get("id", "")).startswith("L4")}
    keys = ["output", "components", "function", "gate", "features", "distractor"]
    same_gt = sum(all(make_target(sd)[1][k] == items[sd]["gt"][k] for k in keys) for sd in items)
    rows = []
    for sd in sorted(scores):
        s = scores[sd]
        g = make_target(sd)[1]
        gl1 = [x for x in g["components"] if x.startswith("L1")][0]
        p = items[sd]["prompt"]
        # the record interleaves "[investigator, message j]" CALL lines with "[tool results]" blocks; keep the tool-result blocks
        rec = p.split("===== RECORD =====")[1].split("===== END OF RECORD =====")[0] if "===== RECORD =====" in p else ""
        results = "\n".join(part.split("[tool results]", 1)[1] for part in rec.split("[investigator, message") if "[tool results]" in part)
        obs = circuit_rows([{"role": "user", "content": "Results (record)\n" + results}],
                           gl1, [x for x in g["components"] if x.startswith("L2")][0])
        ev, ncons = evidence_class(obs)
        th, ans, left = split_resp(recs[sd]["text"])
        c = parse_claim(ans)
        rows.append({"seed": sd, "bucket": s["bucket"], "comps_ok": s.get("comps_ok"), "fn_ok": s.get("fn_ok"),
                     "reproduced": s.get("reproduced"), "distractor": s.get("distractor"),
                     "fn_form": fn_form((c or {}).get("function"), bool(s.get("fn_ok"))) if c else "no claim",
                     "circuit_per_input_rows_in_record": len(obs), "evidence": ev})
    return {"n": len(rows), "same_gt_as_full_targets": same_gt, "n_items": len(items), "rows": rows,
            "buckets": dict(Counter(r["bucket"] for r in rows)),
            "fn_forms": dict(Counter(r["fn_form"] for r in rows)),
            "evidence": dict(Counter(r["evidence"] for r in rows)),
            "sha256": {"LADDER2048_SCORES.json": sha(scores_p), "records.jsonl": sha(records_p), "items.json": sha(items_p)}}


def byseed(eps):
    d = defaultdict(dict)
    for arm in ARMS:
        for e in eps[arm]:
            d[e["seed"]][arm] = e
    return d


def gt_fn(eps, sd):
    return make_target(sd)[1]["function"]


def short(x, n=44):
    if x is None:
        return "-"
    x = x.replace("|", "/")
    return repr(x[:n] + ("…" if len(x) > n else ""))


def md_table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(x) for x in l) + " |" for l in lines])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(HERE / "cap2048_20261208"))
    ap.add_argument("--l4-scores", default="/workspace/halo-staging/proof/real/ladder/LADDER2048_SCORES.json")
    ap.add_argument("--l4-records", default="/workspace/halo-staging/proof/real/ladder/run2048/ladder2048/records.jsonl")
    ap.add_argument("--ladder-items", default="/workspace/halo-staging/ladder/items.json")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    eps = episode_rows(run_dir)
    P = print
    P("## Source files (sha256)")
    for f in ["base/records.json", "base/scored.json", "trained/records.json", "trained/scored.json"]:
        P(f"- `{run_dir.relative_to(REPO) / f}` {sha(run_dir / f)}")
    for f in ["scorer.py", "eval_metrics.py", "iprotocol.py", "loop.py"]:
        P(f"- `competition/interp_env/{f}` {sha(ENV / f)}")
    P("")
    P("## Scorer buckets (eval_metrics.bucket, reproduces stored scored.json)")
    allb = sorted({e["bucket"] for arm in ARMS for e in eps[arm]})
    P(md_table(["bucket"] + [ARM_LABEL[x] for x in ARMS], [[b] + [sum(e["bucket"] == b for e in eps[x]) for x in ARMS] for b in allb]))
    P("")
    P("## Sub-buckets: bucket + failing scorer checks")
    subs = sorted({e["sub_bucket"] for arm in ARMS for e in eps[arm]}, key=lambda s: (s != "success", s))
    P(md_table(["sub-bucket"] + [ARM_LABEL[x] for x in ARMS], [[s] + [sum(e["sub_bucket"] == s for e in eps[x]) for x in ARMS] for s in subs]))
    P("")
    P("## Per-component hit rates (count of episodes; denominator 30, and among parsed claims)")
    rates = {arm: component_rates(eps[arm]) for arm in ARMS}
    keys = list(rates["base"].keys())
    P(md_table(["scorer check"] + [ARM_LABEL[x] for x in ARMS],
               [[k] + [f"{rates[x][k]}/{rates[x]['parseable CLAIM'] if k not in ('n', 'parseable CLAIM') else 30}" for x in ARMS] for k in keys if k != "n"]))
    P("")
    P("## Component-set relation of parsed claims")
    rels = sorted({e["comp_relation"] for arm in ARMS for e in eps[arm]})
    P(md_table(["relation"] + [ARM_LABEL[x] for x in ARMS], [[r] + [sum(e["comp_relation"] == r for e in eps[x]) for x in ARMS] for r in rels]))
    P("")
    P("## Counterfactual over failures: which scorer checks fail")
    cf = {arm: counterfactual(eps[arm]) for arm in ARMS}
    ks = sorted(set(cf["base"]) | set(cf["trained"]))
    P(md_table(["failing checks"] + [ARM_LABEL[x] for x in ARMS], [[k] + [cf[x].get(k, 0) for x in ARMS] for k in ks]))
    P("")
    P("## Claimed-function form (descriptive) x per-input evidence of the circuit seen by the agent")
    for arm in ARMS:
        P(f"\n{ARM_LABEL[arm]}:")
        C = Counter((e["bucket"], e["fn_form"], e["evidence"]) for e in eps[arm])
        P(md_table(["bucket", "function form", "evidence", "n"], [[k[0], k[1], k[2], v] for k, v in sorted(C.items(), key=lambda x: -x[1])]))

    P("")
    P("## Function confusion patterns (truth-table based) and DPO-pair candidates (comps_ok and function wrong)")
    pats = sorted({e["confusion"] for arm in ARMS for e in eps[arm]})
    P(md_table(["pattern", "base DPO cand.", "base all parsed", "ckpt-50 DPO cand.", "ckpt-50 all parsed"],
               [[p] + [x for arm in ARMS for x in (sum(1 for e in eps[arm] if e["confusion"] == p and e["dpo_candidate"]),
                                                   sum(1 for e in eps[arm] if e["confusion"] == p))] for p in pats]))
    P("")
    bs = byseed(eps)
    lines = []
    for sd in sorted(bs):
        row = [sd, gt_fn(eps, sd)]
        for arm in ARMS:
            e = bs[sd][arm]
            row += [short(e["claimed_function"]), e["confusion"], "yes" if e["dpo_candidate"] else ""]
        lines.append(row)
    P(md_table(["seed", "planted function", "base claim", "base pattern", "base DPO cand.", "ckpt-50 claim", "ckpt-50 pattern", "ckpt-50 DPO cand."],
               lines))
    sets = {arm: {e["seed"] for e in eps[arm] if e["dpo_candidate"]} for arm in ARMS}
    P(f"\nDPO-pair candidates: base {len(sets['base'])}, ckpt-50 {len(sets['trained'])}, both arms {len(sets['base'] & sets['trained'])} "
      f"{sorted(sets['base'] & sets['trained'])}, union {len(sets['base'] | sets['trained'])}")

    P("")
    P("## Tool-call usage")
    ts = {arm: tool_stats(eps[arm]) for arm in ARMS}
    tk = ["calls_used_mean", "median", "min", "max", "hit_24_call_limit", "rejected_calls", "tool_mix", "per_input_calls", "total_calls",
          "episodes_with_any_per_input_call", "episodes_claiming_before_round_4"]
    P(md_table(["stat"] + [ARM_LABEL[x] for x in ARMS], [[k] + [ts[x][k] for x in ARMS] for k in tk]))
    for arm in ARMS:
        P(f"- {ARM_LABEL[arm]} mean calls by bucket: {ts[arm]['by_bucket']}")
    P("")
    P("## Per-episode")
    for arm in ARMS:
        P(f"\n{ARM_LABEL[arm]}:")
        P(md_table(["seed", "gate", "bucket", "sub-bucket", "comp relation", "claimed function", "fn form", "claimed/actual effect",
                    "calls", "circuit rows seen", "evidence"],
                   [[e["seed"], e["gate"], e["bucket"], e["sub_bucket"], e["comp_relation"],
                     (repr(e["claimed_function"])[:48] if e["claimed_function"] is not None else "-"), e["fn_form"],
                     f"{e['claimed_effect']}/{e['actual_effect']}", e["calls_used"], e["circuit_per_input_rows_seen"], e["evidence"]]
                    for e in eps[arm]]))
    P("")
    P("## Unfinished turns: same-turn-index signature (consistent with the batch stop_frac=0.9, not the 2,048 cap)")
    for arm in ARMS:
        by = defaultdict(list)
        for e in eps[arm]:
            for i, (n, f) in enumerate(zip(e["turn_tokens"], e["turn_finished"])):
                by[i].append((e["seed"], n, f, e["bucket"]))
        for i in sorted(by):
            unf = [(sd, n, b) for sd, n, f, b in by[i] if not f]
            fin_max = max([n for _, n, f, _ in by[i] if f] or [0])
            P(f"- {ARM_LABEL[arm]} turn index {i}: {len(by[i])} rows, unfinished {len(unf)} {unf}; max tokens among finished rows {fin_max}")
    P("")
    P("## Per-input evidence of the circuit, by outcome")
    for arm in ARMS:
        C = Counter((("success" if e["bucket"] == "success" else "not success"), e["evidence"]) for e in eps[arm])
        pr = sum(1 for e in eps[arm] if e["per_input_read_activations_calls"])
        P(f"- {ARM_LABEL[arm]}: episodes with >=1 per-input read_activations call: {pr}/30; " +
          "; ".join(f"{k[0]} & {k[1]}: {v}" for k, v in sorted(C.items())))
    l4 = l4_compare(Path(a.l4_scores), Path(a.l4_records), Path(a.ladder_items))
    P("")
    P("## L4 ladder (base, greedy, 2048, single turn) for comparison")
    if l4 is None:
        P("L4 files not available on this box; see citations in FAILURE_BUCKETS.md.")
    else:
        P(f"items {l4['n']}, same planted circuit as the FULL targets for {l4['same_gt_as_full_targets']}/{l4['n_items']} items")
        P(f"buckets: {l4['buckets']}")
        P(f"function forms: {l4['fn_forms']}")
        P(f"evidence in the record: {l4['evidence']}")
        cs = Counter()
        for r in l4["rows"]:
            if r["bucket"] == "truncated":
                cs["truncated"] += 1
            elif r["bucket"] == "success":
                cs["success"] += 1
            else:
                cs[f"{r['bucket']}: comps_ok={r['comps_ok']} fn_ok={r['fn_ok']} reproduced={r['reproduced']}"] += 1
        P(f"sub-buckets: {dict(cs)}")
        P("")
        P("L4 vs FULL, same seed (FULL base / FULL ckpt-50):")
        fb = {e["seed"]: e for e in eps["base"]}
        ft = {e["seed"]: e for e in eps["trained"]}
        P(md_table(["seed", "L4 base (greedy)", "FULL base (T=1)", "FULL ckpt-50 (T=1)"],
                   [[r["seed"], r["bucket"] + ("" if r["bucket"] != "wrong_circuit" else f" (comps_ok={r['comps_ok']}, fn_ok={r['fn_ok']})"),
                     fb[r["seed"]]["sub_bucket"] if r["seed"] in fb else "n/a (not a FULL target)",
                     ft[r["seed"]]["sub_bucket"] if r["seed"] in ft else "n/a (not a FULL target)"] for r in l4["rows"]]))
        P(f"sha256: {l4['sha256']}")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"episodes": eps, "l4": l4}, indent=1, default=str))


if __name__ == "__main__":
    main()

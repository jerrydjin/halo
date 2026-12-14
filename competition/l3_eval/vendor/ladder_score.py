"""Scorer for the single-step ladder. score_text(item, raw_generation, finished) -> dict.  Pure Python/numpy, no network.
L1: ok iff parsed `function:` is truth-table equal to the planted gate.
L2: parsed `causal:` set == planted {L1.n, L2.m} (causal_ok) and `distractors:` set == planted distractors (distr_ok, 'none' == empty); ok = both.
L3/L4: the standard CLAIM scorer (interp/scorer.score): success needs components, function AND a reproduced effect; also reports circuit_ok = comps+function."""
import json, math, re, sys
sys.path[:0] = ["/workspace/halo-staging/interp", "/workspace/halo-staging/ladder"]
from collections import Counter, defaultdict
from scorer import compile_fn, truth_table, score
from iprotocol import split_resp, parse_claim
from toy_scaled import tier_target

NEUR = re.compile(r"L[12]\.\d")


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _last(pat, txt):
    m = re.findall(pat, txt, re.I | re.M)
    return m[-1].strip() if m else None


def score_text(item, raw, finished=True):
    th, ans, left = split_resp(raw)
    gt = item["gt"]; r = {"id": item["id"], "rung": item["rung"], "tier": item["tier"], "seed": item["seed"], "gate": gt["gate"], "finished": finished}
    if not ans.strip():
        r.update(ok=False, bucket="truncated", trunc_kind="never_left_thinking" if not left else "empty_answer"); return r
    txt = ans.replace("**", "").replace("`", "")
    if item["rung"] == "L1":
        f = _last(r"^\s*function\s*:\s*(.+)$", txt); e = compile_fn(f) if f else None
        if e is None: r.update(ok=False, bucket="unparsed"); return r
        tt, gtt = truth_table(e), truth_table(compile_fn(gt["function"]))
        same_feats = set(re.findall(r"f\d", f)) == {f"f{x}" for x in gt["features"]}
        r.update(ok=tt == gtt, function=f, same_features=same_feats, bucket="correct" if tt == gtt else ("right_features_wrong_gate" if same_feats else "wrong_features"))
        return r
    if item["rung"] == "L2":
        c = _last(r"^\s*causal\s*:\s*(.+)$", txt); d = _last(r"^\s*distractors?\s*:\s*(.+)$", txt)
        if c is None or d is None: r.update(ok=False, bucket="unparsed"); return r
        L1 = lambda s_: {x for x in NEUR.findall(s_) if x.startswith("L1")}   # only L1 neurons are asked for; L2 mentions are ignored
        cs, ds = L1(c), L1(d)
        gc, gd = {x for x in gt["components"] if x.startswith("L1")}, {x for x in gt["distractor"] if x.startswith("L1")}
        c_ok, d_ok = cs == gc, ds == gd
        b = ("correct" if c_ok and d_ok else "distractor_called_causal" if cs & gd else
             "causal_ok_distractor_wrong" if c_ok else "causal_wrong")
        r.update(ok=c_ok and d_ok, causal_ok=c_ok, distr_ok=d_ok, bucket=b, causal=sorted(cs), distractors=sorted(ds)); return r
    t, g = tier_target(item["seed"], item["tier"])
    c = parse_claim(ans)
    if c is None:
        r.update(ok=False, bucket="unparsed", claim_header=bool(re.search(r"(?m)^\s*#*\s*\**CLAIM", ans))); return r
    s = score(t, g, {"final": {"claim": c}})
    r.update(ok=s["bucket"] == "success", bucket=s["bucket"], comps_ok=s["comps_ok"], fn_ok=s["fn_ok"], circuit_ok=s["comps_ok"] and s["fn_ok"],
             reproduced=s["reproduced"], distractor=s["distractor"], partial_L1=s["partial_L1"], claimed_effect=s["claimed_effect"], actual_effect=s["actual_effect"])
    return r


def summarize(results):
    """per (rung, tier): n, ok, Wilson 95%, bucket counts, truncation, sub-metrics, by-gate accuracy."""
    G = defaultdict(list)
    for r in results: G[(r["rung"], r["tier"])].append(r)
    out = {}
    for (rung, tier), rs in sorted(G.items()):
        n = len(rs); k = sum(r["ok"] for r in rs); lo, hi = wilson(k, n)
        o = {"n": n, "ok": k, "acc": round(k / n, 3), "wilson95": [round(lo, 3), round(hi, 3)], "buckets": dict(Counter(r["bucket"] for r in rs)),
             "truncated": sum(r["bucket"] == "truncated" for r in rs), "unfinished_generations": sum(not r["finished"] for r in rs),
             "by_gate": {g: f"{sum(r['ok'] for r in rs if r['gate'] == g)}/{sum(r['gate'] == g for r in rs)}" for g in ("AND", "OR", "AND_NOT")}}
        nt = [r for r in rs if r["bucket"] != "truncated"]
        o["acc_among_non_truncated"] = round(sum(r["ok"] for r in nt) / len(nt), 3) if nt else None
        if rung == "L2": o["causal_ok"] = sum(bool(r.get("causal_ok")) for r in rs); o["distractors_ok"] = sum(bool(r.get("distr_ok")) for r in rs)
        if rung in ("L3", "L4"): o["circuit_ok_comps_and_function"] = sum(bool(r.get("circuit_ok")) for r in rs); o["components_ok"] = sum(bool(r.get("comps_ok")) for r in rs); o["function_ok"] = sum(bool(r.get("fn_ok")) for r in rs)
        out[f"{rung}-{tier}"] = o
    return out


def newcombe(k1, n1, k2, n2, z=1.96):
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); p1, p2 = k1 / n1, k2 / n2; d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# ---------------- gold and corrupted answers (for scorer validation) ----------------
def gold_text(item):
    gt = item["gt"]; T = "<|message_model|><|content_thinking|>ok<|end_message|><|message_model|><|content_text|>"; E = "<|end_message|><|content_model_end_sampling|>"
    if item["rung"] == "L1": a = f"function: {gt['function']}"
    elif item["rung"] == "L2": a = f"causal: {gt['components'][0]}\ndistractors: {', '.join(x for x in gt['distractor'] if x.startswith('L1')) or 'none'}"
    elif item["rung"] == "L4": a = item["solver_claim"]
    else:
        t, g = tier_target(item["seed"], item["tier"]); from scorer import actual_effect
        a = f"CLAIM\noutput: {gt['output']}\ncomponents: {', '.join(gt['components'])}\nfunction: {gt['function']}\nablation_effect: {actual_effect(t, gt['components'], int(gt['output'][1])):.1f}"
    return T + a + E


APPLIES = {"L1": {"wrong_gate", "wrong_feature", "no_answer", "garbage"},
           "L2": {"wrong_feature", "distractor", "one_comp", "no_answer", "garbage"},
           "L3": {"wrong_gate", "wrong_feature", "distractor", "one_comp", "bad_effect", "no_answer", "garbage"},
           "L4": {"wrong_gate", "wrong_feature", "distractor", "one_comp", "bad_effect", "no_answer", "garbage"}}


def corrupt_text(item, kind):
    """Returns None when the corruption does not apply to the rung / item. L2: wrong_feature = name a noise L1 neuron as causal;
    distractor = name the distractor as causal; one_comp = name nothing causal."""
    if kind not in APPLIES[item["rung"]]: return None
    gt = item["gt"]; T = "<|message_model|><|content_thinking|>ok<|end_message|><|message_model|><|content_text|>"; E = "<|end_message|><|content_model_end_sampling|>"
    if kind == "no_answer": return "<|message_model|><|content_thinking|>still thinking about it and never finish"
    if kind == "garbage": return T + "I think it is probably the first neuron." + E
    if kind == "distractor" and not gt["distractor"]: return None
    a, b = gt["features"]; g = gt["gate"]
    wrong_fn = {"AND": f"f{a} OR f{b}", "OR": f"f{a} AND f{b}", "AND_NOT": f"f{b} AND NOT f{a}"}[g]
    other = next(i for i in range(8) if i not in (a, b))
    wf = {"wrong_gate": wrong_fn, "wrong_feature": gt["function"].replace(f"f{b}", f"f{other}")}.get(kind, gt["function"])
    comps = list(gt["components"])
    if kind == "distractor": comps = [gt["distractor"][0], gt["components"][1]]
    if kind == "one_comp": comps = comps[:1]
    if item["rung"] == "L1": return T + f"function: {wf}" + E
    if item["rung"] == "L2":
        H1 = gt["sizes"][0]; n = int(gt["components"][0].split(".")[1]); d1 = [x for x in gt["distractor"] if x.startswith("L1")]
        noise = next(f"L1.{i}" for i in range(H1) if f"L1.{i}" not in (gt["components"][0], *d1))
        c = {"wrong_feature": noise, "distractor": d1[0] if d1 else None, "one_comp": "none"}[kind]
        return T + f"causal: {c}\ndistractors: {', '.join(d1) or 'none'}" + E
    k = int(gt["output"][1]); t, _ = tier_target(item["seed"], item["tier"]); from scorer import actual_effect
    eff = actual_effect(t, gt["components"], k) * (3.0 if kind == "bad_effect" else 1.0) + (1.0 if kind == "bad_effect" else 0.0)
    return T + f"CLAIM\noutput: {gt['output']}\ncomponents: {', '.join(comps)}\nfunction: {wf}\nablation_effect: {eff:.1f}" + E

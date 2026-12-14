#!/usr/bin/env python3
"""CPU: build the forced-stop PILOT request data (token ids) from the S1 pool. $0.
Pilot trace sample = the DESIGN pilot (FORCED_STOP_DESIGN.md s3.7: all 181 L3-full P2-true sentence-snapped cuts + Random(7).sample(300) other L3-full cuts -> 327 traces, seeds 300xxx train pool)
+ an EXTENSION of 60 random L3-mid and 60 random L3-mini truncated traces (Random(11); run only if time allows, after the design traces).
Cuts per trace: REQUIRED 1800, 1600; OPTIONAL 1400, 1200, 1000 (run only while the projected finish fits comfortably). Each nominal cut is snapped back (<=48 tokens) to a sentence end that round-trips.
Reserved fresh seeds 400000-400119 and every eval seed are asserted absent. Writes data/pilot_data.json (shipped to the container), pilot_manifest.json, population_flags.json."""
import collections, hashlib, json, os, random, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; FS = HERE.parent
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
import pivot_items as PI, s1_checks as S1C
from scorer import compile_fn, truth_table
from ladder_score import gold_text
from interp_splits import FROZEN, HELDOUT
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(PIV / "tok")); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
MM, CT, END, CTX, EOS = 200001, 200008, 200010, 200004, 200006
SPECIAL = set(tok.all_special_ids) | {i for i in range(199999, len(tok)) if tok.convert_ids_to_tokens(i).startswith("<|")}
render = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="minimal")
REQ_CUTS, OPT_CUTS = (1800, 1600), (1400, 1200, 1000)
def tstr(i): return tok.decode([i])
def roundtrip_ok(p):
    t = tok.decode(p); return ("\ufffd" not in t) and t == t.strip() and enc(t) == p and not (set(p) & SPECIAL)
def choose_cut(body, c, back=48):
    best_rt = None
    for cp in range(c, c - back - 1, -1):
        if cp > len(body) or not roundtrip_ok(body[:cp]): continue
        if best_rt is None: best_rt = cp
        last = tstr(body[cp - 1]); nxt = tstr(body[cp]) if cp < len(body) else " "
        if last.endswith((".", "!", "?")) and nxt[:1] in (" ", "\n"): return cp, True
    return best_rt, False
FN = re.compile(r"\bf[0-7]\s+(?:AND NOT|AND|OR)\s+f[0-7]\b"); NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
def flags(it, th):
    gt = it["gt"]; p1 = all(re.search(re.escape(c) + r"(?!\d)", th) for c in gt["components"]); p2 = False
    if p1:
        g = truth_table(compile_fn(gt["function"]))
        for m in FN.finditer(th):
            try:
                if truth_table(compile_fn(m.group(0))) == g: p2 = True; break
            except Exception: pass
    eff = float(gold_text(it).split("ablation_effect:")[1].split("<")[0].strip()); p3 = p2 and any(abs(float(x) - eff) < 0.051 for x in NUM.findall(th))
    return [p1, p2, p3]

recs = [json.loads(l) for l in open(STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl")]
trunc = [r for r in recs if r["stratum"].startswith("L3") and not r["finished"] and r.get("finish_reason") == "length"]
tr_by = {(r["id"], r["j"]): r for r in trunc}; assert len(trunc) == 1504
# ---- design pilot: replicate design_numbers.py exactly (cuts_manifest order) ----
cuts_man = json.load(open(REPO / "round2/pivot/forced_stop/out/cuts_manifest.json"))["cuts"] if (REPO / "round2/pivot/forced_stop/out/cuts_manifest.json").exists() else json.load(open(FS / "out/cuts_manifest.json"))["cuts"]
snap = [x for x in cuts_man if x["sentence_snapped"]]; full = [x for x in snap if x["stratum"] == "L3-full"]
p2_full = [x for x in full if x["proxy"][1]]; other_full = [x for x in full if not x["proxy"][1]]
design_cuts = p2_full + random.Random(7).sample(other_full, min(300, len(other_full)))
assert len(design_cuts) == 481 and len(p2_full) == 181, (len(design_cuts), len(p2_full))
design_traces = sorted({(x["id"], x["j"]) for x in design_cuts}); assert len(design_traces) == 327
rng = random.Random(11); ext = []
for tier in ("L3-mid", "L3-mini"):
    pool = sorted(k for k, r in tr_by.items() if r["stratum"] == tier and k not in set(design_traces))
    ext += rng.sample(pool, 60)
order_design = random.Random(21).sample(design_traces, len(design_traces)); order_ext = random.Random(22).sample(ext, len(ext))   # random processing order inside each group
items = {}
def item(iid): return items.setdefault(iid, PI.build_item(tr_by[(iid, 0)]["seed"] if (iid, 0) in tr_by else int(iid.rsplit("-", 1)[1]), iid.split("-", 1)[1].rsplit("-", 1)[0]))
traces = []; pop = {}
prompt_cache = {}
def build_trace(key, group, want_ids=True):
    iid, j = key; r = tr_by[key]; it = item(iid)
    if iid not in prompt_cache: prompt_cache[iid] = enc(render([{"role": "user", "content": it["prompt"]}]))
    ids = enc(r["text"]); assert ids[0] == MM and ids[1] == CT; body = ids[2:]
    if END in body: body = body[:body.index(END)]
    cuts = []
    for nominal in REQ_CUTS + OPT_CUTS:
        if len(body) < nominal + 1: continue
        cp, sent = choose_cut(body, nominal)
        if cp is None: continue
        th = tok.decode(body[:cp]); cuts.append({"nominal": nominal, "cut": cp, "sentence_snapped": sent, "required": nominal in REQ_CUTS, "flags_P1_P2_P3": flags(it, th), "prefix_sha": hashlib.sha256(th.encode()).hexdigest()[:12]})
    return {"tid": f"{iid}|{j}", "id": iid, "j": j, "stratum": r["stratum"], "seed": r["seed"], "group": group, "prompt_len": len(prompt_cache[iid]), "body_len": len(body), "cuts": cuts}, prompt_cache[iid], body
data_traces = []
for group, keys in (("design", order_design), ("ext", order_ext)):
    for key in keys:
        t, pids, body = build_trace(key, group)
        maxc = max((c["cut"] for c in t["cuts"]), default=0)
        data_traces.append({**{k: t[k] for k in ("tid", "id", "j", "stratum", "seed", "group")}, "prompt_ids": pids, "body_ids": body[:maxc], "cuts": [{k: c[k] for k in ("nominal", "cut", "sentence_snapped", "required")} for c in t["cuts"]]})
        traces.append(t)
# ---- asserts: train split only, no eval overlap, reserved seeds absent ----
seeds = {t["seed"] for t in traces}
assert min(seeds) >= 300000 and max(seeds) < 301000, (min(seeds), max(seeds))
assert not (seeds & set(range(400000, 400120))), "reserved fresh seeds present"
assert not (seeds & set(range(20000, 20100))) and not (seeds & set(FROZEN))
rows_b = [{"id": i, "seed": items[i]["seed"], "stratum": items[i]["stratum"], "messages": [{"role": "user", "content": items[i]["prompt"]}]} for i in sorted({t["id"] for t in traces})]
leak = S1C.leak_check(rows_b, S1C.eval_prompt_texts()); split = S1C.split_integrity(rows_b); assert leak["pass"] and split["pass"], (leak, split)
# ---- population flags (all 1,504 truncated L3 traces) for 'answer already in prefix' fractions ----
popflags = []
for key in sorted(tr_by):
    t, _, _ = build_trace(key, "pop"); popflags.append({"tid": t["tid"], "stratum": t["stratum"], "seed": t["seed"], "cuts": {str(c["nominal"]): {"cut": c["cut"], "sent": c["sentence_snapped"], "P": c["flags_P1_P2_P3"]} for c in t["cuts"]}})
json.dump(popflags, open(HERE / "data/population_flags.json", "w"))
meta = {"built_from": "S1 merged_samples.jsonl (truncated L3, finish_reason length)", "design_traces": len(order_design), "ext_traces": {"L3-mid": 60, "L3-mini": 60}, "required_cuts": list(REQ_CUTS), "optional_cuts": list(OPT_CUTS),
        "end_triple_ids": [END, MM, CTX], "header_ids": [MM, CT], "design_cuts_regenerated": len(design_cuts), "design_p2_true_cuts": len(p2_full), "distinct_seeds": len(seeds), "seed_min": min(seeds), "seed_max": max(seeds),
        "leak_pass": leak["pass"], "split_pass": split["pass"], "reserved_400000_400119_present": False}
json.dump({"meta": meta, "traces": data_traces}, open(HERE / "data/pilot_data.json", "w"), separators=(",", ":"))
man = {"meta": meta, "traces": [{k: v for k, v in t.items()} for t in traces]}
json.dump(man, open(HERE / "data/pilot_manifest.json", "w"), indent=0)
cnt = collections.Counter((t["group"], t["stratum"]) for t in traces); req = sum(1 for t in traces for c in t["cuts"] if c["required"]); opt = sum(1 for t in traces for c in t["cuts"] if not c["required"])
print(json.dumps({"traces_by_group_tier": {f"{g}/{s}": n for (g, s), n in cnt.items()}, "required_requests": req, "optional_requests": opt, "samples_required": 4 * req, "samples_with_optional": 4 * (req + opt),
                  "seeds": [min(seeds), max(seeds), len(seeds)], "snapped_required": sum(1 for t in traces for c in t["cuts"] if c["required"] and c["sentence_snapped"]), "meta": meta}, indent=1))
print("data bytes", os.path.getsize(HERE / "data/pilot_data.json"))

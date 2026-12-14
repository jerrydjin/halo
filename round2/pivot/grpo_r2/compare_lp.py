"""Is the ckpt50 LoRA applied in vLLM? Compares the smoke's per-token log-probs (smoke_result.json "score") with the HF/peft reference
(hf_score.json) on the same fixed sequence; compare_merged regresses the merged model's effect in vLLM on the adapter's effect in HF/peft;
compare_strength measures the merged model's summed effect as a ratio of the adapter's, with a block-bootstrap CI. CPU, pure. CLI (prints JSON):
compare_lp.py SMOKE_RESULT.json HF_SCORE.json | --merged SMOKE_RESULT.json HF_SCORE.json HF_REF.json | --strength SMOKE_RESULT.json HF_SCORE.json"""
import json, math, random, sys
from pathlib import Path

IGNORED_MAX = 1e-3                                    # vLLM lora vs base below this: the adapter changed nothing
IGNORED_MIN_HF_EFFECT = 1e-2                          # ...while HF shows the adapter moves log-probs by more than this
MATCH_SLOPE = (0.75, 1.25)
MATCH_MIN_CORR = 0.5
STRENGTH_MATCH = (0.8, 1.2)                           # r inside this band (and a CI that holds 1) is the full adapter strength
SIGN_MIN_HF_EFFECT = 0.1                              # positions whose HF effect exceeds this enter the sign-agreement count
PAIRS = {"vllm_base_vs_hf_base": ("vllm_base_lp", "hf_base_lp"), "vllm_lora_vs_hf_lora": ("vllm_lora_lp", "hf_lora_lp"),
         "hf_lora_vs_hf_base": ("hf_lora_lp", "hf_base_lp"), "vllm_lora_vs_vllm_base": ("vllm_lora_lp", "vllm_base_lp")}


def _diff(a, b):
    d = [abs(float(x) - float(y)) for x, y in zip(a, b, strict=True)]
    return {"mean_abs_diff": sum(d) / len(d), "max_abs_diff": max(d), "n": len(d)}


def compare(vllm_score, hf_score):
    """vllm_score: {vllm_base_lp, vllm_lora_lp} (a whole smoke_result.json is accepted: its "score" is read); hf_score: {hf_base_lp, hf_lora_lp}.
    Verdict LORA_APPLIED iff (d) > 0.5 (c) and (b) < 0.25 (c) and (a) < 0.25 (c), on mean |diff|; LORA_IGNORED iff (d) <= 1e-3 while (c) > 1e-2;
    otherwise INCONCLUSIVE (also when a list is missing or the lengths differ)."""
    v = (vllm_score.get("score") or vllm_score) if isinstance(vllm_score, dict) else {}
    src = {**{k: v.get(k) for k in ("vllm_base_lp", "vllm_lora_lp")}, **{k: (hf_score or {}).get(k) for k in ("hf_base_lp", "hf_lora_lp")}}
    missing = [k for k, x in src.items() if not isinstance(x, list) or not x]
    if missing: return {"verdict": "INCONCLUSIVE", "reason": f"missing or empty: {missing}"}
    lens = {k: len(x) for k, x in src.items()}
    if len(set(lens.values())) != 1: return {"verdict": "INCONCLUSIVE", "reason": f"length mismatch: {lens}", "lengths": lens}
    rep = {name: _diff(src[a], src[b]) for name, (a, b) in PAIRS.items()}
    a, b, c, d = (rep[k]["mean_abs_diff"] for k in PAIRS)
    if d > 0.5 * c and b < 0.25 * c and a < 0.25 * c: verdict = "LORA_APPLIED"
    elif d <= IGNORED_MAX and c > IGNORED_MIN_HF_EFFECT: verdict = "LORA_IGNORED"
    else: verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "n": lens["hf_lora_lp"], **rep}


def _slope(ev, eh, idx):
    den = sum(eh[i] * eh[i] for i in idx)
    return sum(ev[i] * eh[i] for i in idx) / den if den > 0 else None


def _percentile(xs, q):
    """Linear-interpolation percentile of a sorted list, q in [0, 100]."""
    k = (len(xs) - 1) * q / 100; lo = math.floor(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _pearson(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b)); saa = sum((x - ma) ** 2 for x in a); sbb = sum((y - mb) ** 2 for y in b)
    return sab / math.sqrt(saa * sbb) if saa > 0 and sbb > 0 else None


def _mad(a, b): return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def compare_merged(vllm_merged_lp, vllm_base_lp, hf_base_lp, hf_lora_lp, n_boot=4000, seed=0):
    """Effect of the merged weights in vLLM (merged - vllm_base) regressed through the origin on the adapter's effect in HF (hf_lora - hf_base):
    slope, a bootstrap 95% CI over positions (random.Random(seed), percentiles 2.5 / 97.5), Pearson r of the effects, mean |diffs| and sign
    agreement where |effect_hf| > SIGN_MIN_HF_EFFECT. MERGED_MATCH iff slope in MATCH_SLOPE, CI_low <= 1 <= CI_high, r >= MATCH_MIN_CORR and
    mean |merged - hf_lora| <= mean |merged - hf_base|; MERGED_PARTIAL iff slope < 0.75 and CI_high < 1; else INCONCLUSIVE (also on a missing,
    empty or length-mismatched list, or a zero HF effect)."""
    src = {"vllm_merged_lp": vllm_merged_lp, "vllm_base_lp": vllm_base_lp, "hf_base_lp": hf_base_lp, "hf_lora_lp": hf_lora_lp}
    missing = [k for k, x in src.items() if not isinstance(x, list) or not x]
    if missing: return {"verdict": "INCONCLUSIVE", "reason": f"missing or empty: {missing}"}
    lens = {k: len(x) for k, x in src.items()}
    if len(set(lens.values())) != 1: return {"verdict": "INCONCLUSIVE", "reason": f"length mismatch: {lens}", "lengths": lens}
    m, vb, hb, hl = ([float(v) for v in src[k]] for k in src)
    n = len(m); ev = [x - y for x, y in zip(m, vb)]; eh = [x - y for x, y in zip(hl, hb)]
    slope = _slope(ev, eh, range(n))
    if slope is None: return {"verdict": "INCONCLUSIVE", "reason": "the HF effect is zero at every position", "n": n}
    rng = random.Random(seed); boots = []
    for _ in range(n_boot):
        b = _slope(ev, eh, [rng.randrange(n) for _ in range(n)])
        if b is not None: boots.append(b)
    boots.sort()
    ci = [_percentile(boots, 2.5), _percentile(boots, 97.5)]
    big = [i for i in range(n) if abs(eh[i]) > SIGN_MIN_HF_EFFECT]
    agree = sum((ev[i] > 0) == (eh[i] > 0) for i in big)
    corr = _pearson(ev, eh)
    rep = {"n": n, "slope": slope, "ci95": ci, "n_boot": len(boots), "seed": seed, "corr": corr,
           "mean_abs_merged_vs_hf_lora": _mad(m, hl), "mean_abs_merged_vs_hf_base": _mad(m, hb), "mean_abs_vllm_base_vs_hf_base": _mad(vb, hb),
           "mean_abs_effect_vllm": sum(map(abs, ev)) / n, "mean_abs_effect_hf": sum(map(abs, eh)) / n,
           "sign_agreement": {"n": len(big), "agree": agree, "frac": agree / len(big) if big else None, "min_abs_effect_hf": SIGN_MIN_HF_EFFECT}}
    if (MATCH_SLOPE[0] <= slope <= MATCH_SLOPE[1] and ci[0] <= 1.0 <= ci[1] and corr is not None and corr >= MATCH_MIN_CORR
            and rep["mean_abs_merged_vs_hf_lora"] <= rep["mean_abs_merged_vs_hf_base"]):
        verdict = "MERGED_MATCH"
    elif slope < MATCH_SLOPE[0] and ci[1] < 1.0: verdict = "MERGED_PARTIAL"
    else: verdict = "INCONCLUSIVE"
    return {"verdict": verdict, **rep}


def compare_merged_files(smoke, hf_score, hf_ref):
    """compare_merged on parsed files: smoke_result.json score["vllm_merged_lp"], hf_score.json hf_base_lp / hf_lora_lp, hf_ref.json score
    "vllm_base_lp_128" (or the older "vllm_base_lp")."""
    ref = hf_ref.get("score") or {}
    return compare_merged((smoke.get("score") or {}).get("vllm_merged_lp"), ref.get("vllm_base_lp_128", ref.get("vllm_base_lp")),
                          hf_score.get("hf_base_lp"), hf_score.get("hf_lora_lp"))


def _block_ratio(ev, eh, blocks, block, n):
    """sum(ev) / sum(eh) over the positions of the given block starts (each block cut at n); None when the denominator is not positive."""
    num = den = 0.0
    for s in blocks:
        for i in range(s, min(s + block, n)): num += ev[i]; den += eh[i]
    return num / den if den > 0 else None


def compare_strength(vllm_lp, hf_base_lp, hf_lora_lp, block=64, n_boot=4000, seed=0):
    """Strength ratio of the merged model in vLLM: r = sum(vllm - hf_base) / sum(hf_lora - hf_base) over the continuation. 95% CI by a block
    bootstrap (random.Random(seed); ceil(n / block) contiguous blocks of `block` positions drawn with replacement; percentiles 2.5 / 97.5),
    which keeps the serial correlation of neighbouring tokens. STRENGTH_MATCH iff 0.8 <= r <= 1.2 and ci_low <= 1 <= ci_high; STRENGTH_PARTIAL
    iff r < 0.8 and ci_high < 1; STRENGTH_EXCESS iff r > 1.2 and ci_low > 1; else INCONCLUSIVE (also on a missing, empty or length-mismatched
    list, or sum(hf_lora - hf_base) <= 0)."""
    src = {"vllm_lp": vllm_lp, "hf_base_lp": hf_base_lp, "hf_lora_lp": hf_lora_lp}
    missing = [k for k, x in src.items() if not isinstance(x, list) or not x]
    if missing: return {"verdict": "INCONCLUSIVE", "reason": f"missing or empty: {missing}"}
    lens = {k: len(x) for k, x in src.items()}
    if len(set(lens.values())) != 1: return {"verdict": "INCONCLUSIVE", "reason": f"length mismatch: {lens}", "lengths": lens}
    v, hb, hl = ([float(x) for x in src[k]] for k in src)
    n = len(v); ev = [x - y for x, y in zip(v, hb, strict=True)]; eh = [x - y for x, y in zip(hl, hb, strict=True)]
    rep = {"n": n, "block": block, "seed": seed, "mean_effect_hf": sum(eh) / n, "mean_effect_vllm": sum(ev) / n,
           "mean_abs_vllm_vs_hf_lora": _mad(v, hl), "mean_abs_vllm_vs_hf_base": _mad(v, hb)}
    starts = list(range(0, n, block))
    r = _block_ratio(ev, eh, starts, block, n)
    if r is None: return {"verdict": "INCONCLUSIVE", "reason": "sum(hf_lora - hf_base) <= 0: no positive adapter effect to measure against", **rep}
    rng = random.Random(seed); boots = []
    for _ in range(n_boot):
        b = _block_ratio(ev, eh, [rng.choice(starts) for _ in starts], block, n)
        if b is not None: boots.append(b)
    if not boots: return {"verdict": "INCONCLUSIVE", "reason": "no bootstrap draw had a positive adapter effect", "r": r, **rep}
    boots.sort()
    lo, hi = _percentile(boots, 2.5), _percentile(boots, 97.5)
    rep.update(r=r, ci95=[lo, hi], n_boot=len(boots))
    if STRENGTH_MATCH[0] <= r <= STRENGTH_MATCH[1] and lo <= 1.0 <= hi: verdict = "STRENGTH_MATCH"
    elif r < STRENGTH_MATCH[0] and hi < 1.0: verdict = "STRENGTH_PARTIAL"
    elif r > STRENGTH_MATCH[1] and lo > 1.0: verdict = "STRENGTH_EXCESS"
    else: verdict = "INCONCLUSIVE"
    return {"verdict": verdict, **rep}


def compare_strength_files(smoke, hf_score):
    """compare_strength on parsed files: smoke_result.json score["vllm_merged_lp"], hf_score.json hf_base_lp / hf_lora_lp."""
    return compare_strength((smoke.get("score") or {}).get("vllm_merged_lp"), hf_score.get("hf_base_lp"), hf_score.get("hf_lora_lp"))


def main(argv):
    if argv[:1] == ["--strength"]:
        if len(argv) != 3: sys.exit("usage: compare_lp.py --strength SMOKE_RESULT.json HF_SCORE.json")
        smoke, hf = (json.loads(Path(p).read_text()) for p in argv[1:])
        print(json.dumps(compare_strength_files(smoke, hf), indent=1)); return
    if argv[:1] == ["--merged"]:
        if len(argv) != 4: sys.exit("usage: compare_lp.py --merged SMOKE_RESULT.json HF_SCORE.json HF_REF.json")
        smoke, hf, ref = (json.loads(Path(p).read_text()) for p in argv[1:])
        print(json.dumps(compare_merged_files(smoke, hf, ref), indent=1)); return
    if len(argv) != 2: sys.exit("usage: compare_lp.py SMOKE_RESULT.json HF_SCORE.json | --merged SMOKE_RESULT.json HF_SCORE.json HF_REF.json"
                                " | --strength SMOKE_RESULT.json HF_SCORE.json")
    with open(argv[0]) as f: smoke = json.load(f)
    with open(argv[1]) as f: hf = json.load(f)
    print(json.dumps(compare(smoke, hf), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

"""E1/E2 cap calculator. LOCAL, no Modal. Run AFTER E0 with E0's result.json to see what the frozen literals should be and to price
each stage from the MEASURED adapter chunk time. It never edits a literal: any change to a timeout/deadline needs its own approval + amendment.

Pricing model (same as PIVOT_COST.txt): billed = (min(function timeout, deadline+12) + OVH) * RATE, RATE $0.001414/s, OVH 100 s.
Observed S2 step times (24 s/step vs R1's 47.6) price SFT only; they do not enter eval pricing. The eval-relevant observation is E0's
adapter chunk time (greedy, 30 items, 2048 cap, stop_frac OFF), compared with the measured base chunk time 419.9 s (ladder 2048 run).
E1 = 6 passes x chunk + load.  E2 = load + r x (R1 trained rounds 0-3 585.9 s + round 4 worst-case fit 868 s), r = E0 chunk / 419.9 (>=0.5 floor)."""
from __future__ import annotations
import json, math, sys

RATE, OVH = 0.001414, 100
BASE_CHUNK_S, LOAD_S = 419.9, 51.0
E2_R1_TRAINED_S, E2_R4_WORST_S = 585.9, 868.0
FROZEN = {"e0": (640, 620), "e1": (3000, 2980), "e2": (3300, 3280)}


def worst(timeout, deadline): return round((min(timeout, deadline + 12) + OVH) * RATE, 4)


def e0_chunk_seconds(result):
    secs = [c["secs"] for p in result.get("passes", []) for c in p.get("chunks", []) if "secs" in c]
    return max(secs) if secs else None


def propose(e0_result):
    ch = e0_chunk_seconds(e0_result)
    out = {"frozen": {k: {"timeout": t, "deadline": d, "worst_usd": worst(t, d)} for k, (t, d) in FROZEN.items()}, "e0_adapter_chunk_s": ch}
    if ch is None: out["note"] = "no E0 chunk time in result; use the frozen literals"; return out
    r = max(0.5, ch / BASE_CHUNK_S)
    e1 = LOAD_S + 3 * (ch + BASE_CHUNK_S)                  # adapter passes at E0's speed, base passes at the measured base speed
    e2_adapter = LOAD_S + r * (E2_R1_TRAINED_S + E2_R4_WORST_S)
    e2_base = 1182.0                                       # PIVOT_COST: base pass (R1 logs), unchanged
    prop = lambda est, frozen_t: min(frozen_t, int(math.ceil(est * 1.25 / 10) * 10))
    out["scale_r"] = round(r, 3)
    out["e1"] = {"expected_s": round(e1), "expected_usd": round((e1 + OVH) * RATE, 2), "proposed_timeout": prop(e1, 3000)}
    out["e2_adapter_pass"] = {"expected_s": round(e2_adapter), "expected_usd": round((e2_adapter + OVH) * RATE, 2), "proposed_timeout": prop(e2_adapter, 3300)}
    out["e2_base_pass"] = {"expected_s": round(e2_base), "expected_usd": round((e2_base + OVH) * RATE, 2), "proposed_timeout": prop(e2_base, 3300)}
    for k in ("e1", "e2_adapter_pass", "e2_base_pass"):
        t = out[k]["proposed_timeout"]; out[k]["proposed_deadline"] = t - 20; out[k]["proposed_worst_usd"] = worst(t, t - 20)
    out["rule"] = "Proposals are 1.25x expected, capped at the frozen literal. They are advisory; the frozen literals stay in force until an amendment is approved."
    return out


if __name__ == "__main__":
    print(json.dumps(propose(json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}), indent=1))

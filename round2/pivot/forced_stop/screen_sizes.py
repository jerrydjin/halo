#!/usr/bin/env python3
"""Screen price vs n (HF generate harness, base + 1 adapter, one launch). Same fit as design_numbers.py. CPU only."""
import json, math
from pathlib import Path
RATE, OVH, L, G, LOAD = 0.001414, 100.0, 1794, 1024.0, 60.0
sstep = lambda n: 0.175137 + 1.903e-05 * (n / 30.0) * (L + G)
def chunks(n, maxb):
    k = math.ceil(n / maxb); base, extra = divmod(n, k); return [base + (1 if i < extra else 0) for i in range(k)]
def cost(n, maxb, narm):
    cs = chunks(n, maxb); base = sum(2048 * sstep(c) for c in cs); ad = base * 1.063; s = LOAD + base + narm * ad
    return {"chunks": cs, "expected_s": round(s), "expected_usd": round((s + OVH) * RATE, 2), "timeout_s(1.15x)": round(s * 1.15), "cap_usd": round((s * 1.15 + OVH) * RATE, 2)}
out = {}
for n in (30, 50, 100, 150, 200):
    out[f"n={n}"] = {"harness_as_is_MAX_BATCH=30": cost(n, 30, 1), "memory_rule_chunks(n*L^2<=140e6 -> max %d)" % int(140e6 // L ** 2): cost(n, int(140e6 // L ** 2), 1)}
json.dump(out, open(Path(__file__).resolve().parent / "out/SCREEN_SIZES.json", "w"), indent=1); print(json.dumps(out, indent=0))

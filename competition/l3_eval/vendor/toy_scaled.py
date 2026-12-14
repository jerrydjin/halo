"""Size-parameterised copy of interp/toy.make_target. make_target_s(seed, 8, 8, 3, True) is bit-identical to toy.make_target(seed)
(asserted in validate.py). Smaller tiers: 'mid' = 4/4/2 with the distractor pair, 'mini' = 1/1/1 with NO distractor (a literal
1-gate / 2-neuron toy: L1.0 = gate(fa, fb) -> L2.0 -> y0)."""
import sys
sys.path[:0] = ["/workspace/halo-staging/interp"]
import numpy as np
from toy import D, GATES, gate_pre, gate_str

TIERS = {"full": (8, 8, 3, True), "mid": (4, 4, 2, True), "mini": (1, 1, 1, False)}


def make_target_s(seed, H1=8, H2=8, O=3, distractor=True):
    rng = np.random.default_rng(seed)
    a, b = (int(v) for v in rng.choice(D, 2, replace=False))
    g = GATES[seed % 3] if rng.random() < 2 else None
    k = int(rng.integers(O))
    if distractor:
        n, d = (int(v) for v in rng.choice(H1, 2, replace=False)); m, e = (int(v) for v in rng.choice(H2, 2, replace=False))
    else:
        n, m = int(rng.integers(H1)), int(rng.integers(H2)); d = e = None
    W1 = rng.normal(0, 0.6, (H1, D)); b1 = rng.normal(-0.3, 0.3, H1)
    W2 = rng.normal(0, 0.4, (H2, H1)); b2 = rng.normal(-0.2, 0.2, H2)
    W3 = rng.normal(0, 0.5, (O, H2)); b3 = rng.normal(0, 0.2, O)
    wa, wb, bias = gate_pre(g, a, b); s = float(rng.uniform(1.2, 1.8))
    W1[n] = 0; W1[n, a], W1[n, b], b1[n] = s * wa, s * wb, s * bias
    if distractor:
        W1[d] = 0; W1[d, a], W1[d, b], b1[d] = 2 * s * wa, 2 * s * wb, 2 * s * bias
    W2[:, n] = 0
    if distractor: W2[:, d] = 0
    W2[m] = 0; W2[m, n] = float(rng.uniform(1.0, 1.4)); b2[m] = 0
    if distractor:
        W2[e] = 0; W2[e, d] = float(rng.uniform(1.0, 1.4)); b2[e] = 0
        W3[:, e] = 0
    W3[k] = np.clip(W3[k], -0.15, 0.15); W3[k, m] = float(rng.uniform(2.5, 3.5)); b3[k] = -0.5
    params = {k_: v.tolist() for k_, v in dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3).items()}
    gt = {"seed": seed, "output": f"y{k}", "components": sorted([f"L1.{n}", f"L2.{m}"]), "function": gate_str(g, a, b), "gate": g,
          "features": [a, b], "distractor": sorted([f"L1.{d}", f"L2.{e}"]) if distractor else [], "n": n, "m": m,
          "tier": None, "sizes": [H1, H2, O]}
    return {"seed": seed, "target_output": f"y{k}", "params": params, "sizes": [H1, H2, O]}, gt


def tier_target(seed, tier):
    H1, H2, O, dist = TIERS[tier]
    t, g = make_target_s(seed, H1, H2, O, dist); g["tier"] = tier
    return t, g

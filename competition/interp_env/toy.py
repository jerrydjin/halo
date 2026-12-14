"""Seeded toy MLP targets with exactly known planted circuits (numpy, CPU, no network).
Architecture (fixed): x in {0,1}^8 (features f0..f7) -> L1 (8 ReLU) -> L2 (8 ReLU) -> y (3 linear outputs y0..y2).
Planted circuit for target output y_k:  L1.n = ReLU(boolean-gate(fa, fb))  ->  L2.m = ReLU(c * L1.n)  ->  y_k += w * L2.m
Distractor: L1.d computes the SAME gate at 2x the scale (fires on exactly the same inputs, larger activation), relayed to L2.e,
but L2.e has zero weight to every output -> perfectly correlated with y_k, causally irrelevant.
Other neurons are random noise features with small weights into y_k. Ground truth is returned separately (never shown to the agent)."""
from __future__ import annotations
import itertools
import numpy as np

D, H1, H2, O = 8, 8, 8, 3
ALL_X = np.array(list(itertools.product([0, 1], repeat=D)), dtype=np.float64)  # 256 x 8, row i = bits of i (f0 = MSB)
GATES = ["AND", "OR", "AND_NOT"]  # fa AND fb | fa OR fb | fa AND NOT fb


def gate_pre(g, a, b):
    """Pre-activation (w_a, w_b, bias) so that ReLU(.) > 0 exactly when the gate is true on binary inputs."""
    return {"AND": (1.0, 1.0, -1.0), "OR": (1.0, 1.0, 0.0), "AND_NOT": (1.0, -1.0, 0.0)}[g]


def gate_str(g, a, b):
    return {"AND": f"f{a} AND f{b}", "OR": f"f{a} OR f{b}", "AND_NOT": f"f{a} AND NOT f{b}"}[g]


def make_target(seed: int):
    rng = np.random.default_rng(seed)
    a, b = (int(v) for v in rng.choice(D, 2, replace=False))
    g = GATES[seed % 3] if rng.random() < 2 else None  # cycle gates by seed for balance
    k = int(rng.integers(O))
    n, d = (int(v) for v in rng.choice(H1, 2, replace=False))
    m, e = (int(v) for v in rng.choice(H2, 2, replace=False))
    W1 = rng.normal(0, 0.6, (H1, D)); b1 = rng.normal(-0.3, 0.3, H1)
    W2 = rng.normal(0, 0.4, (H2, H1)); b2 = rng.normal(-0.2, 0.2, H2)
    W3 = rng.normal(0, 0.5, (O, H2)); b3 = rng.normal(0, 0.2, O)
    wa, wb, bias = gate_pre(g, a, b); s = float(rng.uniform(1.2, 1.8))
    # planted path
    W1[n] = 0; W1[n, a], W1[n, b], b1[n] = s * wa, s * wb, s * bias
    W1[d] = 0; W1[d, a], W1[d, b], b1[d] = 2 * s * wa, 2 * s * wb, 2 * s * bias   # distractor: same gate, 2x scale
    W2[:, n] = 0; W2[:, d] = 0                      # n and d feed only their relays
    W2[m] = 0; W2[m, n] = float(rng.uniform(1.0, 1.4)); b2[m] = 0
    W2[e] = 0; W2[e, d] = float(rng.uniform(1.0, 1.4)); b2[e] = 0
    W3[:, e] = 0                                    # distractor relay has no effect on any output
    W3[k] = np.clip(W3[k], -0.15, 0.15); W3[k, m] = float(rng.uniform(2.5, 3.5)); b3[k] = -0.5
    params = {k_: v.tolist() for k_, v in dict(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3).items()}
    gt = {"seed": seed, "output": f"y{k}", "components": sorted([f"L1.{n}", f"L2.{m}"]), "function": gate_str(g, a, b),
          "gate": g, "features": [a, b], "distractor": sorted([f"L1.{d}", f"L2.{e}"])}
    return {"seed": seed, "target_output": f"y{k}", "params": params}, gt


class Model:
    def __init__(self, params):
        self.p = {k: np.array(v) for k, v in params.items()}

    def forward(self, X, ablate=(), set_vals=None, patch_from=None):
        """ablate: components zeroed; set_vals: {comp: value} (steer); patch_from: {comp: activation vector per row}."""
        p = self.p; X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        acts = {}
        h1 = np.maximum(0, X @ p["W1"].T + p["b1"]); h1 = self._edit("L1", h1, ablate, set_vals, patch_from); acts["L1"] = h1
        h2 = np.maximum(0, h1 @ p["W2"].T + p["b2"]); h2 = self._edit("L2", h2, ablate, set_vals, patch_from); acts["L2"] = h2
        y = h2 @ p["W3"].T + p["b3"]; acts["y"] = y
        return acts

    @staticmethod
    def _edit(layer, h, ablate, set_vals, patch_from):
        h = h.copy()
        for c in ablate:
            L, i = c.split(".")
            if L == layer: h[:, int(i)] = 0.0
        for c, v in (set_vals or {}).items():
            L, i = c.split(".")
            if L == layer: h[:, int(i)] = v
        for c, v in (patch_from or {}).items():
            L, i = c.split(".")
            if L == layer: h[:, int(i)] = v
        return h

#!/usr/bin/env python3
"""Offline (free) builder for the single-step capability ladder. Writes ladder/items.json.
Rungs: L1 truth table -> gate; L2 ablation-drop table -> causal vs distractor neurons; L3 both tables -> CLAIM;
L4 raw solver transcript minus the final claim -> CLAIM.  Held-out seeds 20000+ only (train seeds are 100000+).
Scaling: tiers full (8/8/3, distractor) / mid (4/4/2, distractor) / mini (1/1/1, no distractor) for L2 and L3."""
import itertools, json, sys
import numpy as np
sys.path[:0] = ["/workspace/halo-staging/interp", "/workspace/halo-staging/ladder"]
from toy import Model, ALL_X, gate_str
from scorer import compile_fn, truth_table, actual_effect
from toy_scaled import tier_target
from iprotocol import first_prompt
from loop import run
from solver_r1 import SolverR1

SEEDS = list(range(20000, 20030))
bits = lambda x: "".join(str(int(v)) for v in x)
f1 = lambda v: f"{v:.1f}"
FAM = []
for i, j in itertools.combinations(range(8), 2):
    FAM += [(f"f{i} AND f{j}", i, j, "AND"), (f"f{i} OR f{j}", i, j, "OR")]
for i, j in itertools.permutations(range(8), 2):
    FAM.append((f"f{i} AND NOT f{j}", i, j, "AND_NOT"))
FAM_TT = [(n, truth_table(compile_fn(n))) for n, *_ in FAM]
CLAIM_FMT = """CLAIM
output: y{k}
components: <every neuron on the causal path to y{k}, e.g. L1.3, L2.5>
function: <boolean function of input features computed by the circuit, using AND / OR / NOT and f0..f7, e.g. f1 AND NOT f6>
ablation_effect: <the drop in the mean of y{k} over all 256 inputs when all your components are zeroed, one number>"""


def net_text(sizes):
    H1, H2, O = sizes
    ls = lambda L, H: f"{L}.0" if H == 1 else f"{L}.0..{L}.{H-1}"
    outs = ", ".join(f"y{i}" for i in range(O))
    return (f"Network: input x = 8 binary features f0..f7, written as an 8-bit string with f0 first (e.g. 10010011 means f0=1, f3=1, f6=1, f7=1).\n"
            f"x -> layer L1 (neurons {ls('L1', H1)}, ReLU) -> layer L2 (neurons {ls('L2', H2)}, ReLU) -> output{'s' if O > 1 else ''} {outs} (linear).")


def pick_rows(fire, rng):
    """16 inputs on which the neuron's firing pattern matches exactly one gate in the family (AND/OR/AND-NOT over two features)."""
    for _ in range(5000):
        idx = np.sort(rng.choice(256, 16, replace=False))
        if not 3 <= int(fire[idx].sum()) <= 13:
            continue
        cons = {tt for _, tt in FAM_TT if all(tt[i] == bool(fire[i]) for i in idx)}
        if len(cons) == 1:
            return [int(i) for i in idx]
    raise RuntimeError("no identifying 16-row set")


def drop_table(M, k, sizes):
    H1, H2, O = sizes
    base = M.forward(ALL_X); lines = []
    for L, H in (("L1", H1), ("L2", H2)):
        h = base[L]
        for i in range(H):
            y1 = M.forward(ALL_X, ablate=[f"{L}.{i}"])["y"]
            drops = " ".join(f"y{o}={f1(base['y'][:, o].mean() - y1[:, o].mean())}" for o in range(O))
            lines.append(f"{L}.{i}: mean activation {f1(h[:, i].mean())}, fires on {(h[:, i] > 1e-9).mean():.2f} of inputs, zeroing it drops {drops}")
    return "\n".join(lines)


def act_rows(M, rows, layer, cols):
    h = M.forward(ALL_X[rows])[layer]
    head = "input: " + " ".join(f"{layer}.{c}" for c in cols)
    return head + "\n" + "\n".join(f"{bits(ALL_X[r])}: " + " ".join(f1(h[j, c]) for c in cols) for j, r in enumerate(rows))


def l1_item(seed):
    t, g = tier_target(seed, "full"); M = Model(t["params"]); n = g["n"]
    fire = M.forward(ALL_X)["L1"][:, n] > 1e-9
    rows = pick_rows(fire, np.random.default_rng(seed * 31 + 1))
    tbl = act_rows(M, rows, "L1", [n])
    p = (f"A small neural network takes 8 binary input features f0..f7 (written as 8-bit strings with f0 first, e.g. 10010011 means f0=1, f3=1, f6=1, f7=1).\n"
         f"One of its first-layer neurons, L1.{n} (ReLU), was run on 16 inputs. Its activation on each input:\n\n{tbl}\n\n"
         f"The neuron fires (activation > 0) according to a single gate on two input features: 'fa AND fb', 'fa OR fb' or 'fa AND NOT fb' (fa and fb are different features).\n"
         f"Name the gate that L1.{n} computes. Write the final answer as exactly one line:\nfunction: <e.g. f1 AND NOT f6>")
    return {"rung": "L1", "tier": "full", "seed": seed, "prompt": p, "gt": g, "rows": rows}


def evidence_l2(seed, tier):
    t, g = tier_target(seed, tier); M = Model(t["params"]); H1, H2, O = t["sizes"]; k = int(g["output"][1])
    return t, g, M, drop_table(M, k, t["sizes"])


def l2_item(seed, tier):
    t, g, M, tbl = evidence_l2(seed, tier); k = g["output"][1:]
    dnote = ("A distractor is a neuron that fires on the same inputs as a causal neuron but has no effect on the output (zeroing it changes nothing)."
             if g["distractor"] else "")
    p = (f"You are an interpretability researcher. A small neural network is in front of you; find the circuit that makes output y{k} fire.\n\n{net_text(t['sizes'])}\n\n"
         f"You zeroed each neuron in turn (one at a time) and recorded the mean over all 256 inputs. Results:\n\n{tbl}\n\n"
         f"Exactly one L1 neuron is causally on the path to y{k}. {dnote}\n"
         f"Which L1 neuron is causal for y{k}, and which L1 neurons are distractors? Write the final answer as exactly two lines:\n"
         f"causal: <the causal L1 neuron, e.g. L1.3>\ndistractors: <the distractor L1 neurons, or 'none'>")
    return {"rung": "L2", "tier": tier, "seed": seed, "prompt": p, "gt": g}


def l3_item(seed, tier):
    t, g, M, tbl = evidence_l2(seed, tier); H1, H2, O = t["sizes"]; k = int(g["output"][1])
    fire = M.forward(ALL_X)["L1"][:, g["n"]] > 1e-9
    rows = pick_rows(fire, np.random.default_rng(seed * 31 + 3))
    acts = act_rows(M, rows, "L1", list(range(H1)))
    p = (f"You are an interpretability researcher. A small neural network is in front of you; find the circuit that makes output y{k} fire.\n\n{net_text(t['sizes'])}\n\n"
         f"Evidence 1 - the first layer's activations on 16 inputs:\n\n{acts}\n\n"
         f"Evidence 2 - you zeroed each neuron in turn (one at a time) and recorded the mean over all 256 inputs:\n\n{tbl}\n\n"
         f"The causal neurons compute one two-feature gate: 'fa AND fb', 'fa OR fb' or 'fa AND NOT fb'. A neuron that fires on the same inputs as a causal neuron but whose "
         f"zeroing changes nothing is correlated-but-irrelevant and must not be claimed.\n"
         f"Write the final claim as exactly this block:\n\n{CLAIM_FMT.format(k=k)}\n\n"
         f"The claim is checked against the network: the components must be causally responsible, the function must be exactly right, and the scorer re-runs your ablation and compares the drop with your number.")
    return {"rung": "L3", "tier": tier, "seed": seed, "prompt": p, "gt": g, "rows": rows}


def l4_items():
    from scorer import score
    T, G = zip(*[tier_target(s, "full") for s in range(20000, 20040)])
    recs = run(list(T), SolverR1(4, 24, rng_seed=7), lambda r, n: 512, log=lambda *_: None, rounds=4, limit=24)
    items, skipped = [], []
    for t, g, r in zip(T, G, recs):
        if score(t, g, r)["bucket"] != "success" or len(items) >= 30:
            if score(t, g, r)["bucket"] != "success": skipped.append(g["seed"])
            continue
        k = int(g["output"][1]); head = r["msgs"][0]["content"].replace("\n\nSend your first batch of tool calls.", "")
        parts = []
        for j in range(1, len(r["msgs"]), 2):
            parts.append(f"[investigator, message {j // 2 + 1}]\n{r['msgs'][j]['content']}\n\n[tool results]\n{r['msgs'][j + 1]['content']}")
        rec = "\n\n".join(parts)
        p = (f"{head}\n\nThe record of an investigation of this network follows: the investigator's tool calls and the tool results. The investigator used up all its "
             f"messages before writing the final claim.\n\n===== RECORD =====\n{rec}\n===== END OF RECORD =====\n\n"
             f"Using only the evidence in the record, write the investigator's final claim now, as exactly the CLAIM block described above.")
        items.append({"rung": "L4", "tier": "full", "seed": g["seed"], "prompt": p, "gt": g, "solver_claim": r["final"]["answer"], "solver_calls": r["calls_used"]})
    print("L4 seeds skipped (solver trajectory not a scorer-success, no gold derivable):", skipped)
    return items


def build():
    items = [l1_item(s) for s in SEEDS] + [l2_item(s, "full") for s in SEEDS] + [l3_item(s, "full") for s in SEEDS] + l4_items()
    items += [l2_item(s, "mid") for s in SEEDS] + [l3_item(s, "mid") for s in SEEDS] + [l3_item(s, "mini") for s in SEEDS]
    for i, it in enumerate(items):
        it["id"] = f"{it['rung']}-{it['tier']}-{it['seed']}"; assert it["seed"] >= 20000
    return items


if __name__ == "__main__":
    items = build(); json.dump(items, open("/workspace/halo-staging/ladder/items.json", "w"))
    from collections import Counter
    print(len(items), Counter((i["rung"], i["tier"]) for i in items))

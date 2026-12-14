#!/usr/bin/env python3
"""Seed splits for interp-agent training + contamination check.
  frozen real eval : seeds 7700-7735 (interp/targets_real.json; used for headroom runs)
  held-out eval    : seeds 20000-20099 (100 fixed targets, committed: interp/targets_heldout.json + gt_heldout.json)
  train            : seeds from 100000 upward, any seed whose target collides (exact or structural) with an eval target is skipped.
Exact hash = sha of the full parameter tensors. Structural hash = (output, components, distractor, gate, features): the circuit
'shape' a model could memorise even if weights differ. Run with --check to verify an existing train file."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toy import make_target

FROZEN = range(7700, 7736)
HELDOUT = range(20000, 20100)
TRAIN_BASE = 100000

def exact_h(t):
    return hashlib.sha256(json.dumps(t["params"], sort_keys=True).encode()).hexdigest()[:16]

def struct_h(gt):
    key = [gt["output"], sorted(gt["components"]), sorted(gt["distractor"]), gt["gate"], sorted(gt["features"])]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]

def eval_hashes():
    ex, st = set(), set()
    for s in list(FROZEN) + list(HELDOUT):
        t, g = make_target(s); ex.add(exact_h(t)); st.add(struct_h(g))
    return ex, st

def train_seeds(n, ex=None, st=None):
    ex, st = (ex, st) if ex is not None else eval_hashes()
    out, s, skipped = [], TRAIN_BASE, 0
    while len(out) < n:
        t, g = make_target(s)
        if exact_h(t) in ex or struct_h(g) in st: skipped += 1
        else: out.append(s)
        s += 1
    return out, skipped

def check(train):
    ex, st = eval_hashes()
    bad_seed = [s for s in train if s in FROZEN or s in HELDOUT]
    bad_ex = [s for s in train if exact_h(make_target(s)[0]) in ex]
    bad_st = [s for s in train if struct_h(make_target(s)[1]) in st]
    return {"n_train": len(train), "seed_overlap": len(bad_seed), "exact_overlap": len(bad_ex), "struct_overlap": len(bad_st),
            "n_eval_structs": len(st), "pass": not (bad_seed or bad_ex or bad_st)}

if __name__ == "__main__":
    if "--check" in sys.argv:
        tr = json.load(open(sys.argv[sys.argv.index("--check") + 1]))
        print(json.dumps(check(tr))); sys.exit(0 if check(tr)["pass"] else 1)
    # held-out set (committed) + train seed list
    OUTD = os.environ.get("OUT_DIR", "/tmp/halo-interp-r1/splits"); os.makedirs(OUTD, exist_ok=True)   # was repo-relative; outputs go outside the tree
    T, G = zip(*[make_target(s) for s in HELDOUT])
    json.dump(list(T), open(f"{OUTD}/targets_heldout.json", "w")); json.dump(list(G), open(f"{OUTD}/gt_heldout.json", "w"))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    tr, skipped = train_seeds(n)
    json.dump(tr, open(f"{OUTD}/train_seeds.json", "w"))
    r = check(tr); r["skipped_colliding"] = skipped; r["train_range"] = [tr[0], tr[-1]]
    print(json.dumps(r))

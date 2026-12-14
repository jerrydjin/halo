#!/usr/bin/env python3
"""Pivot (concise self-distillation) seed generation + disjointness proof.  CPU only, no model, no network.

Pools (all >= 300000, every other project range is < 300000):
  PROBE  ladder items : 300000.. (first 40 accepted seeds)           -> probe stage only (their traces may join the pool, see prereg)
  MAIN   ladder items : 300200.. (first 2400 accepted seeds)         -> sampling stage
  PROBE_FULL targets  : 310000.. (first 4 accepted)                  -> full-task probe
  MAIN_FULL  targets  : 311000.. (first 60 accepted)                 -> full-task sampling (only if probe gate P6 passes)
A candidate seed is REJECTED when its FULL-tier target (the one every stratum is derived from) has the same exact parameter hash
as, or the same structural hash as, any target of the frozen real eval (7700-7735) or the held-out eval (20000-20099), or the same exact hash
as any ladder / R1-train / pilot target. Integer-seed disjointness is checked separately against every integer 'seed' in the project's
seed files.  Mid/mini tiers have only 84 distinct structures, so structural disjointness is enforced at the FULL tier only
(the eval uses the full tier; documented in the preregistration).
Usage: python3 pivot_seeds.py [--write]"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ST, "interp"), os.path.join(ST, "scripts"), os.path.join(ST, "ladder")]
from toy import make_target
from interp_splits import FROZEN, HELDOUT, exact_h, struct_h

PROBE_BASE, MAIN_BASE, PF_BASE, MF_BASE = 300000, 300200, 310000, 311000
N_PROBE, N_MAIN, N_PF, N_MF = 40, 2400, 4, 60
LADDER = range(20000, 20030)          # ladder / eval seeds (subset of HELDOUT)
R1_TRAIN = range(100000, 100700)       # generous bound on sft/train_seeds*.json
PILOT = range(200000, 200800)          # round-2 pilot + reserved teacher seeds
SEED_FILES = ["sft/train_seeds.json", "sft/train_seeds_r1.json", "round2/r2_seeds.json", "ladder/items.json",
              "interp/gt_heldout.json", "interp/gt_real.json", "interp/gt_mock.json", "interp/targets_heldout.json",
              "interp/targets_real.json", "interp/targets_mock.json"]


def project_seed_sets():
    """name -> set of ints. Ranges are from the code; files are scanned for any int under a 'seed'-like key or list of ints."""
    sets = {"FROZEN_7700_7735": set(FROZEN), "HELDOUT_20000_20099": set(HELDOUT), "LADDER_20000_20029": set(LADDER),
            "R1_TRAIN_100000_100699": set(R1_TRAIN), "PILOT_200000_200799": set(PILOT)}
    def walk(o, acc):
        if isinstance(o, dict):
            for k, v in o.items():
                if "seed" in str(k).lower() and isinstance(v, int): acc.add(v)
                elif "seed" in str(k).lower() and isinstance(v, list): acc.update(x for x in v if isinstance(x, int))
                else: walk(v, acc)
        elif isinstance(o, list):
            for v in o: walk(v, acc)
    for rel in SEED_FILES:
        p = os.path.join(ST, rel)
        if not os.path.exists(p): continue
        acc = set(); o = json.load(open(p))
        if isinstance(o, list) and o and all(isinstance(x, int) for x in o): acc.update(o)
        else: walk(o, acc)
        sets["FILE:" + rel] = acc
    return sets


def other_exact_hashes():
    ex = set()
    for rng in (LADDER, R1_TRAIN, PILOT):
        for s in rng: ex.add(exact_h(make_target(s)[0]))
    return ex


def build():
    ev_ex, ev_st = set(), set()
    for s in list(FROZEN) + list(HELDOUT):
        t, g = make_target(s); ev_ex.add(exact_h(t)); ev_st.add(struct_h(g))
    oth = other_exact_hashes()
    skipped = {"exact_eval": 0, "struct_eval": 0, "exact_other": 0}
    own_ex = set()

    def take(base, n):
        out, s = [], base
        while len(out) < n:
            t, g = make_target(s); e, st = exact_h(t), struct_h(g)
            if e in ev_ex: skipped["exact_eval"] += 1
            elif st in ev_st: skipped["struct_eval"] += 1
            elif e in oth or e in own_ex: skipped["exact_other"] += 1
            else: out.append(s); own_ex.add(e)
            s += 1
        return out
    pools = {"probe": take(PROBE_BASE, N_PROBE), "main": take(MAIN_BASE, N_MAIN),
             "probe_full": take(PF_BASE, N_PF), "main_full": take(MF_BASE, N_MF)}
    return pools, skipped, ev_ex, ev_st


def prove(pools, ev_ex, ev_st):
    lines, ok = [], True
    sets = project_seed_sets()
    allmine = [s for p in pools.values() for s in p]
    lines.append(f"pool sizes: " + ", ".join(f"{k}={len(v)} (min {min(v)}, max {max(v)})" for k, v in pools.items()))
    lines.append(f"all new seeds >= 300000: {min(allmine) >= 300000}; pooled seeds unique: {len(set(allmine)) == len(allmine)}")
    ok &= min(allmine) >= 300000 and len(set(allmine)) == len(allmine)
    names = list(pools)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = set(pools[a]) & set(pools[b]); lines.append(f"pool {a} ∩ {b}: {len(inter)}"); ok &= not inter
    lines.append("integer-seed intersection of ALL new seeds with every known project seed set:")
    for name, s in sets.items():
        inter = set(allmine) & s; lines.append(f"  {name:40s} |set|={len(s):5d} max={max(s) if s else '-'}  ∩ new = {len(inter)}"); ok &= not inter
    mine_ex = {s: exact_h(make_target(s)[0]) for s in allmine}
    mine_st = {s: struct_h(make_target(s)[1]) for s in allmine}
    e1 = [s for s, h in mine_ex.items() if h in ev_ex]; e2 = [s for s, h in mine_st.items() if h in ev_st]
    lines.append(f"exact param-hash collisions with frozen+heldout eval targets (136): {len(e1)}")
    lines.append(f"FULL-tier structural-hash collisions with frozen+heldout eval targets: {len(e2)}")
    ok &= not e1 and not e2
    return ok, lines


def main():
    pools, skipped, ev_ex, ev_st = build()
    ok, lines = prove(pools, ev_ex, ev_st)
    lines.insert(0, f"rejected-while-selecting (candidate seeds skipped): {skipped}")
    lines.append("RESULT: " + ("DISJOINT (all checks pass)" if ok else "FAIL"))
    txt = "\n".join(lines)
    print(txt)
    if "--write" in sys.argv:
        json.dump({"bases": {"probe": PROBE_BASE, "main": MAIN_BASE, "probe_full": PF_BASE, "main_full": MF_BASE},
                   "pools": pools, "skipped": skipped}, open(os.path.join(HERE, "pivot_seeds.json"), "w"))
        open(os.path.join(HERE, "SEED_DISJOINT_PROOF.txt"), "w").write(txt + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

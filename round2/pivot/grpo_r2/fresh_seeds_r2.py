#!/usr/bin/env python3
"""FRESH train seeds for on-policy GRPO round 2 (CPU only), modelled on forced_stop_train/fresh_seeds_400120.py.
Range: 330000.. (no project pool uses 312000-399999). A seed is rejected if: its integer is in any project seed set, any pivot pool
(probe/main/probe_full/main_full, used or not = the S1 pool), the round-1 GRPO dataset, the S1 SFT rows, dev 20000-20059 / HELDOUT 20000-20099,
FROZEN 7700-7735, or >= 400000 (screen + reserved); its FULL-tier target exact-hash equals any eval / ladder / R1 / pilot / pivot-pool target;
its structural hash equals any FROZEN/HELDOUT eval target. Prompts leak-checked against the eval prompt corpus (s1_checks.leak_check).
Strata: the S1 schedule restricted to the informative strata the round-1 GRPO set kept (L3-full 13 : L3-mid 7 : L3-mini 7 : L1-full 9 per 36;
L2 dropped as in build_grpo_dataset; FULL multi-turn was not in the round-1 GRPO set either).
Writes out/r2_seed_pool.json: ordered items [{seed, stratum}] (N_POOL); a launch takes a PREFIX (items_for_launch)."""
import collections, hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(PIV / "modal"), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
N_POOL, BASE = int(os.environ.get("R2_N", 1800)), 330000
SCHED = ["L3-full"] * 13 + ["L3-mid"] * 7 + ["L3-mini"] * 7 + ["L1-full"] * 9
_order = sorted(range(36), key=lambda i: ((i * 7919) % 36, i)); SCHED = [SCHED[i] for i in _order]
DEV = set(range(20000, 20060))


def scan(n, base, make_target, exact_h, struct_h, known_all, ev_ex, ev_st, other_ex, extra=()):
    """Pure. Walks seeds base, base+1, ... until n are picked. Rejection order: integer_known, exact_eval, struct_eval, exact_other_pool_or_dup
    (other_ex or an exact hash already picked), then each (reason, reject(seed, exact_hash)) of `extra` in order. -> (picked, Counter of reasons)."""
    skipped = collections.Counter(); picked = []; own = set(); s = base
    while len(picked) < n:
        t, g = make_target(s); e, st_ = exact_h(t), struct_h(g)
        if s in known_all: skipped["integer_known"] += 1
        elif e in ev_ex: skipped["exact_eval"] += 1
        elif st_ in ev_st: skipped["struct_eval"] += 1
        elif e in other_ex or e in own: skipped["exact_other_pool_or_dup"] += 1
        else:
            why = next((r for r, f in extra if f(s, e)), None)
            if why: skipped[why] += 1
            else: picked.append(s); own.add(e)
        s += 1
    return picked, skipped


def project_context():
    """Staging-backed inputs of `scan` and the leak check: the generator, hashes and every seed/hash set a fresh train seed must avoid."""
    from toy import make_target
    from interp_splits import FROZEN, HELDOUT, exact_h, struct_h
    import pivot_seeds as PS
    pools = json.load(open(PIV / "pivot_seeds.json"))["pools"]; pool_seeds = {s for v in pools.values() for s in v}
    grpo_seeds = {json.loads(l)["seed"] for l in open(REPO / "round2/pivot/grpo/data/grpo_dataset_meta.jsonl")}
    sftp = STG / "proof/real/pivot/s1_sample/sample/filtered/sft_pivot.jsonl"
    sft_seeds = {json.loads(l)["seed"] for l in open(sftp)} if sftp.exists() else set()
    known = PS.project_seed_sets(); known_all = set().union(*known.values()) | pool_seeds | grpo_seeds | sft_seeds | DEV
    ev = list(FROZEN) + list(HELDOUT)
    ev_ex = {exact_h(make_target(s)[0]) for s in ev}; ev_st = {struct_h(make_target(s)[1]) for s in ev}
    oth_ex = PS.other_exact_hashes(); pool_ex = {exact_h(make_target(s)[0]) for s in pool_seeds}
    return dict(make_target=make_target, exact_h=exact_h, struct_h=struct_h, HELDOUT=HELDOUT, known=known, known_all=known_all, pools=pools,
                grpo_seeds=grpo_seeds, sft_seeds=sft_seeds, ev_ex=ev_ex, ev_st=ev_st, other_ex=set(oth_ex) | pool_ex)


def build_rows(items):
    import pivot_items as PI
    built = [PI.build_item(it["seed"], it["stratum"]) for it in items]
    return [{"id": b["id"], "seed": b["seed"], "stratum": b["stratum"], "messages": [{"role": "user", "content": b["prompt"]}]} for b in built]


def main():
    import s1_checks as S1C
    c = project_context(); HELDOUT, known, known_all, pools, grpo_seeds, sft_seeds = (c[k] for k in ("HELDOUT", "known", "known_all", "pools", "grpo_seeds", "sft_seeds"))
    picked, skipped = scan(N_POOL, BASE, c["make_target"], c["exact_h"], c["struct_h"], known_all, c["ev_ex"], c["ev_st"], c["other_ex"])
    assert max(picked) < 400000 and min(picked) >= BASE and not (set(picked) & known_all) and not (set(picked) & DEV) and not (set(picked) & set(HELDOUT))
    items = [{"seed": x, "stratum": SCHED[i % 36]} for i, x in enumerate(picked)]
    rows = build_rows(items)
    leak = S1C.leak_check(rows, S1C.eval_prompt_texts()); assert leak["pass"], {k: leak[k] for k in leak if k != "rows"}
    out = {"items": items, "n": len(items), "base": BASE, "min": min(picked), "max": max(picked), "skipped": dict(skipped), "by_stratum": dict(collections.Counter(i["stratum"] for i in items)),
           "leak_check": {k: leak.get(k) for k in ("pass", "exact_prompt_collisions", "target_exact_hash_collisions", "target_struct_hash_collisions")},
           "disjoint_from": ["project seed sets " + ",".join(sorted(known)), "pivot pools (S1 pool) " + str({k: len(v) for k, v in pools.items()}), f"round-1 GRPO seeds {len(grpo_seeds)}",
                             f"S1 SFT seeds {len(sft_seeds)}", "dev 20000-20059", "HELDOUT 20000-20099", "FROZEN 7700-7735", "all >= 400000 (max < 400000 asserted)"],
           "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()}
    json.dump(out, open(OUT / "r2_seed_pool.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=1))


def items_for_launch(n, pool_path=OUT / "r2_seed_pool.json", out_path=OUT / "r2_seeds.json"):
    d = json.load(open(pool_path)); items = d["items"][:n]
    o = {"items": items, "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest(), "from_pool_sha256": d["sha256"], "n": len(items)}
    json.dump(o, open(out_path, "w"), indent=1); return o


if __name__ == "__main__":
    main()

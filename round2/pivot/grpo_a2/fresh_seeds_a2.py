#!/usr/bin/env python3
"""FRESH train seeds for L3 arm A2 (PREREG_GRPO_A2.md section 3; CPU only). Same scan, strata schedule, rejection rules and prompt leak check as
grpo_r2/fresh_seeds_r2.py (imported, not copied), from BASE 340000 upward, PLUS: rejected if its integer is one of arm A's sampled seeds
(grpo_r2/out/r2_seeds.json) or its FULL-tier exact target hash equals one of theirs; every picked seed is asserted in 340000-399999.
Writes out/a2_seed_pool.json (N_POOL items, env A2_N, default 1200), out/a2_seeds.json (the first A2_LAUNCH_N, default 600; r2_seeds.json shape)
and out/a2_leak_report.json (counts per rejection reason, min/max seed, leak check). Needs /workspace/halo-staging (HALO_STAGING) only in main()."""
import collections, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; R2 = HERE.parent / "grpo_r2"
sys.path.insert(0, str(R2))
import fresh_seeds_r2 as FR  # noqa: E402

BASE, SEED_END = 340000, 400000                       # picked seeds lie in [BASE, SEED_END): 400000+ are screens and reserved blocks
N_POOL, LAUNCH_N = int(os.environ.get("A2_N", 1200)), int(os.environ.get("A2_LAUNCH_N", 600))
ARM_A_SEEDS = R2 / "out" / "r2_seeds.json"
POOL_PATH, SEEDS_PATH, LEAK_PATH = OUT / "a2_seed_pool.json", OUT / "a2_seeds.json", OUT / "a2_leak_report.json"


def arm_a_seeds(path=ARM_A_SEEDS):
    """The integer seeds arm A sampled (r2_seeds.json items), sha-checked like the sampler reads them."""
    d = json.loads(Path(path).read_text())
    assert hashlib.sha256(json.dumps(d["items"]).encode()).hexdigest() == d["sha256"], f"{path}: stored sha256 does not match its items"
    return {int(it["seed"]) for it in d["items"]}


def arm_a_rules(a_seeds, a_exact):
    """The two A2-only rejections, in the order scan applies them after fresh_seeds_r2's own."""
    return (("integer_arm_a", lambda s, e: s in a_seeds), ("exact_arm_a", lambda s, e: e in a_exact))


def pick(n, ctx, a_seeds, base=BASE, end=SEED_END):
    """Pure given ctx (fresh_seeds_r2.project_context() or a stand-in). -> (items, skipped). Raises when the scan leaves [base, end)."""
    a_exact = {ctx["exact_h"](ctx["make_target"](s)[0]) for s in a_seeds}
    picked, skipped = FR.scan(n, base, ctx["make_target"], ctx["exact_h"], ctx["struct_h"], ctx["known_all"], ctx["ev_ex"], ctx["ev_st"], ctx["other_ex"],
                              extra=arm_a_rules(a_seeds, a_exact))
    assert picked and min(picked) >= base and max(picked) < end, f"picked seeds leave [{base}, {end}): {min(picked)}..{max(picked)}"
    assert not set(picked) & a_seeds and not {ctx["exact_h"](ctx["make_target"](s)[0]) for s in picked} & a_exact, "arm A overlap"
    return [{"seed": x, "stratum": FR.SCHED[i % 36]} for i, x in enumerate(picked)], skipped


def leak_report(items, skipped, n_arm_a, leak=None, base=BASE, end=SEED_END):
    seeds = [it["seed"] for it in items]
    return {"n": len(items), "base": base, "min_seed": min(seeds), "max_seed": max(seeds), "scanned": sum(skipped.values()) + len(items),
            "rejected": dict(sorted(skipped.items())), "rejected_total": sum(skipped.values()),
            "out_of_range": sum(not (base <= s < end) for s in seeds), "arm_a_sampled_seeds": n_arm_a,
            "by_stratum": dict(collections.Counter(it["stratum"] for it in items)), "leak_check": leak}


def main():
    import s1_checks as S1C
    ctx = FR.project_context(); a_seeds = arm_a_seeds()
    items, skipped = pick(N_POOL, ctx, a_seeds)
    seeds = {it["seed"] for it in items}
    assert not seeds & ctx["known_all"] and not seeds & FR.DEV and not seeds & set(ctx["HELDOUT"])
    leak = S1C.leak_check(FR.build_rows(items), S1C.eval_prompt_texts()); assert leak["pass"], {k: leak[k] for k in leak if k != "rows"}
    leak = {k: leak.get(k) for k in ("pass", "exact_prompt_collisions", "target_exact_hash_collisions", "target_struct_hash_collisions")}
    OUT.mkdir(exist_ok=True)
    pool = {"items": items, "n": len(items), "base": BASE, "min": min(seeds), "max": max(seeds), "skipped": dict(skipped),
            "by_stratum": dict(collections.Counter(i["stratum"] for i in items)), "leak_check": leak,
            "disjoint_from": ["project seed sets " + ",".join(sorted(ctx["known"])), "pivot pools (S1 pool)", f"round-1 GRPO seeds {len(ctx['grpo_seeds'])}",
                              f"S1 SFT seeds {len(ctx['sft_seeds'])}", "dev 20000-20059", "HELDOUT 20000-20099", "FROZEN 7700-7735",
                              f"arm A sampled seeds {len(a_seeds)} (integer and FULL-tier exact target hash)", f"all in {BASE}-{SEED_END - 1} (asserted)"],
            "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()}
    POOL_PATH.write_text(json.dumps(pool, indent=1))
    launch = FR.items_for_launch(LAUNCH_N, pool_path=POOL_PATH, out_path=SEEDS_PATH)
    rep = leak_report(items, skipped, len(a_seeds), leak) | {"pool_sha256": pool["sha256"], "launch_n": launch["n"], "launch_sha256": launch["sha256"]}
    LEAK_PATH.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

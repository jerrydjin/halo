#!/usr/bin/env python3
"""FRESH train seeds for the efficiency shot (round2/PREREG_EFFICIENCY_SHOT_*.md section 4; CPU only, $0).
Same scan, strata schedule, rejection rules and prompt leak check as grpo_r2/fresh_seeds_r2.py and grpo_a2/fresh_seeds_a2.py (imported), from
BASE 342000 upward (A2's pool ended below 341300), PLUS the A2 rejections (arm A integer / FULL-tier exact target hash) and:
  integer_a2: an integer in A2's seed pool (grpo_a2/out/a2_seed_pool.json);
  exact_confirm / struct_confirm: FULL-tier exact or structural target hash equal to one of the 300 confirm seeds 420000-420299.
Every picked seed is asserted in [342000, 360000) (360000-360299 is ship300; 400000+ are screens; 420000-420299 is the confirm block).
Writes out/eff_seed_pool.json (N_POOL items), out/eff_seeds_chunk{0..3}.json (items 0-14399 in 4 x 3600; r2_seeds.json shape),
out/eff_seeds_smoke.json (items 14976-14999) and out/eff_leak_report.json. Needs /workspace/halo-staging (HALO_STAGING) only in main()."""
import collections, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; PIVOT = HERE.parent.parent / "pivot"
sys.path[:0] = [str(PIVOT / "grpo_r2"), str(PIVOT / "grpo_a2")]
import fresh_seeds_r2 as FR  # noqa: E402
import fresh_seeds_a2 as FA  # noqa: E402

BASE, SEED_END = 342000, 360000
N_POOL = int(os.environ.get("EFF_N", 15000))
N_CHUNKS, CHUNK_N = 4, 3600
SMOKE_SLICE = (14976, 15000)
CONFIRM_SEEDS = list(range(420000, 420300))
A2_POOL = PIVOT / "grpo_a2" / "out" / "a2_seed_pool.json"


def a2_pool_seeds(path=A2_POOL):
    return {int(it["seed"]) for it in json.loads(Path(path).read_text())["items"]}


def eff_rules(a2_seeds, c_exact, c_struct, ctx):
    return (("integer_a2", lambda s, e: s in a2_seeds), ("exact_confirm", lambda s, e: e in c_exact),
            ("struct_confirm", lambda s, e: ctx["struct_h"](ctx["make_target"](s)[1]) in c_struct))


def pick(n, ctx, a_seeds, a2_seeds, base=BASE, end=SEED_END, confirm=CONFIRM_SEEDS):
    a_exact = {ctx["exact_h"](ctx["make_target"](s)[0]) for s in a_seeds}
    c_exact = {ctx["exact_h"](ctx["make_target"](s)[0]) for s in confirm}
    c_struct = {ctx["struct_h"](ctx["make_target"](s)[1]) for s in confirm}
    extra = FA.arm_a_rules(a_seeds, a_exact) + eff_rules(a2_seeds, c_exact, c_struct, ctx)
    picked, skipped = FR.scan(n, base, ctx["make_target"], ctx["exact_h"], ctx["struct_h"], ctx["known_all"], ctx["ev_ex"], ctx["ev_st"],
                              ctx["other_ex"], extra=extra)
    assert picked and min(picked) >= base and max(picked) < end, f"picked seeds leave [{base}, {end}): {min(picked)}..{max(picked)}"
    assert not set(picked) & (a_seeds | a2_seeds | set(confirm)), "overlap with arm A / A2 / confirm integers"
    return [{"seed": x, "stratum": FR.SCHED[i % 36]} for i, x in enumerate(picked)], skipped


def seeds_file(items):
    return {"items": items, "n": len(items), "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()}


def main():
    import s1_checks as S1C
    ctx = FR.project_context(); a_seeds = FA.arm_a_seeds(); a2 = a2_pool_seeds()
    items, skipped = pick(N_POOL, ctx, a_seeds, a2)
    seeds = {it["seed"] for it in items}
    assert not seeds & ctx["known_all"] and not seeds & FR.DEV and not seeds & set(ctx["HELDOUT"])
    leak = S1C.leak_check(FR.build_rows(items), S1C.eval_prompt_texts()); assert leak["pass"], {k: leak[k] for k in leak if k != "rows"}
    leak = {k: leak.get(k) for k in ("pass", "exact_prompt_collisions", "target_exact_hash_collisions", "target_struct_hash_collisions")}
    OUT.mkdir(exist_ok=True)
    pool = seeds_file(items) | {"base": BASE, "min": min(seeds), "max": max(seeds), "skipped": dict(skipped),
                                "by_stratum": dict(collections.Counter(i["stratum"] for i in items)), "leak_check": leak}
    (OUT / "eff_seed_pool.json").write_text(json.dumps(pool, indent=1))
    chunks = {}
    for c in range(N_CHUNKS):
        f = seeds_file(items[c * CHUNK_N:(c + 1) * CHUNK_N]); (OUT / f"eff_seeds_chunk{c}.json").write_text(json.dumps(f, indent=1))
        chunks[c] = {"n": f["n"], "sha256": f["sha256"], "min": f["items"][0]["seed"], "max": f["items"][-1]["seed"]}
    sm = seeds_file(items[SMOKE_SLICE[0]:SMOKE_SLICE[1]]); (OUT / "eff_seeds_smoke.json").write_text(json.dumps(sm, indent=1))
    rep = {"n": len(items), "min_seed": min(seeds), "max_seed": max(seeds), "scanned": sum(skipped.values()) + len(items),
           "rejected": dict(sorted(skipped.items())), "by_stratum": pool["by_stratum"], "leak_check": leak, "pool_sha256": pool["sha256"],
           "chunks": chunks, "smoke": {"n": sm["n"], "sha256": sm["sha256"], "seeds": [i["seed"] for i in sm["items"]]},
           "confirm_block": "420000-420299 (integer, FULL exact and struct hash disjoint by construction)"}
    (OUT / "eff_leak_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "smoke"}, indent=1))


if __name__ == "__main__":
    main()

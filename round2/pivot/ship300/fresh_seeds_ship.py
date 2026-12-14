#!/usr/bin/env python3
"""FRESH L3-full seeds for the ship decision (PREREG_SHIP300.md section 2; CPU only). Same scan, rejection rules and prompt leak check as
grpo_a2/fresh_seeds_a2.py / grpo_r2/fresh_seeds_r2.py (imported, not copied), every stratum "L3-full", the first N (env SHIP_N, default 300) passing
seeds from BASE 360000 upward, PLUS: rejected if its integer or its FULL-tier exact target hash is in arm A's sampled seeds (grpo_r2/out/r2_seeds.json),
arm A2's pool (grpo_a2/out/a2_seed_pool.json, all 1200), DEV 20000-20059 / HELDOUT 20000-20099, FROZEN 7700-7735 or the screens 400000-400319.
Hard asserts: every picked seed lies in [360000, 400000) and none in the training/FULL-arm ranges (FORBIDDEN_RANGES) or in any seed list committed under
round2/fullswing/ (every *seed*.json there, integers 100000-999999). Writes out/ship300_seeds.json ({seeds, blocks 1-3 of 100, sha256, block_sha256})
and out/ship300_leak_report.json. Needs /workspace/halo-staging (HALO_STAGING) only in main()."""
import collections, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; PIVOT = HERE.parent; A2 = PIVOT / "grpo_a2"
FULLSWING = PIVOT.parent / "fullswing"
sys.path.insert(0, str(A2))
import fresh_seeds_a2 as FA2  # noqa: E402
FR = FA2.FR

BASE, SEED_END = 360000, 400000                       # picked seeds lie in [BASE, SEED_END)
N = int(os.environ.get("SHIP_N", 300)); N_BLOCKS = 3
STRATUM = "L3-full"
A2_POOL = A2 / "out" / "a2_seed_pool.json"
DEV, HELDOUT, FROZEN, SCREENS = range(20000, 20060), range(20000, 20100), range(7700, 7736), range(400000, 400320)
FORBIDDEN_RANGES = ((330000, 331802), (340000, 341200), (500000, 510099), (600000, 600242), (610000, 610119))   # inclusive; asserted, never scanned
SCAN_INT_RANGE = (100000, 999999)                     # integers read from fullswing seed lists
SEEDS_PATH, LEAK_PATH = OUT / "ship300_seeds.json", OUT / "ship300_leak_report.json"


def a2_pool_seeds(path=A2_POOL):
    """All seeds of arm A2's pool, sha-checked like fresh_seeds_a2 wrote it."""
    d = json.loads(Path(path).read_text())
    assert hashlib.sha256(json.dumps(d["items"]).encode()).hexdigest() == d["sha256"], f"{path}: stored sha256 does not match its items"
    return {int(it["seed"]) for it in d["items"]}


def _ints(x, lo, hi):
    if isinstance(x, bool): return
    if isinstance(x, int):
        if lo <= x <= hi: yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from _ints(v, lo, hi)
    elif isinstance(x, list):
        for v in x: yield from _ints(v, lo, hi)


def fullswing_seed_lists(root=FULLSWING, lo=SCAN_INT_RANGE[0], hi=SCAN_INT_RANGE[1]):
    """{relative path: set of integers in [lo, hi]} for every *seed*.json under root (the FULL-arm and arm C seed lists)."""
    return {str(p.relative_to(root)): set(_ints(json.loads(p.read_text()), lo, hi)) for p in sorted(Path(root).rglob("*.json")) if "seed" in p.name.lower()}


def reserved_seeds():
    return set(DEV) | set(HELDOUT) | set(FROZEN) | set(SCREENS)


def extra_rules(a_seeds, a_exact, pool, pool_exact, res, res_exact):
    """The ship-only rejections, applied by scan after fresh_seeds_r2's own: arm A (fresh_seeds_a2's rules), then A2's pool, then the reserved sets."""
    return FA2.arm_a_rules(a_seeds, a_exact) + (("integer_a2_pool", lambda s, e: s in pool), ("exact_a2_pool", lambda s, e: e in pool_exact),
                                                ("integer_reserved", lambda s, e: s in res), ("exact_reserved", lambda s, e: e in res_exact))


def assert_disjoint(seeds, seed_lists=None):
    """Hard asserts: seeds in [BASE, SEED_END), none in FORBIDDEN_RANGES, the reserved sets or any fullswing seed list."""
    seeds = set(seeds)
    assert seeds and min(seeds) >= BASE and max(seeds) < SEED_END, f"picked seeds leave [{BASE}, {SEED_END})"
    for lo, hi in FORBIDDEN_RANGES:
        bad = sorted(s for s in seeds if lo <= s <= hi); assert not bad, f"seeds inside forbidden range {lo}-{hi}: {bad[:5]}"
    assert not seeds & reserved_seeds(), "seed inside DEV/HELDOUT/FROZEN/screens"
    for name, ints in (seed_lists or {}).items():
        assert not seeds & ints, f"seeds overlap fullswing seed list {name}: {sorted(seeds & ints)[:5]}"


def pick(n, ctx, a_seeds, pool, seed_lists=None, base=BASE, end=SEED_END):
    """Pure given ctx (fresh_seeds_r2.project_context() or a stand-in). -> (items, skipped). Raises on any disjointness failure."""
    ex = lambda s: ctx["exact_h"](ctx["make_target"](s)[0])
    a_exact, pool_exact, res = {ex(s) for s in a_seeds}, {ex(s) for s in pool}, reserved_seeds()
    res_exact = {ex(s) for s in res}
    picked, skipped = FR.scan(n, base, ctx["make_target"], ctx["exact_h"], ctx["struct_h"], ctx["known_all"], ctx["ev_ex"], ctx["ev_st"], ctx["other_ex"],
                              extra=extra_rules(a_seeds, a_exact, pool, pool_exact, res, res_exact))
    assert len(picked) == n and min(picked) >= base and max(picked) < end, f"picked seeds leave [{base}, {end}): {min(picked)}..{max(picked)}"
    assert_disjoint(picked, seed_lists)
    hs = {ex(s) for s in picked}
    assert not set(picked) & (a_seeds | pool) and not hs & (a_exact | pool_exact | res_exact), "arm A / A2 pool / reserved overlap"
    return [{"seed": x, "stratum": STRATUM} for x in picked], skipped


def sha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def seeds_doc(seeds, n_blocks=N_BLOCKS):
    """The committed seed file: seeds in scan order, consecutive blocks "1".."n_blocks" of equal size, sha256 of the list and of each block."""
    seeds = [int(s) for s in seeds]; k = len(seeds) // n_blocks
    assert k * n_blocks == len(seeds) and len(set(seeds)) == len(seeds), "seed count not divisible into blocks, or duplicates"
    blocks = {str(b + 1): seeds[b * k:(b + 1) * k] for b in range(n_blocks)}
    return {"seeds": seeds, "blocks": blocks, "sha256": sha(seeds), "block_sha256": [sha(blocks[str(b + 1)]) for b in range(n_blocks)]}


def leak_report(items, skipped, counts, seed_lists, leak=None, base=BASE, end=SEED_END):
    seeds = [it["seed"] for it in items]
    return {"n": len(items), "base": base, "end_exclusive": end, "min_seed": min(seeds), "max_seed": max(seeds), "scanned": sum(skipped.values()) + len(items),
            "rejected": dict(sorted(skipped.items())), "rejected_total": sum(skipped.values()), "out_of_range": sum(not (base <= s < end) for s in seeds),
            "by_stratum": dict(collections.Counter(it["stratum"] for it in items)), **counts,
            "forbidden_ranges_asserted": [list(r) for r in FORBIDDEN_RANGES], "fullswing_seed_lists": {k: len(v) for k, v in sorted((seed_lists or {}).items())},
            "leak_check": leak}


def main():
    import s1_checks as S1C
    ctx = FR.project_context(); a_seeds = FA2.arm_a_seeds(); pool = a2_pool_seeds(); lists = fullswing_seed_lists()
    items, skipped = pick(N, ctx, a_seeds, pool, lists)
    seeds = [it["seed"] for it in items]
    assert not set(seeds) & ctx["known_all"] and not set(seeds) & set(ctx["HELDOUT"])
    leak = S1C.leak_check(FR.build_rows(items), S1C.eval_prompt_texts()); assert leak["pass"], {k: leak[k] for k in leak if k != "rows"}
    leak = {k: leak.get(k) for k in ("pass", "exact_prompt_collisions", "target_exact_hash_collisions", "target_struct_hash_collisions")}
    doc = seeds_doc(seeds)
    OUT.mkdir(exist_ok=True); SEEDS_PATH.write_text(json.dumps(doc, indent=1))
    rep = leak_report(items, skipped, {"arm_a_sampled_seeds": len(a_seeds), "a2_pool_seeds": len(pool), "reserved_seeds": len(reserved_seeds())}, lists, leak)
    rep |= {"sha256": doc["sha256"], "block_sha256": doc["block_sha256"],
            "disjoint_from": ["project seed sets " + ",".join(sorted(ctx["known"])), "pivot pools (S1 pool)", f"round-1 GRPO seeds {len(ctx['grpo_seeds'])}",
                              f"S1 SFT seeds {len(ctx['sft_seeds'])}", "eval FROZEN/HELDOUT exact + struct target hashes", "other pool exact hashes",
                              f"arm A sampled seeds {len(a_seeds)} (integer + FULL-tier exact hash)", f"arm A2 pool {len(pool)} (integer + FULL-tier exact hash)",
                              "DEV 20000-20059, HELDOUT 20000-20099, FROZEN 7700-7735, screens 400000-400319 (integer + FULL-tier exact hash)",
                              "asserted: " + ", ".join(f"{a}-{b}" for a, b in FORBIDDEN_RANGES) + " and every round2/fullswing/*seed*.json",
                              f"all in {BASE}-{SEED_END - 1} (asserted)"]}
    LEAK_PATH.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Overlap check for the retry's 30 FRESH dev seeds 430000-430029 (CPU, $0; same method as confirm_seed_check.py). Writes out/eff_retry_dev_seed_check.json.
 1. integers: not in any seed record of the repo (round2/, competition/; official_sources excluded), not in the known blocks, not in the confirm block
    420000-420299, not in the efficiency pool 342000-357007 (retry training seeds are 342012-344549), not in dev60 20000-20059;
 2. targets: no seed's FULL-tier exact target hash equals a project / eval / other-pool hash, an efficiency-pool hash, a confirm-seed hash or a dev60 hash."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; PIVOT = REPO / "round2" / "pivot"
sys.path[:0] = [str(PIVOT / "grpo_r2"), str(HERE)]
import confirm_seed_check as C  # noqa: E402

DEV = set(range(430000, 430030)); CONFIRM = set(range(420000, 420300)); DEV60 = set(range(20000, 20060))


def main():
    seen, files = C.repo_seed_ints()
    hits = sorted(DEV & seen)
    blocks = {k: len(DEV & set(v)) for k, v in C.KNOWN_BLOCKS.items()}
    import fresh_seeds_r2 as FR
    ctx = FR.project_context()
    d_ex = {s: ctx["exact_h"](ctx["make_target"](s)[0]) for s in DEV}
    pool = [int(i["seed"]) for i in json.loads((HERE / "out" / "eff_seed_pool.json").read_text())["items"]]
    others = {"efficiency_pool": pool, "confirm_420000_420299": sorted(CONFIRM), "dev60_20000_20059": sorted(DEV60)}
    other_h = {k: {ctx["exact_h"](ctx["make_target"](s)[0]) for s in v} for k, v in others.items()}
    ev = set(ctx["ev_ex"]) | set(ctx["other_ex"])
    rep = {"dev_fresh": "430000-430029", "n": len(DEV), "repo_json_files_scanned": files, "repo_seed_ints": len(seen), "integer_hits_in_repo": hits,
           "known_block_overlaps": blocks, "integer_overlap_confirm": len(DEV & CONFIRM), "integer_overlap_efficiency_pool": len(DEV & set(pool)),
           "integer_overlap_dev60": len(DEV & DEV60), "integer_known_project": len(DEV & set(ctx["known_all"])),
           "exact_hash_hits_eval_or_other_pools": sum(1 for h in d_ex.values() if h in ev),
           "exact_hash_hits": {k: sum(1 for h in d_ex.values() if h in v) for k, v in other_h.items()},
           "duplicate_exact_targets_within_dev": len(d_ex) - len(set(d_ex.values()))}
    rep["pass"] = (not hits and not any(blocks.values()) and rep["integer_overlap_confirm"] == 0 and rep["integer_overlap_efficiency_pool"] == 0
                   and rep["integer_overlap_dev60"] == 0 and rep["integer_known_project"] == 0 and rep["exact_hash_hits_eval_or_other_pools"] == 0
                   and not any(rep["exact_hash_hits"].values()) and rep["duplicate_exact_targets_within_dev"] == 0)
    (HERE / "out" / "eff_retry_dev_seed_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

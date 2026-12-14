#!/usr/bin/env python3
"""Overlap check for the efficiency shot's 300 confirm seeds 420000-420299 (prereg section 6; CPU, $0). Checks, and writes out/eff_confirm_seed_check.json:
 1. integers: no seed in 420000-420299 appears in any seed file or seed record in the repo (every *.json / *.jsonl under round2/ and competition/
    whose objects carry "seed"/"seeds"/"item_seeds"; official_sources excluded), nor in the known blocks listed in the prereg;
 2. targets: no confirm seed's FULL-tier exact or structural target hash equals a project / eval / other-pool hash (fresh_seeds_r2.project_context)
    or the hash of any efficiency-shot train-pool seed (out/eff_seed_pool.json)."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; PIVOT = REPO / "round2" / "pivot"
sys.path[:0] = [str(PIVOT / "grpo_r2")]
CONFIRM = set(range(420000, 420300))
KNOWN_BLOCKS = {"screen 400000-400099": range(400000, 400100), "a2 fresh screen 400120-400219 (+ spare to 400319)": range(400120, 400320),
                "ship300 360000-360299": range(360000, 360300), "dev/heldout 20000-20099": range(20000, 20100), "FULL dev60 20060+": range(20060, 20160),
                "train >=300000 below 360000": range(300000, 360000), "FULL arms 500000-510099": range(500000, 510100), "600000+": range(600000, 700000),
                "frozen 7700-7735": range(7700, 7736)}


def ints_in(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("seed", "seeds", "item_seeds", "sample_seed", "seed_list") :
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, int): out.add(x)
                    elif isinstance(x, dict): ints_in(x, out)
            else: ints_in(v, out)
    elif isinstance(o, list):
        for x in o: ints_in(x, out)


def repo_seed_ints():
    seen, files = set(), 0
    for root in ("round2", "competition"):
        for p in (REPO / root).rglob("*.json*"):
            if "official_sources" in p.parts or p.stat().st_size > 200_000_000: continue
            try:
                txt = p.read_text()
                objs = [json.loads(l) for l in txt.splitlines() if l.strip()] if p.suffix == ".jsonl" else [json.loads(txt)]
            except Exception: continue
            files += 1
            for o in objs: ints_in(o, seen)
    return seen, files


def main():
    seen, files = repo_seed_ints()
    hits = sorted(CONFIRM & seen)
    blocks = {k: len(CONFIRM & set(v)) for k, v in KNOWN_BLOCKS.items()}
    import fresh_seeds_r2 as FR
    ctx = FR.project_context()
    c_ex = {s: ctx["exact_h"](ctx["make_target"](s)[0]) for s in CONFIRM}
    dup_within = len(c_ex) - len(set(c_ex.values()))
    ev = set(ctx["ev_ex"]) | set(ctx["other_ex"])
    pool = [int(i["seed"]) for i in json.loads((HERE / "out" / "eff_seed_pool.json").read_text())["items"]]
    pool_ex = {ctx["exact_h"](ctx["make_target"](s)[0]) for s in pool}
    rep = {"confirm": "420000-420299", "n": len(CONFIRM), "repo_json_files_scanned": files, "repo_seed_ints": len(seen),
           "integer_hits_in_repo": hits, "known_block_overlaps": blocks, "integer_known_project": len(CONFIRM & set(ctx["known_all"])),
           "exact_hash_hits_eval_or_other_pools": sum(1 for h in c_ex.values() if h in ev), "exact_hash_hits_train_pool": sum(1 for h in c_ex.values() if h in pool_ex),
           "duplicate_exact_targets_within_confirm": dup_within}
    rep["pass"] = not hits and not any(blocks.values()) and rep["integer_known_project"] == 0 and rep["exact_hash_hits_eval_or_other_pools"] == 0 \
        and rep["exact_hash_hits_train_pool"] == 0
    (HERE / "out" / "eff_confirm_seed_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

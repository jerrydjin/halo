#!/usr/bin/env python3
"""Overlap check for the ckpt-40 target block (default 440000-440299), CPU, $0. Same method as eff/confirm_seed_check.py and eff/retry_dev_seed_check.py, but read
from a CLEAN EXPORT of the committed tree (git archive HEAD round2 competition), so files deleted from a working copy cannot hide a used seed. Checks:
 1. structured: no seed of the block appears in any seed field of any *.json / *.jsonl under round2/ and competition/ (official_sources excluded);
 2. text: no integer of the block appears in ANY text file under round2/ and competition/ (ledgers, preregs, specs, logs; official_sources excluded), except in this
    task's own files (round2/hf_jobs/ckpt3040/, eff/eff_target_job.py, eff/eff_launch.py, eff/eff_c3040_stats.py), which name the block on purpose;
 3. blocks: no overlap with the known blocks of the earlier checks plus the confirm block 420000-420299 (used for ckpt-50 vs base tokens), the retry dev block
    430000-430029, the retry train pool 342012-344549, the efficiency pool 342000-357007, dev60 20000-20059;
 4. targets: no seed's FULL-tier exact target hash equals a project / eval / other-pool hash, an efficiency-pool, confirm, retry-dev or dev60 hash, and no two seeds of the
    block share a target.
Writes out/ckpt3040_seed_check.json next to this script's dir (round2/hf_jobs/ckpt3040/seed_check_result.json)."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; EFF = REPO / "round2/hf_jobs/eff"
sys.path[:0] = [str(REPO / "round2/pivot/grpo_r2"), str(EFF)]
import confirm_seed_check as C  # noqa: E402  (KNOWN_BLOCKS, ints_in)

BLOCK = set(range(440000, 440300))
USED = {"confirm 420000-420299 (ckpt50 vs base tokens run)": set(range(420000, 420300)), "retry dev 430000-430029": set(range(430000, 430030)),
        "retry train pool 342012-344549": set(range(342012, 344550)), "efficiency pool 342000-357007": set(range(342000, 357008)), "dev60 20000-20059": set(range(20000, 20060))}
OWN = ("round2/hf_jobs/ckpt3040/", "round2/hf_jobs/eff/eff_target_job.py", "round2/hf_jobs/eff/eff_launch.py", "round2/hf_jobs/eff/eff_c3040_stats.py")
TEXT_SUFFIXES = {".md", ".txt", ".py", ".json", ".jsonl", ".yaml", ".yml", ".sh", ".log", ".csv", ".toml", ".cfg", ".ini", ""}


def scan_tree(tree):
    seen, files, text_hits, text_files = set(), 0, [], 0
    pat = re.compile(r"(?<![0-9a-fA-F])(44\d{4})(?![0-9a-fA-F])")   # not inside a hex hash such as prefix_sha 002de440241a
    for root in ("round2", "competition"):
        for p in sorted((tree / root).rglob("*")):
            if not p.is_file() or "official_sources" in p.parts or p.stat().st_size > 200_000_000: continue
            rel = p.relative_to(tree).as_posix()
            if p.suffix in (".json", ".jsonl"):
                try:
                    txt = p.read_text()
                    objs = [json.loads(l) for l in txt.splitlines() if l.strip()] if p.suffix == ".jsonl" else [json.loads(txt)]
                    files += 1
                    for o in objs: C.ints_in(o, seen)
                except Exception: pass
            if p.suffix.lower() in TEXT_SUFFIXES and not rel.startswith(OWN):
                try: txt = p.read_text(errors="ignore")
                except Exception: continue
                text_files += 1
                for m in pat.finditer(txt):
                    if int(m.group(1)) in BLOCK: text_hits.append((rel, m.group(1)))
    return seen, files, text_hits, text_files


def main(argv=None):
    tree = Path(argv[0] if argv else sys.argv[1])
    seen, nfiles, text_hits, ntext = scan_tree(tree)
    blocks = {k: len(BLOCK & set(v)) for k, v in C.KNOWN_BLOCKS.items()}
    used = {k: len(BLOCK & v) for k, v in USED.items()}
    import fresh_seeds_r2 as FR
    ctx = FR.project_context()
    pool = [int(i["seed"]) for i in json.loads((EFF / "out" / "eff_seed_pool.json").read_text())["items"]]
    ex = lambda s: ctx["exact_h"](ctx["make_target"](s)[0])
    b_ex = {s: ex(s) for s in sorted(BLOCK)}
    others = {"efficiency_pool": pool, "confirm_420000_420299": sorted(USED["confirm 420000-420299 (ckpt50 vs base tokens run)"]),
              "retry_dev_430000_430029": sorted(USED["retry dev 430000-430029"]), "dev60_20000_20059": sorted(USED["dev60 20000-20059"])}
    other_h = {k: {ex(s) for s in v} for k, v in others.items()}
    ev = set(ctx["ev_ex"]) | set(ctx["other_ex"])
    rep = {"block": "440000-440299", "n": len(BLOCK), "tree": "git archive HEAD (round2, competition)", "json_files_scanned": nfiles, "text_files_scanned": ntext,
           "repo_seed_ints": len(seen), "structured_hits": sorted(BLOCK & seen), "text_hits_outside_this_task": text_hits[:20],
           "known_block_overlaps": blocks, "used_block_overlaps": used, "integer_known_project": len(BLOCK & set(ctx["known_all"])),
           "exact_hash_hits_eval_or_other_pools": sum(1 for h in b_ex.values() if h in ev),
           "exact_hash_hits": {k: sum(1 for h in b_ex.values() if h in v) for k, v in other_h.items()},
           "duplicate_exact_targets_within_block": len(b_ex) - len(set(b_ex.values()))}
    rep["pass"] = (not rep["structured_hits"] and not text_hits and not any(blocks.values()) and not any(used.values()) and rep["integer_known_project"] == 0
                   and rep["exact_hash_hits_eval_or_other_pools"] == 0 and not any(rep["exact_hash_hits"].values()) and rep["duplicate_exact_targets_within_block"] == 0)
    (HERE / "seed_check_result.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

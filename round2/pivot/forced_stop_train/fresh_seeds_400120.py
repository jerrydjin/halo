#!/usr/bin/env python3
"""~100 FRESH L3-full seeds for the bigger screen (CPU only). Disjoint from every train / eval / holdout / dev pool, asserted in code.
Rules (stricter than pivot_seeds.py): integer seed not in any project seed set nor any pivot pool (probe/main/probe_full/main_full, used or not) nor the GRPO dataset;
FULL-tier target exact-hash not equal to any eval / ladder / R1 / pilot / pivot-pool target; structural hash not equal to any frozen/heldout eval target AND not equal to any pivot-pool target
(train-structure leakage, which the original protocol did not forbid); L3-full prompt sha not in the eval prompt corpus nor among pool prompts.
Writes out/fresh_screen_seeds.json (100 seeds + 20 spares + chunk plan from the real harness chunker)."""
import collections, hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)   # FORCED_STOP_TRAIN copy of forced_stop/fresh_seeds.py: BASE 400120, extra leak checks vs the running 400000-400119 screen
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(PIV / "modal"), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(REPO)]
from toy import make_target
from interp_splits import FROZEN, HELDOUT, exact_h, struct_h
import pivot_seeds as PS, pivot_items as PI, s1_checks as S1C
from pivot_stage_eval import chunk, MAX_BATCH, MEM_BUDGET, L3_SEEDS
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(PIV / "tok"))
N, SPARE, BASE = int(os.environ.get("FS_N", 100)), int(os.environ.get("FS_SPARE", 20)), 400120
OUT_NAME = os.environ.get("FS_OUT_NAME", "fresh_screen_seeds_400120.json")   # FS_N=200 FS_OUT_NAME=fresh_screen_seeds_400120_n200.json: the preregistered 2 x 100 design
RESERVED = set(range(400000, 400120))

pools = json.load(open(PIV / "pivot_seeds.json"))["pools"]; pool_seeds = {s for v in pools.values() for s in v}
grpo_seeds = {json.loads(l)["seed"] for l in open(REPO / "round2/pivot/grpo/data/grpo_dataset_meta.jsonl")}
sft_seeds = {r["seed"] for r in (json.loads(l) for l in open(STG / "proof/real/pivot/s1_sample/sample/filtered/sft_pivot.jsonl"))} if (STG / "proof/real/pivot/s1_sample/sample/filtered/sft_pivot.jsonl").exists() else set()
known = PS.project_seed_sets(); known_all = set().union(*known.values()) | pool_seeds | grpo_seeds | sft_seeds | RESERVED
ev = list(FROZEN) + list(HELDOUT)
ev_ex = {exact_h(make_target(s)[0]) for s in ev}; ev_st = {struct_h(make_target(s)[1]) for s in ev}
oth_ex = PS.other_exact_hashes(); pool_ex = set(); pool_st = set()
for s in pool_seeds | RESERVED:
    t, g = make_target(s); pool_ex.add(exact_h(t)); pool_st.add(struct_h(g))
skipped = collections.Counter(); picked = []; own_ex = set(); s = BASE
while len(picked) < N + SPARE:
    t, g = make_target(s); e, st_ = exact_h(t), struct_h(g)
    if s in known_all: skipped["integer_seed_known"] += 1
    elif e in ev_ex: skipped["exact_eval"] += 1
    elif st_ in ev_st: skipped["struct_eval"] += 1
    elif e in oth_ex or e in pool_ex or e in own_ex: skipped["exact_other_or_pool"] += 1
    elif st_ in pool_st: skipped["struct_pool"] += 1
    else: picked.append(s); own_ex.add(e)
    s += 1
seeds, spare = picked[:N], picked[N:]
# ---- hard assertions ----
assert len(set(picked)) == N + SPARE and min(picked) >= BASE
assert not (set(picked) & known_all) and not (set(picked) & set(range(20000, 20100))) and not (set(picked) & set(FROZEN)) and not (set(picked) & set(L3_SEEDS))
assert not (set(picked) & pool_seeds) and not (set(picked) & grpo_seeds)
assert not (set(picked) & RESERVED) and min(picked) >= 400120, "overlap with reserved 400000-400119"
assert not (set(picked) & set(range(400000, 400120)))
items = [PI.build_item(x, "L3-full") for x in picked]
rows = [{"id": it["id"], "seed": it["seed"], "stratum": "L3-full", "messages": [{"role": "user", "content": it["prompt"]}]} for it in items]
leak = S1C.leak_check(rows, S1C.eval_prompt_texts()); assert leak["pass"], leak
pool_prompt_h = {hashlib.sha256(PI.build_item(x, "L3-full")["prompt"].encode()).hexdigest() for x in pool_seeds | RESERVED}
assert not ({hashlib.sha256(it["prompt"].encode()).hexdigest() for it in items} & pool_prompt_h)
# ---- chunk plan with the real harness chunker (MAX_BATCH=30, n*L^2<=140e6) ----
def plen(it): return len(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, reasoning_effort="minimal").__class__ and tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, reasoning_effort="minimal"), add_special_tokens=False)["input_ids"])
lens = [plen(it) for it in items[:N]]
plan = [{"n": len(c), "max_len": max(lens[i] for i in c)} for c in chunk(lens)]
plan_b = [{"n": len(c), "max_len": max(lens[i] for i in c)} for c in chunk(lens, max_b=50)]
dev_lens = [plen(it) for it in (PI.bl.l3_item(x, "full") | {"id": f"d{x}"} for x in L3_SEEDS)]
out = {"seeds": seeds, "spare_seeds": spare, "n": N, "rule": "first accepted seeds >= 400120; reserved 400000-400119 (running screen) excluded by integer, exact hash, struct hash and prompt sha", "skipped_while_selecting": dict(skipped), "min": min(picked), "max": max(picked),
       "disjoint_from": {"known_project_seed_sets": sorted(known), "pivot_pools": {k: len(v) for k, v in pools.items()}, "grpo_dataset_seeds": len(grpo_seeds), "sft_row_seeds": len(sft_seeds),
                         "reserved_400000_400119_running_screen": True, "dev_E0_20000_20029": True, "heldout_20000_20099": True, "frozen_7700_7735": True},
       "hash_checks": {"exact_eval_collisions": 0, "struct_eval_collisions": 0, "struct_pool_collisions": 0, "exact_pool_other_collisions": 0, "prompt_sha_pool_collisions": 0, "leak_check_exact_prompt": leak["exact_prompt_collisions"],
                       "leak_check_target_exact": leak["target_exact_hash_collisions"], "leak_check_target_struct": leak["target_struct_hash_collisions"], "max_best_single_eval_prompt_overlap": leak["best_single_eval_prompt_overlap_fraction"]["max"]},
       "prompt_len_tokens": {"min": min(lens), "median": sorted(lens)[len(lens) // 2], "max": max(lens)}, "dev_E0_prompt_len": {"min": min(dev_lens), "median": sorted(dev_lens)[len(dev_lens) // 2], "max": max(dev_lens)},
       "chunk_plan_harness_as_is(MAX_BATCH=30)": plan, "chunk_plan_max_b50(n*L^2<=140e6 still binding)": plan_b,
       "seed_list_sha256": hashlib.sha256(json.dumps(seeds).encode()).hexdigest()}
if N == 200:
    out["launches"] = {"launch_1": seeds[:100], "launch_2": seeds[100:]}; out["launch_sha256"] = [hashlib.sha256(json.dumps(x).encode()).hexdigest() for x in (seeds[:100], seeds[100:])]
json.dump(out, open(OUT / OUT_NAME, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("seeds", "spare_seeds")}, indent=1)); print("seeds head", seeds[:5], "tail", seeds[-3:])

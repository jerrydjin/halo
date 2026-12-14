#!/usr/bin/env python3
"""Round-1 SFT data: SolverR1 trajectories (evidence-first thinking derived from visible tool outputs only) -> scorer filter
(keep success) -> per-turn rows in Mini's chat format. Protocol = eval protocol (4 tool rounds, 24 calls, strict tool parser).
Every assistant turn becomes a training row (history = eval-identical: assistant content only + tool results; the target turn
carries reasoning_content). A turn that sent a malformed call is NOT a training target (it stays in later rows' history, so the
following recovery turn is trained). Usage: build_round1.py [n_traj]"""
import json, os, re, sys, hashlib
from collections import Counter
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from toy import make_target
from loop import run
from scorer import score
from solver_r1 import SolverR1
from iprotocol import split_resp, parse_calls
from interp_splits import train_seeds, check

ROUNDS, LIMIT, EFFORT = 4, 24, "minimal"
OUTD = os.environ.get("OUT_DIR", "/tmp/halo-interp-r1/data"); os.makedirs(OUTD, exist_ok=True)   # was repo-relative; outputs go outside the tree
OUT = f"{OUTD}/interp_round1.jsonl"


def rows_from(rec):
    rows, msgs = [], rec["msgs"]; hist = [msgs[0]]
    for j, t in enumerate(rec["turns"]):
        th, ans, left = split_resp(t["text"])
        assert left and th.strip() and ans.strip()
        nxt = msgs[2 * j + 2]["content"] if 2 * j + 2 < len(msgs) else ""
        if "ERROR:" not in nxt:
            rows.append({"messages": hist + [{"role": "assistant", "content": ans.strip(), "reasoning_content": th.strip()}],
                         "reasoning_effort": EFFORT, "seed": rec["seed"], "turn": j, "recovery": "ERROR:" in hist[-1]["content"] if j else False})
        if 2 * j + 2 < len(msgs):
            hist = msgs[: 2 * j + 3]
    return rows


def main(n_traj):
    seeds, skipped = train_seeds(n_traj)
    json.dump(seeds, open(f"{OUTD}/train_seeds_r1.json", "w"))
    T, G = zip(*[make_target(s) for s in seeds])
    recs = run(list(T), SolverR1(ROUNDS, LIMIT, rng_seed=1), lambda r, n: 512, log=lambda *_: None, rounds=ROUNDS, limit=LIMIT)
    buckets, kept, rows = Counter(), [], []
    for t, g, r in zip(T, G, recs):
        s = score(t, g, r); buckets[s["bucket"]] += 1
        if s["bucket"] == "success":
            kept.append(r); rows += rows_from(r)
    for row in rows:  # every row's history is an exact prefix of its eval transcript
        h = row["messages"][:-1]; assert h == next(r for r in kept if r["seed"] == row["seed"])["msgs"][: len(h)]
    with open(OUT, "w") as f:
        for row in rows: f.write(json.dumps(row) + "\n")
    json.dump(kept, open(f"{OUTD}/kept_records.json", "w"))
    fr = Counter(r["final"]["round"] for r in kept); calls = Counter(r["calls_used"] for r in kept)
    feats = Counter()
    for r in kept:
        txt = "\n".join(split_resp(t["text"])[1] for t in r["turns"][:-1])
        cs = parse_calls(txt)
        feats["L1_ablate_test"] += any(a == "ablate" and re.fullmatch(r"L1\.\d", b.get("component", "")) for a, b in cs)
        feats["L1_patch_test"] += any(a == "patch" for a, b in cs)
        feats["L1_steer_test"] += any(a == "steer" for a, b in cs)
        feats["joint_ablation_before_claim"] += any(a == "ablate" and re.fullmatch(r"L1\.\d,L2\.\d", b.get("component", "")) for a, b in cs)
        feats["malformed_then_recovered"] += any("ERROR:" in m["content"] for m in r["msgs"] if m["role"] == "user")
        feats["gate_probe_rounds_ge1"] += any(a == "read_activations" and b.get("layer") == "L2" for t in r["turns"][1:-1] for a, b in parse_calls(split_resp(t["text"])[1]))
    stats = {"trajectories": len(recs), "train_seed_range": [seeds[0], seeds[-1]], "skipped_colliding": skipped,
             "split_check": check(seeds), "scorer_buckets": dict(buckets), "kept_success": len(kept), "rows": len(rows),
             "recovery_rows": sum(r["recovery"] for r in rows), "rows_per_turn_index": dict(sorted(Counter(r["turn"] for r in rows).items())),
             "claim_round_dist": dict(sorted(fr.items())), "tool_rounds_dist": dict(sorted(Counter(r["final"]["round"] for r in kept).items())),
             "calls_used_dist": dict(sorted(calls.items())), "calls_mean": round(sum(r["calls_used"] for r in kept) / len(kept), 2),
             "trajectories_with": dict(feats),
             "sha256_16": hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16]}
    json.dump(stats, open(f"{OUTD}/interp_round1_stats.json", "w"), indent=1); print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 560)

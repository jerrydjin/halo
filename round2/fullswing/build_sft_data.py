#!/usr/bin/env python3
"""FULL swing arm (a), Part A: scripted-expert SFT rows (CPU, numpy only, no torch, no network).

  seeds   train_seeds(n) from 600000 upward; a seed is skipped when its target collides by interp_splits.exact_h or struct_h
          with any RESERVED range (FROZEN 7700-7735, FULL dev 20000-20099, L3 screens 400000-400319, FULL screen/spare 500000-510099).
  expert  solver_r1.SolverR1(4, 24, rng_seed=1) behind a generator adapter (`guarded`): it sees a GuardedTarget (only "seed" readable)
          and a GuardedEnv (only its own `_r1` scratch attribute); every other read raises LeakError. Tool calls run on the REAL
          InterpEnv inside loop.run (rounds 4, limit 24, cap 2048), exactly the eval protocol.
  filter  official scorer.score; only bucket "success" is kept; first prompt == iprotocol.first_prompt(target, 24, 4).
  rows    build_round1.rows_from (per-turn rows, eval-identical history, effort "minimal"), build_round1's history-prefix assertion,
          r1_leak_check.check_row on every row (0 violations or exit 1).
Usage: python round2/fullswing/build_sft_data.py [--n 240] [--out-dir round2/fullswing/data]"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENV_DIR = REPO / "competition" / "interp_env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from toy import make_target                       # noqa: E402
from loop import run as run_loop                  # noqa: E402
from scorer import score                          # noqa: E402
from solver_r1 import SolverR1                    # noqa: E402
from iprotocol import first_prompt                # noqa: E402
from interp_splits import exact_h, struct_h       # noqa: E402
from build_round1 import rows_from                # noqa: E402
from r1_leak_check import check_row               # noqa: E402

ROUNDS, LIMIT, CAP = 4, 24, 2048
EXPERT_RNG_SEED = 1
TRAIN_BASE = 600000
DEFAULT_N = 240
RESERVED = ((7700, 7736), (20000, 20100), (400000, 400320), (500000, 510100))   # half-open [lo, hi)
OUT_DIR = HERE / "data"


class LeakError(RuntimeError):
    """The expert tried to read privileged state (ground truth, weights, the env's internals)."""


class GuardedTarget(Mapping):
    """The target as the expert may see it: only "seed" is readable. Any other key (params, target_output, ...) raises LeakError,
    including through .get / `in` / dict(...)."""

    __slots__ = ("_seed",)

    def __init__(self, seed):
        object.__setattr__(self, "_seed", int(seed))

    def __getitem__(self, key):
        if key == "seed":
            return self._seed
        raise LeakError(f"expert read target[{key!r}]")

    def __iter__(self):
        return iter(("seed",))

    def __len__(self):
        return 1

    def __setattr__(self, name, value):
        raise LeakError(f"expert wrote target.{name}")


class GuardedEnv:
    """Stands in for the InterpEnv the expert receives: the only readable/writable attribute is `_r1` (the solver's own scratch
    state). `t`, `M`, `ledger`, `call`, `used` or anything else raises LeakError. A missing `_r1` raises AttributeError, so
    getattr(env, "_r1", None) works as the solver expects."""

    __slots__ = ("_GuardedEnv__state",)

    def __init__(self):
        object.__setattr__(self, "_GuardedEnv__state", {})

    def __getattribute__(self, name):
        if name == "_r1":
            st = object.__getattribute__(self, "_GuardedEnv__state")
            if "_r1" in st:
                return st["_r1"]
            raise AttributeError("_r1")
        if name == "__class__":
            return object.__getattribute__(self, name)
        raise LeakError(f"expert read env.{name}")

    def __setattr__(self, name, value):
        if name != "_r1":
            raise LeakError(f"expert wrote env.{name}")
        object.__getattribute__(self, "_GuardedEnv__state")["_r1"] = value

    def __delattr__(self, name):
        raise LeakError(f"expert deleted env.{name}")


def guarded(gen):
    """Adapter around loop.run's gen(msgs_list, max_new, metas): metas (target, InterpEnv, round) reach `gen` as
    (GuardedTarget, GuardedEnv, round). One GuardedEnv per real env, kept for the whole episode. Messages are copied."""
    shadows = {}

    def guarded_gen(msgs_list, max_new, metas):
        gm = []
        for t, env, rnd in metas:
            key = id(env)
            if key not in shadows:
                shadows[key] = (env, GuardedEnv())      # holding env keeps its id unique for the run
            gm.append((GuardedTarget(t["seed"]), shadows[key][1], rnd))
        return gen([[dict(m) for m in msgs] for msgs in msgs_list], max_new, gm)

    return guarded_gen


def guarded_expert():
    return guarded(SolverR1(ROUNDS, LIMIT, rng_seed=EXPERT_RNG_SEED))


def run_expert(targets, gen=None):
    """loop.run with the guarded expert on the real InterpEnv (eval protocol: rounds 4, limit 24, cap 2048)."""
    return run_loop(list(targets), gen or guarded_expert(), caps=lambda r, n: CAP, log=lambda *_: None, rounds=ROUNDS, limit=LIMIT)


# ---------------------------------------------------------------- seeds
def in_reserved(seed):
    return any(lo <= seed < hi for lo, hi in RESERVED)


@lru_cache(maxsize=1)
def reserved_hashes():
    ex, st = set(), set()
    for lo, hi in RESERVED:
        for s in range(lo, hi):
            t, g = make_target(s)
            ex.add(exact_h(t)); st.add(struct_h(g))
    return frozenset(ex), frozenset(st)


def train_seeds(n):
    """-> (seeds, skipped): the first n seeds >= TRAIN_BASE whose target collides with no reserved target."""
    ex, st = reserved_hashes()
    out, s, skipped = [], TRAIN_BASE, []
    while len(out) < n:
        assert not in_reserved(s), f"train seed {s} lies in a reserved range"
        t, g = make_target(s)
        if exact_h(t) in ex or struct_h(g) in st:
            skipped.append(s)
        else:
            out.append(s)
        s += 1
    return out, skipped


def leak_report(seeds, skipped):
    ex, st = reserved_hashes()
    seed_ov = [s for s in seeds if in_reserved(s)]
    exact_ov = [s for s in seeds if exact_h(make_target(s)[0]) in ex]
    struct_ov = [s for s in seeds if struct_h(make_target(s)[1]) in st]
    return {"n": len(seeds), "train_range": [seeds[0], seeds[-1]] if seeds else None, "skipped": len(skipped), "skipped_seeds": skipped,
            "reserved_ranges": [[lo, hi - 1] for lo, hi in RESERVED], "reserved_targets": sum(hi - lo for lo, hi in RESERVED),
            "reserved_exact_hashes": len(ex), "reserved_struct_hashes": len(st),
            "overlaps": {"seed": len(seed_ov), "exact": len(exact_ov), "struct": len(struct_ov)},
            "pass": not (seed_ov or exact_ov or struct_ov)}


# ---------------------------------------------------------------- stats helpers
def pctl(xs, q):
    """Nearest-rank percentile (deterministic, no interpolation)."""
    xs = sorted(xs)
    if not xs:
        return None
    k = max(1, -(-q * len(xs) // 100))
    return xs[int(k) - 1]


def per_input_reads(rec):
    return [e for e in rec.get("ledger", []) if e.get("ok") and e["tool"] == "read_activations" and isinstance(e["args"].get("inputs"), list)]


def per_input_calls(rec):
    return [e for e in rec.get("ledger", []) if e.get("ok") and isinstance(e["args"].get("inputs"), list)]


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- build
def build(n=DEFAULT_N, out_dir=OUT_DIR, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    seeds, skipped = train_seeds(n)
    rep = leak_report(seeds, skipped)
    (out_dir / "train_seeds.json").write_text(json.dumps(seeds))
    (out_dir / "leak_report.json").write_text(json.dumps(rep, indent=1))
    if not rep["pass"]:
        raise SystemExit(f"leak report failed: {rep['overlaps']}")
    T, G = zip(*[make_target(s) for s in seeds])
    recs = run_expert(T)
    buckets, kept, rows = Counter(), [], []
    for t, g, r in zip(T, G, recs):
        assert r["msgs"][0]["role"] == "user" and r["msgs"][0]["content"] == first_prompt(t, LIMIT, ROUNDS), f"first prompt differs, seed {t['seed']}"
        b = score(t, g, r)["bucket"]; buckets[b] += 1
        if b == "success":
            kept.append(r); rows += rows_from(r)
    by_seed = {r["seed"]: r for r in kept}
    for row in rows:   # build_round1.main's assertion: every row's history is an exact prefix of its eval transcript
        h = row["messages"][:-1]
        assert h == by_seed[row["seed"]]["msgs"][: len(h)], f"history is not an eval prefix: seed {row['seed']} turn {row['turn']}"
    viol = Counter(); bad = []
    for row in rows:
        v = check_row(row)
        for x in v:
            viol[x.split(":")[0]] += 1
        if v:
            bad.append({"seed": row["seed"], "turn": row["turn"], "violations": v[:3]})
    rows_p = out_dir / "sft_rows.jsonl"
    with open(rows_p, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(out_dir / "kept_records.json.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(json.dumps(kept).encode())
    probe = sum(bool(per_input_reads(r)) for r in kept); anyin = sum(bool(per_input_calls(r)) for r in kept)
    chars = [len(row["messages"][-1]["reasoning_content"]) for row in rows]
    stats = {
        "n_seeds": len(seeds), "train_seed_range": rep["train_range"], "skipped_colliding": rep["skipped"], "leak_report_pass": rep["pass"],
        "expert": f"SolverR1({ROUNDS}, {LIMIT}, rng_seed={EXPERT_RNG_SEED}) guarded; loop.run rounds={ROUNDS} limit={LIMIT} cap={CAP}",
        "expert_success_rate": round(buckets["success"] / len(seeds), 4), "scorer_buckets": dict(sorted(buckets.items())),
        "kept": len(kept), "rows": len(rows), "recovery_rows": sum(bool(r["recovery"]) for r in rows),
        "rows_per_turn_index": {str(k): v for k, v in sorted(Counter(r["turn"] for r in rows).items())},
        "calls_used_dist": {str(k): v for k, v in sorted(Counter(r["calls_used"] for r in kept).items())},
        "claim_round_dist": {str(k): v for k, v in sorted(Counter(r["final"]["round"] for r in kept).items())},
        "per_input_read_activations_rate": round(probe / len(kept), 4) if kept else None,
        "per_input_any_call_rate": round(anyin / len(kept), 4) if kept else None,
        "reasoning_chars_per_row": {"p10": pctl(chars, 10), "p50": pctl(chars, 50), "p90": pctl(chars, 90), "max": max(chars, default=None)},
        "leak_check": {"rows_checked": len(rows), "rows_with_violations": len(bad), "violations_by_kind": dict(viol), "first": bad[:5]},
        "reasoning_effort": sorted({r["reasoning_effort"] for r in rows}),
        "sft_rows_sha256": sha256_file(rows_p), "sft_rows_bytes": rows_p.stat().st_size,
        "kept_records_gz_sha256": sha256_file(out_dir / "kept_records.json.gz"),
    }
    (out_dir / "sft_stats.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps({k: stats[k] for k in ("n_seeds", "expert_success_rate", "scorer_buckets", "kept", "rows", "per_input_read_activations_rate",
                                         "sft_rows_sha256")}))
    if bad:
        raise SystemExit(f"r1_leak_check: {len(bad)} rows with violations {dict(viol)}")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    build(a.n, a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

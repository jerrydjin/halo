#!/usr/bin/env python3
"""FULL swing arm (b), Part B: DAgger-1 rows, the expert's next action on ckpt-50's own states (CPU, numpy only, no torch, no network).

  input   eval_interp records of kind dagsample (seeds 610013-610072, rounds 4, limit 24, cap 2048); every seed is checked against
          build_sft_data.RESERVED plus arm (a)'s train range 600000-600242 (exact_h on the target, struct_h on the ground truth).
  states  state r of a record = its transcript before the model's turn r (msgs[:2r+1]), r = 0..R-1.
  replay  loop.run on a fresh real InterpEnv: rounds < r send the recorded turn text verbatim, rounds >= r the guarded PrefixExpert;
          the replayed msgs[:2r+1] must equal the recorded ones (else the state is dropped, "replay_mismatch").
  keep    the expert's continuation scores bucket "success" (official scorer); row = build_round1.rows_from row for turn r.
          A final claim of ckpt-50 with comps_ok keeps ckpt-50's own claim turn for that state instead (no expert row there).
  weight  an expert row whose target makes a per-input read_activations call is written twice.
Usage: python round2/fullswing/build_dagger_data.py --records DIR [--out-dir round2/fullswing/data/dagger]"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_sft_data as A                        # noqa: E402  (also puts competition/interp_env on sys.path)
from build_round1 import rows_from                # noqa: E402
from eval_metrics import bucket as metrics_bucket  # noqa: E402
from interp_splits import exact_h, struct_h       # noqa: E402
from loop import run as run_loop                  # noqa: E402
from protocol import parse_calls                  # noqa: E402
from r1_leak_check import Seen, check_row         # noqa: E402
from scorer import score                          # noqa: E402
from solver_r1 import END, HALVES, L2ALL, T0, TE, Obs, SolverR1, parse_results  # noqa: E402
from toy import make_target                       # noqa: E402

SAMPLE_SEEDS = (610013, 610073)                    # half-open; prereg amendment 1
ARM_A_TRAIN = (600000, 600243)                     # half-open; arm (a) train seeds 600000-600242
RESERVED = A.RESERVED + (ARM_A_TRAIN,)
OUT_DIR = HERE / "data" / "dagger"
PREFIX_ERRORS = (AttributeError, TypeError, ValueError, KeyError, IndexError)
# rows_from walks a record from turn 0; turns before r only pad the index (their rows are discarded, history comes from msgs).
_PAD_TURN = {"text": T0 + "pad" + TE + "<|message_model|><|content_text|>pad" + END}


PROBE_KIND = {"onehot16": "all-zero, one-hot and all-but-one", "onehot8": "one-hot", "allbutone8": "all-but-one"}  # solver_r1 round 0
COMP_RE = r"L[12]\.[0-7]"
SWEEP_NEXT = "Next: ablate each L2 neuron over all inputs to see which one moves y{k}."
HALVES_NEXT = "Next: ablate the two halves of L2 over all inputs to see which half moves y{k}."
READ_NEXT = "Next: read {layers} on {n} {kind} inputs to get firing tables."
ALIGN_NEXT = "Next: read {ly} on {n} inputs already read in {other}, to compare L1 firing with {m}."
ALIGN_CAP = 16                                     # tools.MAX_IN


class ResumableSolverR1(SolverR1):
    """SolverR1 resumed on a prefix that skipped its round 0. At round r > 0 with no L2 driver and no hot half in sight, it first
    sends the missing round-0 evidence itself (its style's L2 ablations not yet seen, plus a P0 read of every layer with no
    per-input activations), in one turn, or sends nothing when those calls exceed the budget left. With the driver known but no
    input read in both layers, it reads L1 on L2's inputs. Otherwise SolverR1.step runs unchanged."""

    def step(self, st, rnd, new):
        if rnd == 0:
            return super().step(st, rnd, new)
        obs, S, k = st["O"], st["S"], st["O"].k
        m = obs.m()
        if m is None and obs.hot_half() is None:
            pool, line = (L2ALL, SWEEP_NEXT) if S["l2"] == "sweep" else (HALVES, HALVES_NEXT)
            abl = [c for c in pool if c not in obs.drops]
            if not abl:
                return super().step(st, rnd, new)                    # every ablation of its style seen: SolverR1's own dead end
            empty = [ly for ly in ("L1", "L2") if not obs.acts[ly]]
            calls = [("ablate", {"component": c, "inputs": "all"}) for c in abl]
            calls += [("read_activations", {"layer": ly, "inputs": st["P0"]}) for ly in empty]
            L = self.seen_lines(st, new)
            if len(calls) > self.limit - obs.used:
                return L + ["So: no L2 neuron stands out yet."], None, None   # catch-up does not fit: no row from this state
            L.append(line.format(k=k))
            if empty:
                L.append(READ_NEXT.format(layers=" and ".join(empty), n=len(st["P0"]), kind=PROBE_KIND.get(S["probe0"], "random")))
            return L, calls, None
        if m is not None and obs.acts["L1"] and obs.acts["L2"] and obs.cands(m)[0] is None:
            xs = [x for x in obs.acts["L2"] if x not in obs.acts["L1"]][:ALIGN_CAP]
            if not 0 < len(xs) <= self.limit - obs.used:
                return super().step(st, rnd, new)
            L = self.seen_lines(st, new)
            if "m" not in st["said"] and L:                           # an inference needs evidence earlier in the same turn
                st["said"].add("m")
                L.append(f"So: {m} is the L2 neuron that drives y{k}.")
            L.append(ALIGN_NEXT.format(ly="L1", n=len(xs), other="L2", m=m))
            return L, [("read_activations", {"layer": "L1", "inputs": xs})], None
        return super().step(st, rnd, new)


def catch_up_violations(row):
    """r1_leak_check.check_row for a DAgger row, with its turn-0-only rules lifted for ResumableSolverR1's catch-up statements at
    turn > 0: each is re-checked here against the transcript (r1_leak_check.Seen) and must name nothing the evidence derives."""
    v = check_row(row)
    msgs = row["messages"]
    tgt = msgs[-1]
    S = Seen(msgs[0]["content"], [m["content"] for m in msgs[1:-1] if m["role"] == "user"])
    if S.n_results == 0:
        return v
    lines = [x for x in tgt.get("reasoning_content", "").split("\n") if x.strip()]
    calls = parse_calls(tgt["content"])
    k, drv = S.k, S.driver()
    own, excused, catch = [], set(), False
    for line in lines:
        why = None
        if line in (SWEEP_NEXT.format(k=k), HALVES_NEXT.format(k=k)):
            pool = L2ALL if "each L2 neuron" in line else HALVES
            want = [("ablate", {"component": c, "inputs": "all"}) for c in pool if c not in S.drop]
            got = [(t, a) for t, a in calls if t == "ablate"]
            why = None if drv is None and S.half() is None and want and got == want else "catch-up ablation not derivable"
            excused |= {f"call target not supported by evidence: ablate {a['component']}" for _, a in want}
        elif r := re.fullmatch(r"Next: read (L1|L2|L1 and L2) on (\d+) (.+) inputs to get firing tables\.", line):
            layers = r.group(1).split(" and ")
            got = {a["layer"]: a["inputs"] for t, a in calls if t == "read_activations" and isinstance(a.get("inputs"), list)}
            ok = (drv is None and layers == [ly for ly in ("L1", "L2") if not S.act[ly]] and r.group(3) in (*PROBE_KIND.values(), "random")
                  and all(len(got.get(ly, [])) == int(r.group(2)) for ly in layers))
            why = None if ok else "catch-up read not derivable"
        elif r := re.fullmatch(rf"Next: read (L1) on (\d+) inputs already read in (L2), to compare L1 firing with ({COMP_RE})\.", line):
            xs = next((a["inputs"] for t, a in calls if t == "read_activations" and a.get("layer") == "L1"), None)
            ok = (drv == r.group(4) and S.act["L1"] and S.act["L2"] and S.cands(drv)[0] is None and xs is not None
                  and len(xs) == int(r.group(2)) and set(xs) <= set(S.act["L2"]) and not set(xs) & set(S.act["L1"]))
            why = None if ok else "alignment read not derivable"
        else:
            continue
        catch = True
        excused |= {x for x in v if x.endswith(": " + line[:90])}
        if why:
            own.append(f"{why}: {line[:90]}")
    if not catch:
        return v
    nothing_seen = not any(o.startswith("ERROR:") or t in ("patch", "steer") or (t == "ablate" and a.get("inputs") == "all")
                           or (t == "read_activations" and isinstance(a.get("inputs"), list)) for _, t, a, o in S.last)
    if nothing_seen and not any(x.startswith("Seen:") for x in lines):
        excused.add("turn does not open with evidence")              # the latest results hold no statement of the grammar
    return [x for x in v if x not in excused] + own


class PrefixExpert:
    """SolverR1 resumed at round r > 0 of someone else's transcript. On its first call for an env it builds the solver's state by
    running the solver's round 0 on the first prompt alone (same state, style and RNG, so the same probe set P0; that output is
    discarded), then ingests every results message of the prefix but the last; the solver's own call ingests the last one and uses
    its events as `new`. Reads only msgs, target["seed"] and env._r1."""

    def __init__(self, solver):
        self.solver = solver

    def __call__(self, msgs_list, cap, metas):
        for msgs, (t, env, rnd) in zip(msgs_list, metas):
            if rnd > 0 and getattr(env, "_r1", None) is None:
                self.solver([msgs[:1]], cap, [(t, env, 0)])
                st = env._r1
                st.pop("erred", None); st["err_turns"] = []     # round 0 was not played, so no malformed call was sent in it
                for m in msgs[2:-1:2]:
                    st["O"].ingest(m["content"])
        return self.solver(msgs_list, cap, metas)


def guarded_prefix_expert():
    return A.guarded(PrefixExpert(ResumableSolverR1(A.ROUNDS, A.LIMIT, rng_seed=A.EXPERT_RNG_SEED)))


def replay_gen(rec, r, expert):
    """loop.run gen for one target: the recorded turn text for rounds < r, `expert` from round r on."""
    def gen(msgs_list, cap, metas):
        rnd = metas[0][2]
        if rnd < r:
            t = rec["turns"][rnd]
            return [(t["text"], t["n_tokens"], t["finished"])]
        return expert(msgs_list, cap, metas)
    return gen


def play(target, gen):
    return run_loop([target], gen, caps=lambda rnd, n: A.CAP, log=lambda *_: None, rounds=A.ROUNDS, limit=A.LIMIT)[0]


# ---------------------------------------------------------------- seeds
@lru_cache(maxsize=1)
def reserved_hashes():
    ex, st = set(), set()
    for lo, hi in RESERVED:
        for s in range(lo, hi):
            t, g = make_target(s)
            ex.add(exact_h(t)); st.add(struct_h(g))
    return frozenset(ex), frozenset(st)


def seed_violations(seeds):
    """-> {seed: [reasons]} for seeds outside the sampling block or colliding with a reserved target."""
    ex, st = reserved_hashes(); bad = {}
    for s in seeds:
        why = []
        if not SAMPLE_SEEDS[0] <= s < SAMPLE_SEEDS[1]:
            why.append("outside_sampling_block")
        if any(lo <= s < hi for lo, hi in RESERVED):
            why.append("in_reserved_range")
        t, g = make_target(s)
        if exact_h(t) in ex:
            why.append("exact_collision")
        if struct_h(g) in st:
            why.append("struct_collision")
        if why:
            bad[s] = why
    return bad


def leak_report(seeds):
    ex, st = reserved_hashes(); bad = seed_violations(seeds)
    return {"n": len(seeds), "seeds": [min(seeds), max(seeds)] if seeds else None, "sampling_block": [SAMPLE_SEEDS[0], SAMPLE_SEEDS[1] - 1],
            "reserved_ranges": [[lo, hi - 1] for lo, hi in RESERVED], "reserved_targets": sum(hi - lo for lo, hi in RESERVED),
            "reserved_exact_hashes": len(ex), "reserved_struct_hashes": len(st),
            "violations": {str(s): v for s, v in sorted(bad.items())}, "pass": not bad}


# ---------------------------------------------------------------- per-state helpers
def prefix_readable(msgs):
    """The prefix's results messages parse, and the expert's reader (solver_r1.Obs) and the leak checker's independent reader
    (r1_leak_check.Seen) see the same drops, activations and causal tests. Reads msgs only."""
    k = int(re.search(r"makes output y(\d)", msgs[0]["content"]).group(1))
    results = [m["content"] for m in msgs[2::2]]
    try:
        O = Obs(k)
        for x in results:
            O.ingest(x)
        S = Seen(msgs[0]["content"], results)
    except PREFIX_ERRORS:
        return False
    return O.drops == S.drop and O.acts == S.act and set(O.causal) == set(S.patch) | set(S.steer)


def calls_used_before(msgs, r):
    return parse_results(msgs[2 * r]["content"])[0] if r else 0


def row_for_turn(rec, r):
    """build_round1.rows_from's row for turn r of rec, or None (rows_from trains no turn whose calls were rejected)."""
    view = {"seed": rec["seed"], "msgs": rec["msgs"], "turns": [_PAD_TURN] * r + rec["turns"][r:r + 1]}
    return next((row for row in rows_from(view) if row["turn"] == r), None)


def is_probing(row):
    return any(t == "read_activations" and isinstance(a.get("inputs"), list) for t, a in parse_calls(row["messages"][-1]["content"]))


def find_records(path):
    p = Path(path)
    if p.is_file():
        return p
    pref = p / "trained" / "repeat0" / "records.json"
    if pref.is_file():
        return pref
    found = sorted(p.rglob("records.json"))
    if len(found) != 1:
        raise SystemExit(f"--records {p}: expected one records.json, found {len(found)}")
    return found[0]


def states_of(rec, target, gt):
    """-> list of (state, row or None) for every state of one record. state = the states.jsonl entry."""
    msgs, R, out = rec["msgs"], len(rec["turns"]), []
    own = rec.get("final") and rec["final"].get("claim") is not None and score(target, gt, rec).get("comps_ok")
    for r in range(R):
        st = {"seed": rec["seed"], "turn": r, "calls_used_before": calls_used_before(msgs, r)}
        if own and r == rec["final"]["round"] == R - 1:
            cont = play(target, replay_gen(rec, R, None))
            row = row_for_turn(cont, r) if cont["msgs"] == msgs and cont["final"] == rec["final"] else None
            st.update(type="own_claim", status="kept" if row else "dropped", reason="kept" if row else "own_claim_unrenderable",
                      fn_ok=bool(score(target, gt, rec)["fn_ok"]))
            out.append((st, row)); continue
        if not prefix_readable(msgs[:2 * r + 1]):
            out.append((dict(st, type="expert", status="dropped", reason="prefix_unreadable"), None)); continue
        cont = play(target, replay_gen(rec, r, guarded_prefix_expert()))
        if cont["msgs"][:2 * r + 1] != msgs[:2 * r + 1]:
            out.append((dict(st, type="expert", status="dropped", reason="replay_mismatch"), None)); continue
        s = score(target, gt, cont); b = metrics_bucket(s, cont)
        st.update(type="expert", expert_bucket=b, expert_calls=cont["calls_used"] - st["calls_used_before"])
        row = row_for_turn(cont, r) if b == "success" else None
        if b != "success":
            st.update(status="dropped", reason=f"expert_fail_{b}")
        elif row is None:
            st.update(status="dropped", reason="expert_turn_rejected")
        else:
            st.update(status="kept", reason="kept", expert_next_calls=len(parse_calls(row["messages"][-1]["content"])), probing=is_probing(row))
        out.append((st, row))
    for st, row in out:
        if row is not None:
            assert row["messages"][:-1] == msgs[:2 * st["turn"] + 1], f"row history is not the model prefix: seed {rec['seed']} turn {st['turn']}"
    return out


def dist(xs):
    return {str(k): v for k, v in sorted(Counter(xs).items())}


# ---------------------------------------------------------------- build
def build(records_path, out_dir=OUT_DIR, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    src = find_records(records_path)
    recs = sorted(json.loads(src.read_text()), key=lambda r: r["seed"])
    seeds = [r["seed"] for r in recs]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"duplicate seeds in {src}")
    rep = leak_report(seeds)
    (out_dir / "leak_report.json").write_text(json.dumps(rep, indent=1))
    if not rep["pass"]:
        raise SystemExit(f"seed check failed: {rep['violations']}")
    states, rows = [], []
    for rec in recs:
        target, gt = make_target(rec["seed"])
        for st, row in states_of(rec, target, gt):
            states.append(st)
            if row is not None:
                rows.append((st, row))
    viol = Counter(); bad = []
    for st, row in rows:
        if st["type"] == "expert":
            v = catch_up_violations(row)
            for x in v:
                viol[x.split(":")[0]] += 1
            if v:
                bad.append({"seed": row["seed"], "turn": row["turn"], "violations": v[:3]})
    rows_p = out_dir / "rows.jsonl"; written = 0
    with open(rows_p, "w") as f:
        for st, row in rows:
            n = 2 if st["type"] == "expert" and st["probing"] else 1
            f.write((json.dumps(row) + "\n") * n); written += n
    with open(out_dir / "states.jsonl.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write("".join(json.dumps(s, sort_keys=True) + "\n" for s in states).encode())
    expert_ran = [s for s in states if "expert_bucket" in s]
    kept = [s for s in states if s["status"] == "kept"]
    kept_expert = [s for s in kept if s["type"] == "expert"]; own = [s for s in kept if s["type"] == "own_claim"]
    probing = sum(s["probing"] for s in kept_expert)
    stats = {
        "records": len(recs), "records_file": str(src), "seed_range": rep["seeds"], "leak_report_pass": rep["pass"],
        "expert": f"PrefixExpert(ResumableSolverR1({A.ROUNDS}, {A.LIMIT}, rng_seed={A.EXPERT_RNG_SEED})) guarded; "
                  f"loop.run rounds={A.ROUNDS} limit={A.LIMIT} cap={A.CAP}",
        "states": len(states), "kept": len(kept),
        "dropped_by_reason": dist(s["reason"] for s in states if s["status"] == "dropped"),
        "replay_mismatch": sum(s["reason"] == "replay_mismatch" for s in states),
        "expert_continuations": len(expert_ran),
        "expert_continuation_success_rate": round(sum(s["expert_bucket"] == "success" for s in expert_ran) / len(expert_ran), 4) if expert_ran else None,
        "expert_continuation_buckets": dist(s["expert_bucket"] for s in expert_ran),
        "rows_by_type": {"expert": len(kept_expert), "own_claim": len(own)},
        "own_claim_rows": len(own), "own_claim_rows_fn_ok": sum(s["fn_ok"] for s in own),
        "probing_rows": probing, "probing_share": round(probing / len(kept_expert), 4) if kept_expert else None,
        "rows": len(rows), "written": written,
        "rows_per_turn_index": dist(s["turn"] for s in kept),
        "expert_calls_per_kept_state": dist(s["expert_calls"] for s in kept_expert),
        "expert_next_turn_calls_per_kept_state": dist(s["expert_next_calls"] for s in kept_expert),
        "leak_check": {"rows_checked": len(kept_expert), "rows_with_violations": len(bad), "violations_by_kind": dict(sorted(viol.items())),
                       "first": bad[:5]},
        "rows_sha256": A.sha256_file(rows_p), "rows_bytes": rows_p.stat().st_size,
        "states_gz_sha256": A.sha256_file(out_dir / "states.jsonl.gz"),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps({k: stats[k] for k in ("records", "states", "kept", "dropped_by_reason", "expert_continuation_success_rate",
                                         "rows_by_type", "probing_rows", "written", "rows_sha256")}))
    if bad:
        raise SystemExit(f"r1_leak_check: {len(bad)} expert rows with violations {dict(viol)}")
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", required=True, help="eval_interp output dir of kind dagsample, or a records.json")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    build(a.records, a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

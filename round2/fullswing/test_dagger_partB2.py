"""CPU tests of spec B2 (build_dagger_data.ResumableSolverR1): on ckpt-50-like prefixes that skipped the solver's round 0, the
PrefixExpert sends the missing round-0 evidence itself, its states at turns >= 1 reach scorer success, and its rows pass the leak
check. Seeds 900000+ (outside every reserved range); states_of is called directly, so build's sampling-block check is not involved."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import build_dagger_data as B  # noqa: E402
import build_sft_data as A  # noqa: E402
from build_sft_data import LeakError  # noqa: E402
from r1_leak_check import check_row  # noqa: E402
from solver_r1 import ALLX, L2ALL  # noqa: E402
from toy import make_target  # noqa: E402

SEEDS = range(900000, 900020)
ONEHOT8 = ["".join("1" if i == j else "0" for i in range(8)) for j in range(8)]


def _turn(calls):
    body = "\n".join(f"CALL {t} {json.dumps(a)}" for t, a in calls) or "nothing to add"
    return B.T0 + "x" + B.TE + "<|message_model|><|content_text|>" + body + B.END


def scripted(by_round):
    """A fake ckpt-50: round r sends by_round(seed, r) (a list of calls), the same every episode."""
    def gen(msgs_list, cap, metas):
        return [(_turn(by_round(t["seed"], rnd)), 0, True) for _, (t, _, rnd) in zip(msgs_list, metas, strict=True)]
    return gen


def run_read_all(seed, rnd):
    if rnd == 0:
        return [("run", {"inputs": "all"}), ("read_activations", {"layer": "L1", "inputs": "all"}),
                ("read_activations", {"layer": "L2", "inputs": "all"})]
    return [("run", {"inputs": "all"})]


def random_ablations(seed, rnd):
    comps = [f"L{1 + (seed + rnd + j) % 2}.{(seed * 7 + 3 * rnd + j) % 8}" for j in range(2)]
    return [("ablate", {"component": c, "inputs": "all"}) for c in comps]


def disjoint_reads(seed, rnd):
    """Full L2 sweep plus L1 and L2 reads on disjoint inputs: the driver is known, no input is read in both layers."""
    if rnd == 0:
        return ([("ablate", {"component": c, "inputs": "all"}) for c in L2ALL]
                + [("read_activations", {"layer": "L1", "inputs": ONEHOT8}),
                   ("read_activations", {"layer": "L2", "inputs": [ALLX[i] for i in (3, 5, 6, 9, 10, 12, 17, 18)]})])
    return [("run", {"inputs": "all"})]


def spend(n):
    def policy(seed, rnd):
        return [("run", {"inputs": "all"})] * (n if rnd == 0 else 0)
    return policy


def record(seed, policy):
    t, _ = make_target(seed)
    return B.run_loop([t], scripted(policy), caps=lambda r, n: A.CAP, log=lambda *_: None, rounds=A.ROUNDS, limit=A.LIMIT)[0]


def states(policy, seeds=SEEDS):
    out = []
    for s in seeds:
        rec = record(s, policy)
        t, g = make_target(s)
        out += B.states_of(rec, t, g)
    return out


def kept_rate(sts, turn):
    at = [st for st, _ in sts if st["turn"] == turn]
    return sum(st["status"] == "kept" for st in at) / len(at)


@pytest.fixture(scope="module")
def by_policy():
    return {name: states(p) for name, p in (("run_read_all", run_read_all), ("random_ablations", random_ablations),
                                            ("disjoint_reads", disjoint_reads))}


@pytest.mark.parametrize("name", ["run_read_all", "random_ablations"])
def test_turn1_states_reach_success(by_policy, name):
    sts = by_policy[name]
    assert all(st["reason"] != "replay_mismatch" for st, _ in sts)
    assert kept_rate(sts, 1) >= 0.5, Counter(st["reason"] for st, _ in sts if st["turn"] == 1)


def test_catch_up_turn_sends_round0_evidence(by_policy):
    rows = [row for st, row in by_policy["run_read_all"] if row is not None and st["turn"] == 1]
    assert rows
    for row in rows:
        th, calls = row["messages"][-1]["reasoning_content"], B.parse_calls(row["messages"][-1]["content"])
        assert "Plan:" not in th and "Next: read L1 and L2 on" in th
        assert {a["layer"] for t, a in calls if t == "read_activations"} == {"L1", "L2"}
        abl = [a["component"] for t, a in calls if t == "ablate"]
        assert abl in (L2ALL, B.HALVES)


def test_alignment_read_when_layers_read_on_disjoint_inputs(by_policy):
    sts = by_policy["disjoint_reads"]
    rows = [row for st, row in sts if row is not None and st["turn"] == 1]
    assert any("inputs already read in L2" in row["messages"][-1]["reasoning_content"] for row in rows)
    assert kept_rate(sts, 1) >= 0.5


def test_every_kept_row_passes_the_leak_check(by_policy):
    n = 0
    for sts in by_policy.values():
        for st, row in sts:
            if row is not None and st["type"] == "expert":
                assert B.catch_up_violations(row) == [], (st, B.catch_up_violations(row))
                n += 1
    assert n


def test_catch_up_rows_need_the_lifted_rules_and_only_those(by_policy):
    """check_row alone refuses the catch-up rows (turn-0-only statements); catch_up_violations accepts them, but still catches a
    planted leak, an extra call target, and a catch-up the evidence does not call for."""
    rows = [row for st, row in by_policy["run_read_all"] if row is not None and st["turn"] == 1]
    assert all(check_row(row) for row in rows)
    row = rows[0]
    _, g = make_target(row["seed"])
    n1 = next(c for c in g["components"] if c.startswith("L1"))
    leak = json.loads(json.dumps(row))
    leak["messages"][-1]["reasoning_content"] += f"\nSo: {n1} is causal for {g['output']}."
    assert B.catch_up_violations(leak)
    extra = json.loads(json.dumps(row))
    extra["messages"][-1]["content"] += f'\nCALL ablate {{"component":"{n1}","inputs":"all"}}'
    assert any("call target not supported" in v for v in B.catch_up_violations(extra))
    swept = next(r for st, r in by_policy["disjoint_reads"] if r is not None and st["turn"] == 1)   # full L2 sweep already seen
    graft = {**row, "messages": swept["messages"][:-1] + [row["messages"][-1]]}
    assert any(v.startswith("catch-up") for v in B.catch_up_violations(graft))


@pytest.mark.parametrize("used", [24, 22])
def test_budget_short_states_are_dropped(used):
    for st, row in states(spend(used), SEEDS[:5]):
        if st["turn"] >= 1:
            assert st["calls_used_before"] == used and row is None and st["status"] == "dropped"
            assert st["reason"].startswith("expert_fail_") and st["expert_calls"] == 0


@pytest.mark.parametrize("what", ["target", "env"])
def test_guard_still_raises_on_privileged_read(what):
    rec = record(SEEDS[0], run_read_all)
    t, _ = make_target(rec["seed"])

    class Spy(B.ResumableSolverR1):
        def __call__(self, msgs_list, cap, metas):
            tg, env, _ = metas[0]
            _ = tg["params"] if what == "target" else env.used
            return super().__call__(msgs_list, cap, metas)

    with pytest.raises(LeakError):
        B.play(t, B.replay_gen(rec, 1, A.guarded(B.PrefixExpert(Spy(4, 24, rng_seed=1)))))


def test_kept_rate_per_turn(by_policy):
    """Turns 1 and 2 keep at least half; turn 3 (the last call round) leaves no round to use caught-up evidence before the claim."""
    for sts in by_policy.values():
        assert kept_rate(sts, 1) >= 0.5 and kept_rate(sts, 2) >= 0.5
        assert kept_rate(sts, 4) == 0.0

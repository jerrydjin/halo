"""CPU tests of FULL swing arm (b) Part B (build_dagger_data.py): fake "model" records come from loop.run with scripted policies
(a truncated SolverR1, a call-wasting policy, a full SolverR1 with another RNG), then the builder runs on them."""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import build_dagger_data as B          # noqa: E402
import build_sft_data as A             # noqa: E402
from build_sft_data import LeakError   # noqa: E402
from protocol import split_resp        # noqa: E402
from solver_r1 import SolverR1         # noqa: E402
from toy import make_target            # noqa: E402

WEAK_SEEDS = (610013, 610014, 610015)
WASTE_SEED = 610016
STRONG_SEEDS = (610017, 610018)


class Truncated:
    """SolverR1 that sends only its first `n` calls each round."""

    def __init__(self, n, rng_seed=5):
        self.n, self.solver = n, SolverR1(4, 24, rng_seed=rng_seed)

    def __call__(self, msgs_list, cap, metas):
        out = []
        for text, ntok, fin in self.solver(msgs_list, cap, metas):
            head, body = text.split("<|content_text|>", 1)
            body, end = body[: -len(B.END)], B.END
            if "CLAIM" not in body:
                body = "\n".join(body.split("\n")[: self.n])
            out.append((head + "<|content_text|>" + body + end, ntok, fin))
        return out


def waster(msgs_list, cap, metas):
    """Spends all 24 calls on `run` in round 0, then sends nothing and never claims."""
    return [("CALL run {\"inputs\": \"all\"}\n" * 24 if rnd == 0 else "nothing to add", 0, True) for _, _, rnd in metas]


def _records():
    T = lambda seeds: [make_target(s)[0] for s in seeds]  # noqa: E731
    recs = B.run_loop(T(WEAK_SEEDS), Truncated(2), caps=lambda r, n: 2048, log=lambda *_: None, rounds=4, limit=24)
    recs += B.run_loop(T([WASTE_SEED]), waster, caps=lambda r, n: 2048, log=lambda *_: None, rounds=4, limit=24)
    recs += B.run_loop(T(STRONG_SEEDS), SolverR1(4, 24, rng_seed=7), caps=lambda r, n: 2048, log=lambda *_: None, rounds=4, limit=24)
    return recs


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("dag")
    src = d / "run" / "trained" / "repeat0"; src.mkdir(parents=True)
    recs = _records()
    (src / "records.json").write_text(json.dumps(recs))
    out = d / "out"
    stats = B.build(d / "run", out, log=lambda *_: None)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    with gzip.open(out / "states.jsonl.gz", "rt") as f:
        states = [json.loads(x) for x in f]
    return {"dir": d, "recs": recs, "out": out, "stats": stats, "rows": rows, "states": states}


def test_states_cover_every_turn_and_replay_matches(built):
    assert built["stats"]["states"] == sum(len(r["turns"]) for r in built["recs"])
    assert built["stats"]["replay_mismatch"] == 0
    assert built["stats"]["kept"] > 0 and built["stats"]["rows_by_type"]["expert"] > 0


def test_replay_mismatch_is_dropped(built):
    rec = json.loads(json.dumps(built["recs"][0]))
    rec["msgs"][2]["content"] = rec["msgs"][2]["content"].replace("calls used", "calls  used", 1)
    t, g = make_target(rec["seed"])
    got = {st["turn"]: st["reason"] for st, _ in B.states_of(rec, t, g)}
    assert all(got[r] in ("replay_mismatch", "prefix_unreadable") for r in range(1, len(rec["turns"])))
    assert "replay_mismatch" in got.values()


def test_rows_are_prefix_plus_one_target(built):
    by_state = defaultdict(set)
    for row in built["rows"]:
        rec = next(r for r in built["recs"] if r["seed"] == row["seed"])
        assert row["messages"][:-1] == rec["msgs"][: 2 * row["turn"] + 1]
        assert set(row) == {"messages", "reasoning_effort", "seed", "turn", "recovery"}
        by_state[(row["seed"], row["turn"])].add(json.dumps(row["messages"][-1]))
    assert all(len(v) == 1 for v in by_state.values())          # one target per prompt (own claim XOR expert)
    kinds = defaultdict(set)
    for s in built["states"]:
        if s["status"] == "kept":
            kinds[(s["seed"], s["turn"])].add(s["type"])
    assert all(len(v) == 1 for v in kinds.values())


def test_own_claim_rows(built):
    own = [s for s in built["states"] if s["type"] == "own_claim"]
    assert own and built["stats"]["own_claim_rows"] == sum(s["status"] == "kept" for s in own)
    for s in own:
        rec = next(r for r in built["recs"] if r["seed"] == s["seed"])
        row = next(x for x in built["rows"] if x["seed"] == s["seed"] and x["turn"] == s["turn"])
        th, ans, _ = split_resp(rec["turns"][-1]["text"])
        assert row["messages"][-1] == {"role": "assistant", "content": ans.strip(), "reasoning_content": th.strip()}
        assert s["turn"] == len(rec["turns"]) - 1


def test_budget_exhausted_states_are_dropped(built):
    st = {s["turn"]: s for s in built["states"] if s["seed"] == WASTE_SEED}
    for r in range(1, 5):
        assert st[r]["calls_used_before"] == 24 and st[r]["status"] == "dropped" and st[r]["reason"].startswith("expert_fail_")
        assert st[r]["expert_calls"] == 0


def test_upweight_count(built):
    s = built["stats"]
    assert s["written"] == s["rows"] + s["probing_rows"] == len(built["rows"])
    probing = {(x["seed"], x["turn"]) for x in built["states"] if x.get("probing")}
    assert probing
    for key in probing:
        assert sum((r["seed"], r["turn"]) == key for r in built["rows"]) == 2
    for x in built["states"]:
        if x["status"] == "kept" and not x.get("probing"):
            assert sum((r["seed"], r["turn"]) == (x["seed"], x["turn"]) for r in built["rows"]) == 1


def test_leak_check_clean(built):
    assert built["stats"]["leak_check"]["rows_with_violations"] == 0
    assert built["stats"]["leak_check"]["rows_checked"] == built["stats"]["rows_by_type"]["expert"]


@pytest.mark.parametrize("what", ["target", "env"])
def test_prefix_expert_guard_raises_on_privileged_read(built, what):
    rec = built["recs"][0]; t, _ = make_target(rec["seed"])

    class Spy(SolverR1):
        def __call__(self, msgs_list, cap, metas):
            tg, env, _ = metas[0]
            _ = tg["params"] if what == "target" else env.used
            return super().__call__(msgs_list, cap, metas)

    with pytest.raises(LeakError):
        B.play(t, B.replay_gen(rec, 2, A.guarded(B.PrefixExpert(Spy(4, 24, rng_seed=1)))))


@pytest.mark.parametrize("r", [1, 2, 3])
def test_prefix_expert_resumes_like_the_uninterrupted_solver(r):
    """Resumed on the solver's own prefix, PrefixExpert sends the same calls and the same claim (round-0 probe set + every results
    message ingested). Thinking may differ from r = 2 on: the "said" memory of earlier turns is not rebuilt."""
    t, _ = make_target(610023)
    full = B.play(t, A.guarded(SolverR1(4, 24, rng_seed=1)))
    resumed = B.play(t, B.replay_gen(full, r, B.guarded_prefix_expert()))
    assert len(full["turns"]) == 5
    assert resumed["msgs"] == full["msgs"] and resumed["final"]["answer"] == full["final"]["answer"]
    if r == 1:
        assert [x["text"] for x in resumed["turns"]] == [x["text"] for x in full["turns"]]


def test_seed_range_and_collisions_refused(tmp_path):
    assert B.seed_violations([610013]) == {}
    assert "outside_sampling_block" in B.seed_violations([610012])[610012]
    assert {"exact_collision", "struct_collision"} & set(B.seed_violations([610012])[610012])   # prereg amendment 1
    assert "in_reserved_range" in B.seed_violations([600001])[600001]
    t, _ = make_target(610012)
    rec = B.run_loop([t], Truncated(2), caps=lambda r, n: 2048, log=lambda *_: None, rounds=4, limit=24)
    (tmp_path / "records.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit) as ex:
        B.build(tmp_path / "records.json", tmp_path / "out", log=lambda *_: None)
    assert ex.value.code not in (0, None)
    assert json.loads((tmp_path / "out" / "leak_report.json").read_text())["pass"] is False


def test_deterministic(built, tmp_path):
    B.build(built["dir"] / "run", tmp_path, log=lambda *_: None)
    for name in ("rows.jsonl", "states.jsonl.gz", "stats.json", "leak_report.json"):
        assert (tmp_path / name).read_bytes() == (built["out"] / name).read_bytes(), name

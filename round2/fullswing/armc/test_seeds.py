"""CPU tests of arm C Part 1 (armc/seeds.py): levels, the prereg's collision lists, per-stage picks, no reuse, the ledger. No network, no torch."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPO / "competition" / "interp_env")]
from toy import make_target  # noqa: E402

from armc import seeds as S  # noqa: E402


def test_literals():
    assert S.LEVELS == {1: ("OR",), 2: ("OR", "AND"), 3: ("AND", "OR", "AND_NOT")}
    assert S.TRAIN_POOL == (620000, 620600) and S.LEVDEV_POOL == (630000, 630300)
    assert S.EXTRA_FROZEN == ((600000, 600243), (610013, 610073))
    assert (S.N_TRAIN, S.N_LEVDEV) == (60, 30)


def test_collisions_recomputed_equal_prereg():
    assert S.collisions(S.TRAIN_POOL) == (620067, 620132, 620236, 620286, 620435, 620582)
    assert S.collisions(S.LEVDEV_POOL) == (630010, 630100, 630103, 630117, 630122, 630196, 630203, 630267)
    pools = S.verified_pools()
    assert len(pools["train"]) == 594 and len(pools["levdev"]) == 292


def test_changed_prereg_list_raises(monkeypatch):
    S.verified_pools.cache_clear()
    monkeypatch.setattr(S, "PREREG_TRAIN_COLLISIONS", S.PREREG_TRAIN_COLLISIONS[:-1])
    try:
        with pytest.raises(AssertionError, match="differ from the prereg"):
            S.verified_pools()
    finally:
        S.verified_pools.cache_clear()


def test_gate_matches_planted_target():
    for s in list(range(620000, 620030)) + list(range(630000, 630030)):
        assert make_target(s)[1]["gate"] == S.gate_of(s)
    assert [S.gate_of(s) for s in (620001, 620002, 620003)] == ["AND", "OR", "AND_NOT"]


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_stage_picks(stage):
    tr, ld = S.stage_seeds(stage), S.levdev_seeds(stage)
    assert len(tr) == 60 == len(set(tr)) and len(ld) == 30 == len(set(ld))
    assert tr == sorted(tr) and ld == sorted(ld)
    assert all(S.gate_of(s) in S.LEVELS[stage] for s in tr + ld)
    assert all(620000 <= s < 620600 for s in tr) and all(630000 <= s < 630300 for s in ld)
    assert not set(tr + ld) & set(S.PREREG_TRAIN_COLLISIONS + S.PREREG_LEVDEV_COLLISIONS)
    assert not any(S.collides(s) for s in tr + ld)
    # "first": every skipped clean seed of the level before the last pick is a used one
    pool = [s for s in S.verified_pools()["train"] if S.gate_of(s) in S.LEVELS[stage]]
    assert tr == pool[:60]


def test_stage1_is_or_only_and_skips_collision():
    tr = S.stage_seeds(1)
    assert tr[0] == 620002 and all(s % 3 == 1 for s in tr)
    ld = S.levdev_seeds(1)
    inside = [c for c in S.PREREG_LEVDEV_COLLISIONS if S.gate_of(c) == "OR" and ld[0] < c < ld[-1]]
    assert 630010 in inside and not set(inside) & set(ld)   # an OR collision inside the picked span is skipped


def test_used_excluded():
    tr1 = S.stage_seeds(1)
    tr2 = S.stage_seeds(2, set(tr1))
    assert not set(tr1) & set(tr2) and any(s % 3 == 0 for s in tr2)
    ld1 = S.levdev_seeds(1); ld2 = S.levdev_seeds(2, ld1)
    assert not set(ld1) & set(ld2)


def test_bad_stage():
    with pytest.raises(ValueError):
        S.stage_seeds(0)


def test_ledger_roundtrip_no_reuse(tmp_path):
    led = tmp_path / "out" / "seeds_used.json"
    p1 = S.stage_plan(1, led, write=True)
    assert json.loads(led.read_text())["train"]["1"] == p1["train"]
    assert S.stage_plan(1, led) == p1                      # recorded seeds are returned again, not re-picked
    S.record("train", 1, p1["train"], led)                 # idempotent
    with pytest.raises(ValueError, match="different list"):
        S.record("train", 1, p1["train"][::-1], led)
    p2 = S.stage_plan(2, led, write=True)
    p3 = S.stage_plan(3, led, write=True)
    allp = [s for p in (p1, p2, p3) for k in S.KINDS for s in p[k]]
    assert len(allp) == len(set(allp)) == 3 * 90
    with pytest.raises(ValueError, match="already used"):
        S.record("train", 4, p1["train"][:1], led)


def test_is_train_seed():
    assert S.is_train_seed(1, 620002) and not S.is_train_seed(1, 620001)
    assert not S.is_train_seed(3, 620067) and not S.is_train_seed(3, 630001) and not S.is_train_seed(3, 600001)


def test_cli(tmp_path, capsys):
    S.main(["--stage", "1", "--ledger", str(tmp_path / "l.json")])
    out = json.loads(capsys.readouterr().out)
    assert out["train"] == S.stage_seeds(1) and not (tmp_path / "l.json").exists()

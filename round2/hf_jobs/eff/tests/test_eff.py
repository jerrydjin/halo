"""Efficiency-shot unit tests (CPU, offline)."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EFF = HERE.parent
sys.path[:0] = [str(EFF), str(EFF.parent)]
import eff_common as E  # noqa: E402
import eff_launch as L  # noqa: E402


def test_reward_order_and_mask():
    assert E.reward(True, False, 100) is None
    assert E.reward(False, True, 10) == 0.0
    a, b = E.reward(True, True, 500), E.reward(True, True, 4000)
    assert 1.0 > a > b > 0.5 and abs(a - (1 - 0.5 * 500 / 4096)) < 1e-12
    assert E.reward(True, True, 99999) == 0.5


def test_categorize():
    assert E.categorize([0.9], [True]) == "skipped_lt2"
    assert E.categorize([0, 0], [False, False]) == "all_wrong"
    assert E.categorize([0.7, 0.7], [True, True]) == "tied"
    assert E.categorize([0.7, 0.0], [True, False]) == "mixed"
    assert E.categorize([0.7, 0.6], [True, True]) == "all_correct"


def test_select_cap_and_steps():
    g = [{"seed": s, "category": "mixed" if s < 10 else "all_correct"} for s in range(100)]
    rows, plan = E.select(g, rows_per_step=8, steps=100, min_steps=2)
    assert plan["n_all_correct_kept_cap"] == 20 and plan["rows_available"] == 30 and plan["steps"] == 3 and plan["rows_used"] == 24
    assert not plan["stop"]
    _, plan2 = E.select(g, rows_per_step=8, steps=100, min_steps=4)
    assert plan2["stop"]


def test_step_cost_table_matches_prereg():
    t = E.step_cost_table()
    assert t["steps"] == 280 and abs(t["usd_per_step"] - 0.1889) < 1e-3 and 55 < t["total_usd"] < 60 and t["steps_for_60"] >= 280


def test_noninferiority_and_tokens():
    ni = E.noninferiority({"both": 110, "adapter_only_c": 25, "base_only_b": 15, "neither": 150})
    assert ni["pass"] and ni["lower_pp"] > -2
    assert not E.noninferiority({"both": 110, "adapter_only_c": 15, "base_only_b": 15, "neither": 160})["pass"]
    assert E.token_reduction(2000, 1700)["pass"] and not E.token_reduction(2000, 1750)["pass"]


def test_collapse_guard_and_pick():
    ref = {"success": 23, "cwf_rate": 0.68, "median_finished_len": 1500, "buckets": {}, "mean_tokens_all": 1800}
    good = {"success": 22, "cwf_rate": 0.7, "median_finished_len": 1200, "buckets": {}, "mean_tokens_all": 1500}
    shorter = {"success": 21, "cwf_rate": 0.7, "median_finished_len": 900, "buckets": {}, "mean_tokens_all": 1300}
    collapsed = {"success": 5, "cwf_rate": 0.1, "median_finished_len": 200, "buckets": {"unparsed": 30}, "mean_tokens_all": 300}
    p = E.dev_pick({"ckpt50": ref, "c160": good, "c280": shorter})
    assert not p["stop"] and p["pick"] == "c280"
    p2 = E.dev_pick({"ckpt50": ref, "c160": good, "c280": collapsed})
    assert p2["stop"] and p2["pick"] is None


def test_argv_and_guard():
    tag, fl, t, argv = L.build_argv("train", "a" * 40)
    assert fl == "h200" and t == 15000 and "--timeout" in argv and "15000s" in argv and not any(x in argv for x in ("-s", "--secrets"))
    base = {"jobs": [], "baseline_usd": E.BASELINE_USD, "cap_usd": E.CAP_USD}
    ok = L.evaluate("eff-t", "h200", 1500, json.loads(json.dumps(base)), lambda: {"balance_usd": 150.0, "balances": []}, "x")
    assert ok.ok
    low = L.evaluate("eff-t", "h200", 1500, json.loads(json.dumps(base)), lambda: {"balance_usd": 47.0, "balances": []}, "x")
    assert not low.ok and any("floor" in r for r in low.reasons)
    nocf = L.evaluate("eff-t", "h200", 1500, json.loads(json.dumps(base)), lambda: {"balance_usd": 150.0, "balances": []}, None)
    assert not nocf.ok

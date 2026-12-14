"""CPU tests of Part D, the arm (b) dev60 verdict: the preregistered rule (each item at its edge), missing dagger seeds, the committed
baselines reproducing the prereg section 4 table, and an end-to-end run on stub eval_interp records (one block present, one skipped)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENV_DIR = REPO / "competition" / "interp_env"
sys.path[:0] = [str(HERE), str(ENV_DIR), str(REPO / "round2" / "fullcap")]
import summarize_dagger_dev60 as DG   # noqa: E402

WIN = {"success": 8, "finish": 48, "malformed": 1, "comps_ok": 25}


def _with(**kw):
    return {**WIN, **kw}


def test_rule_edges():
    assert DG.pick_rule(WIN)["dev_winner"]
    r = DG.pick_rule(_with(success=7))
    assert r["items"]["1_strict_beat"] and not r["items"]["2_minimum"] and not r["dev_winner"]
    assert not DG.pick_rule(_with(finish=47))["items"]["3a_finish_guard"]
    assert not DG.pick_rule(_with(malformed=2))["items"]["3b_malformed_guard"]
    assert not DG.pick_rule(_with(comps_ok=24))["items"]["3c_components_guard"]
    for item in ("3a_finish_guard", "3b_malformed_guard", "3c_components_guard"):
        assert not DG.pick_rule(_with(finish=47, malformed=2, comps_ok=24))["items"][item]
    # strict beat against data-derived baselines: a tie with either fails
    assert not DG.pick_rule(_with(success=9), base_success=9, ckpt50_success=3)["items"]["1_strict_beat"]
    assert not DG.pick_rule(_with(success=9), base_success=4, ckpt50_success=9)["items"]["1_strict_beat"]
    t = DG.pick_rule(WIN)["thresholds"]
    assert (t["beat_base"], t["beat_ckpt50"], t["min_success"], t["finish_floor"], t["malformed_ceiling"], t["comps_floor"]) == (4, 3, 8, 48, 1, 25)
    assert (t["cwf_floor"], t["success_floor"]) == (0.026786, 3)


def test_amendment2_cwf_and_success_floors():
    assert DG.cwf_floor(3, 56) == 0.5 * 3 / 56
    assert abs(DG.cwf_floor(3, 56) - DG.CWF_FLOOR_PREREG) < 5e-7
    DG.verify_cwf_floor(DG.cwf_floor(3, 56))
    with pytest.raises(ValueError, match="amendment 2"):
        DG.verify_cwf_floor(DG.cwf_floor(3, 55))
    with pytest.raises(ValueError, match="undefined"):
        DG.cwf_floor(3, 0)
    # 3d edge: floor is exactly 3/112; 1/37 = 0.02703 holds, 1/38 = 0.02632 fails; exact 3/112 holds (no float artefact)
    r = DG.pick_rule({"success": 1, "finish": 37, "malformed": 0, "comps_ok": 30})["items"]
    assert r["3d_cwf_floor"] and not r["3e_success_floor"]
    assert not DG.pick_rule({"success": 1, "finish": 38, "malformed": 0, "comps_ok": 30})["items"]["3d_cwf_floor"]
    assert DG.pick_rule({"success": 3, "finish": 112, "malformed": 0, "comps_ok": 30})["items"]["3d_cwf_floor"]
    assert not DG.pick_rule({"success": 3, "finish": 113, "malformed": 0, "comps_ok": 30})["items"]["3d_cwf_floor"]
    # grpo_r2-like collapse: finishes 60/60 with CWF 2/60 = 0.033 > floor, but 2 < 3 sinks 3e; 0 finished fails 3d
    r = DG.pick_rule({"success": 2, "finish": 60, "malformed": 0, "comps_ok": 30})["items"]
    assert r["3d_cwf_floor"] and not r["3e_success_floor"]
    assert not DG.pick_rule(_with(success=0, finish=0))["items"]["3d_cwf_floor"]
    # a winner by items 1-3 that finishes far more than it solves fails 3d alone
    r = DG.pick_rule(_with(success=8, finish=300))
    assert not r["items"]["3d_cwf_floor"] and r["items"]["3e_success_floor"] and not r["dev_winner"]
    assert all(v for k, v in r["items"].items() if k != "3d_cwf_floor")
    # 3e at its edge against a data-derived ckpt-50 success
    assert DG.pick_rule(_with(success=9), base_success=4, ckpt50_success=9)["items"]["3e_success_floor"]
    assert not DG.pick_rule(_with(success=8), base_success=4, ckpt50_success=9)["items"]["3e_success_floor"]


def test_baselines_reproduce_prereg_table_and_missing_seeds_count_against(tmp_path):
    v = DG.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path)   # empty dagger run: all 60 seeds missing, no raise
    d = v["dev60"]
    for arm, (s, f, m, c) in {"base": (4, 54, 0, 31), "ckpt50": (3, 56, 1, 31)}.items():
        assert (d[arm]["success"], d[arm]["finish"], d[arm]["malformed"], d[arm]["comps_ok"]) == (s, f, m, c)
        assert d[arm]["n"] == 60 and d[arm]["missing"] == 0
    assert (d["base"]["fn_ok_given_comps_ok"], d["ckpt50"]["fn_ok_given_comps_ok"]) == (4, 3)
    assert (d["base"]["probing_read_activations"], d["base"]["probing_any_per_input"]) == (14, 19)
    assert (d["ckpt50"]["probing_read_activations"], d["ckpt50"]["probing_any_per_input"]) == (15, 19)
    g = d["dagger"]
    assert g["n"] == 60 and g["missing"] == 60 and g["success"] == g["finish"] == g["comps_ok"] == 0
    assert g["buckets"] == {"missing": 60} and g["calls_used_median"] is None
    assert not v["rule"]["dev_winner"] and v["rule"]["items"]["3b_malformed_guard"]
    assert d["ckpt50"]["cwf"] == 3 / 56 and d["base"]["cwf"] == 4 / 54 and g["cwf"] is None
    assert not v["rule"]["items"]["3d_cwf_floor"] and not v["rule"]["items"]["3e_success_floor"]
    assert v["rule"]["thresholds"]["cwf_floor"] == DG.CWF_FLOOR_PREREG
    md = DG.markdown(v)
    assert "| CWF (success / finish) |" in md and "| ckpt50 | dev60 | 3/60 | 56/60 | 0.053571 |" in md
    assert "| base | dev60 | 4/60 | 54/60 | 0.074074 |" in md and "| dagger | dev60 | 0/60 | 0/60 | undefined |" in md


def test_baseline_drift_raises(monkeypatch, tmp_path):
    monkeypatch.setitem(DG.PREREG_BASELINES, "base", {**DG.PREREG_BASELINES["base"], "success": 5})
    with pytest.raises(ValueError, match="prereg table"):
        DG.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path)
    monkeypatch.setattr(DG, "CWF_FLOOR_PREREG", 0.03)   # baselines still match the table, the 3d literal does not
    monkeypatch.setitem(DG.PREREG_BASELINES, "base", {**DG.PREREG_BASELINES["base"], "success": 4})
    with pytest.raises(ValueError, match="amendment 2"):
        DG.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path)
    with pytest.raises(FileNotFoundError):
        DG.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path / "nope")


def _stub_eval(out, start, n):
    env = {k: v for k, v in os.environ.items() if k not in ("SEED", "REPEATS", "EVAL_OUT")}
    r = subprocess.run([sys.executable, str(ENV_DIR / "eval_interp.py"), "--backend", "stub", "--arms", "trained", "--target-seed-start", str(start),
                        "--n-targets", str(n), "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", str(out)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-2000:]


def test_end_to_end_with_second_block_missing(tmp_path):
    run = tmp_path / "eval_dagdev60_1"
    _stub_eval(run / "block0_20000", 20000, 30)   # block 20060-20089 absent, as after a skip or a guard trip
    v = DG.summarize(DG.SD.E6371479, DG.DEV30NEW, run)
    blk0, blk1 = v["per_block"]["20000-20029"]["dagger"], v["per_block"]["20060-20089"]["dagger"]
    assert blk0["missing"] == 0 and blk0["success"] >= 25 and blk0["calls_used_median"] is not None
    assert blk1["missing"] == 30 and blk1["success"] == blk1["finish"] == 0
    d = v["dev60"]["dagger"]
    assert d["success"] == blk0["success"] and d["finish"] == blk0["finish"] <= 30
    assert not v["rule"]["items"]["3a_finish_guard"] and not v["rule"]["dev_winner"]   # 30 missing seeds sink the finish guard
    m = v["mcnemar_report_only"]["dagger_vs_base"]["success"]
    assert m["first_only"] >= 20 and m["p_exact_two_sided"] < 1e-4
    out = tmp_path / "v"
    assert DG.main(["--dagdev60", str(run), "--out-dir", str(out)]) == 0
    j = json.loads((out / "DAGGER_DEV60_VERDICT.json").read_text())
    assert j["dev60"]["dagger"]["missing"] == 30 and "STOP arm (b)" in (out / "DAGGER_DEV60_VERDICT.md").read_text()


def test_end_to_end_full_run_wins(tmp_path):
    run = tmp_path / "eval_dagdev60_2"
    _stub_eval(run / "block0_20000", 20000, 30); _stub_eval(run / "block1_20060", 20060, 30)
    v = DG.summarize(DG.SD.E6371479, DG.DEV30NEW, run)
    d = v["dev60"]["dagger"]
    assert d["missing"] == 0 and v["rule"]["dev_winner"] and v["verdict"].startswith("DEV WINNER")
    assert d["cwf"] == d["success"] / d["finish"] and v["rule"]["items"]["3d_cwf_floor"] and v["rule"]["items"]["3e_success_floor"]

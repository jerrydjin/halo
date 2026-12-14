"""Efficiency RETRY unit tests (CPU, offline, synthetic): binned reward, advantage ties, builder, guard, pre-filter, launcher presets."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EFF = HERE.parent
sys.path[:0] = [str(EFF), str(EFF.parent), str(EFF.parents[1] / "pivot" / "grpo")]
import eff_retry as R  # noqa: E402
import logp_guard as LG  # noqa: E402
import eff_launch as L  # noqa: E402
import guard as G  # noqa: E402


def test_binned_reward_formula():
    assert R.reward_binned(True, 0) == R.reward_binned(True, 511) == 1.0
    assert abs(R.reward_binned(True, 512) - 0.9875) < 1e-12 and abs(R.reward_binned(True, 1023) - 0.9875) < 1e-12
    assert abs(R.reward_binned(True, 4096) - 0.9) < 1e-12 and R.reward_binned(True, 99999) == R.reward_binned(True, 4096)
    assert R.reward_binned(False, 100) == 0.0
    assert all(R.reward_binned(True, n) > 0.0 for n in range(0, 4200, 7))


def test_ties_within_a_bin_and_order_across_bins():
    a = R.advantages([R.reward_binned(True, 600), R.reward_binned(True, 1000), 0.0])   # same bin -> tie
    assert abs(a[0] - a[1]) < 1e-12 and a[0] > a[2]
    b = R.advantages([R.reward_binned(True, 600), R.reward_binned(True, 1100), 0.0])   # one bin apart -> ordered
    assert b[0] > b[1] > b[2]
    c = R.advantages([R.reward_binned(True, 100), R.reward_binned(True, 400)])         # same bin: the same advantages as correctness only (all tie)
    assert abs(c[0] - c[1]) < 1e-12


def test_binning_effect_counts():
    m = [{"ok": [True, True, False], "n_tokens": [600, 1000, 900]}, {"ok": [True, True, False], "n_tokens": [600, 1100, 900]}, {"ok": [True, False], "n_tokens": [600, 700]}]
    e = R.binning_effect(m)
    assert e["groups"] == 3 and e["n_ge2_correct"] == 2 and e["ranking_changed"] == 1 and e["length_signal_kept"] == 1 and e["same_as_A2"] == 2


def test_rolling_guard_and_nonfinite():
    g = LG.RollingLogp(window=5, floor=-0.8)
    trips = [g.push(i, -0.4) for i in range(1, 10)]
    assert not any(trips)
    assert g.push(10, float("nan")) is None   # ignored
    t = None
    for i, v in enumerate([-0.9] * 5, start=11):
        t = g.push(i, v) or t
    assert t and t["step"] == 15 and t["window"] == 5 and t["floor"] == -0.8


def test_guard_off_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("EFF_LOGP_GUARD_FLOOR", raising=False)
    assert LG.from_env(str(tmp_path)) is None


def test_prefilter_report_arms_and_order():
    logs = [{"step": i, "positive/logps_mean": -0.4 if i <= 30 else -1.2, "negative/logps_mean": -0.4 if i <= 30 else -1.2} for i in range(1, 61)]
    r = R.prefilter_report(logs, [20, 37, 40, 60], "/r")
    assert r["eval_arm_names"] == ["c20"] and r["skipped"] == ["c40", "c60"] and r["eval_arm_args"] == ["--arm", "ckpt50=/bucket/adapter/ckpt50", "--arm", "c20=/r/ckpt/checkpoint-20"]


def test_presets_caps_and_timeouts():
    assert L.PRESETS["retry-train"][3] == 1800 and L.PRESETS["retry-eval"][3] == 3600
    assert round(G.job_cap_usd("h200", 1800), 2) == 2.58 and round(G.job_cap_usd("h200", 3600), 2) == 5.08
    _, _, _, argv = L.build_argv("retry-eval", "0" * 40, ["--arm", "ckpt50=/bucket/adapter/ckpt50"])
    assert "--early-stop" in argv and "430000-430029" in argv and argv[argv.index("--mode") + 1] == "retry30"

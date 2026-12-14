"""CPU unit tests for the SFT health gate: synthetic metrics, no GPU, no Halo training."""
import os
from types import SimpleNamespace
from pathlib import Path

import pytest

import sft_health_gate as G

CFG = Path(__file__).resolve().parents[2] / "configs" / "sft_health_gate.yaml"


def test_defaults_are_derived_from_round_1():
    c = G.GateConfig()
    assert c.check_after_steps == 3
    assert c.max_seconds_per_step == 72.0
    assert c.max_peak_mem_gib == 64.0
    # 47.6 * 1.5 = 71.4, rounded up to 72; 50.9 * 1.25 = 63.625, rounded up to 64.
    assert abs(G.R1_SECONDS_PER_STEP * 1.5 - 71.4) < 1e-9
    assert c.max_seconds_per_step == 72.0
    assert abs(G.R1_PEAK_MEM_GIB * 1.25 - 63.625) < 1e-9
    assert c.max_peak_mem_gib == 64.0
    assert G.R1_SECONDS_PER_STEP == 47.6 and G.R1_PEAK_MEM_GIB == 50.9


def test_yaml_config_matches_defaults():
    c = G.load_gate_config(CFG)
    assert c == G.GateConfig()
    assert c.check_after_steps in (3, 4, 5)


def test_check_after_steps_must_be_3_to_5():
    with pytest.raises(ValueError, match="3..5"):
        G.GateConfig(check_after_steps=2)
    with pytest.raises(ValueError, match="3..5"):
        G.GateConfig(check_after_steps=6)
    assert G.GateConfig(check_after_steps=5).check_after_steps == 5


def test_pass_finite_falling_loss_under_thresholds():
    # Round-1 smoke was 1.21 -> 1.20 over 3 steps, ~47.6 s/step, 50.9 GiB.
    r = G.evaluate_gate([1.21, 1.205, 1.20], peak_mem_gib=50.9, seconds_per_step=47.6)
    assert r.ok and r.reasons == [] and r.n_steps == 3


def test_nan_loss_fails():
    r = G.evaluate_gate([1.21, float("nan"), 1.10], peak_mem_gib=50.9, seconds_per_step=47.6)
    assert not r.ok and any("not finite" in x for x in r.reasons)


def test_inf_loss_fails():
    r = G.evaluate_gate([1.21, 1.20, float("inf")], peak_mem_gib=50.9, seconds_per_step=47.6)
    assert not r.ok and any("not finite" in x for x in r.reasons)


def test_rising_loss_fails():
    r = G.evaluate_gate([1.20, 1.30, 1.50], peak_mem_gib=50.9, seconds_per_step=47.6)
    assert not r.ok and any("not falling" in x for x in r.reasons)


def test_flat_loss_is_not_falling():
    r = G.evaluate_gate([1.20, 1.20, 1.20], peak_mem_gib=50.9, seconds_per_step=47.6)
    assert not r.ok and any("not falling" in x for x in r.reasons)


def test_oom_ish_memory_fails():
    r = G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=80.0, seconds_per_step=47.6)
    assert not r.ok and any("peak memory" in x for x in r.reasons)
    assert G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=64.0, seconds_per_step=47.6).ok  # equal to the cap is ok
    assert not G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=64.01, seconds_per_step=47.6).ok


def test_slow_step_fails():
    r = G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=50.9, seconds_per_step=100.0)
    assert not r.ok and any("seconds per step" in x for x in r.reasons)
    assert G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=50.9, seconds_per_step=72.0).ok
    assert not G.evaluate_gate([1.21, 1.20, 1.19], peak_mem_gib=50.9, seconds_per_step=72.01).ok


def test_modal_app_stop_argv_includes_yes():
    argv = G.modal_app_stop_argv("ap-TESTAPPID", modal_bin="/fake/modal")
    assert argv == ["/fake/modal", "app", "stop", "--yes", "ap-TESTAPPID"]


def test_stop_modal_app_dry_run_does_not_invoke_cli(monkeypatch):
    monkeypatch.setenv("MODAL_APP_ID", "ap-TESTAPPID")
    info = G.stop_modal_app(dry_run=True)
    assert info["stopped"] is False and info["reason"] == "dry_run"
    assert info["argv"][2] == "stop" and "--yes" in info["argv"] and info["app_id"] == "ap-TESTAPPID"


def test_stop_modal_app_is_noop_without_app_id(monkeypatch):
    monkeypatch.delenv("MODAL_APP_ID", raising=False)
    monkeypatch.delenv("MODAL_CLOUD_APP_ID", raising=False)
    info = G.stop_modal_app()
    assert info == {"stopped": False, "reason": "no Modal app id in the environment"}


def test_callback_aborts_on_rising_loss(monkeypatch):
    cb = G.HealthGateCallback(G.GateConfig(check_after_steps=3))
    control = SimpleNamespace(should_training_stop=False)
    monkeypatch.setattr(G, "peak_mem_gib", lambda: 50.9)
    monkeypatch.setattr(G, "stop_modal_app", lambda **k: {"stopped": False, "reason": "test"})
    for loss in (1.2, 1.3):
        cb.on_step_begin(None, None, control)
        cb.on_step_end(None, None, control)
        cb.on_log(None, None, control, logs={"loss": loss})
        assert control.should_training_stop is False
    cb.on_step_begin(None, None, control)
    cb.on_step_end(None, None, control)
    with pytest.raises(G.HealthGateAbort) as ei:
        cb.on_log(None, None, control, logs={"loss": 1.5})
    assert control.should_training_stop is True
    assert ei.value.code == 2 and not ei.value.result.ok
    assert any("not falling" in x for x in ei.value.result.reasons)


def test_callback_passes_on_falling_loss(monkeypatch):
    cb = G.HealthGateCallback(G.GateConfig(check_after_steps=3))
    control = SimpleNamespace(should_training_stop=False)
    monkeypatch.setattr(G, "peak_mem_gib", lambda: 50.9)
    # ~48 s/step
    times = iter([0.0, 48.0, 48.0, 96.0, 96.0, 144.0])
    monkeypatch.setattr(G.time, "perf_counter", lambda: next(times))
    for loss in (1.21, 1.205, 1.20):
        cb.on_step_begin(None, None, control)
        cb.on_step_end(None, None, control)
        cb.on_log(None, None, control, logs={"loss": loss})
    assert control.should_training_stop is False
    assert cb.result is not None and cb.result.ok
    assert cb.result.seconds_per_step == pytest.approx(48.0)


def test_tip_sft_calls_resolve_vlm_run_with_checkpoint_probe():
    """The Halo tip's sft.py must pass checkpoint_probe= (the hopper image's copy used the old vlm_checkpoint= kwarg)."""
    import ast
    # Prefer the checkout on sys.path / cwd; fall back to this repo (submission-skeleton is tip + competition/).
    candidates = [
        Path.cwd() / "scripts" / "training" / "sft.py",
        Path(__file__).resolve().parents[3] / "scripts" / "training" / "sft.py",
    ]
    path = next(p for p in candidates if p.is_file())
    calls = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            if name == "resolve_vlm_run":
                calls.append([k.arg for k in node.keywords])
    assert calls, f"no resolve_vlm_run call in {path}"
    for keys in calls:
        assert "checkpoint_probe" in keys, keys
        assert "vlm_checkpoint" not in keys, keys


def test_callback_subclasses_trainer_callback():
    from transformers import TrainerCallback, Trainer
    from transformers.trainer_callback import CallbackHandler, TrainerControl, TrainerState
    cb = G.HealthGateCallback(G.GateConfig(check_after_steps=3))
    assert isinstance(cb, TrainerCallback)
    # The 5.24 handler does getattr(callback, "on_train_begin")(...) — this is the crash from S2.
    h = CallbackHandler([cb], None, None, None, None)
    h.on_train_begin(None, TrainerState(), TrainerControl())
    assert "on_train_begin" in cb.events
    # inherited hook must exist and be callable; Trainer.add_callback accepts it
    assert callable(getattr(cb, "on_train_begin"))

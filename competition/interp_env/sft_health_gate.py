"""Fail-fast SFT health gate: after the first few optimizer steps, abort before the bulk of training if
loss is not finite and falling, peak GPU memory is too high, or seconds per step are too slow.

Thresholds are config values. Defaults come from the round-1 Mini LoRA run on 1xH200 (recipe:
packing 8192, batch 1, gradient_accumulation_steps 16): mean 47.6 s/step over 52 steps (sft_wall
2474 s); smoke peak alloc 50.9 GiB. Headroom is 1.5x on step time, rounded up to 72 s (47.6 * 1.5 = 71.4), and 25% on memory, rounded up to 64 GiB (50.9 * 1.25 = 63.625).

Intended for the submission train path (run.sh / train_with_gate.py). Does not modify Halo.
On a failing check the callback stops training, and if a Modal app id is in the environment it
runs ``modal app stop --yes <id>`` so the container does not keep billing for the rest of the job.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Round-1 measured figures the defaults are derived from (not the thresholds themselves).
R1_SECONDS_PER_STEP = 47.6
R1_PEAK_MEM_GIB = 50.9
DEFAULT_CHECK_AFTER_STEPS = 3
DEFAULT_MAX_SECONDS_PER_STEP = 72.0          # 47.6 * 1.5
DEFAULT_MAX_PEAK_MEM_GIB = 64.0              # 50.9 * 1.25
DEFAULT_MAX_LOSS_INCREASE = 0.0              # last must be strictly below first


@dataclass(frozen=True)
class GateConfig:
    check_after_steps: int = DEFAULT_CHECK_AFTER_STEPS
    max_seconds_per_step: float = DEFAULT_MAX_SECONDS_PER_STEP
    max_peak_mem_gib: float = DEFAULT_MAX_PEAK_MEM_GIB
    max_loss_increase: float = DEFAULT_MAX_LOSS_INCREASE

    def __post_init__(self) -> None:
        if self.check_after_steps < 3 or self.check_after_steps > 5:
            raise ValueError(f"check_after_steps must be 3..5, got {self.check_after_steps}")
        if self.max_seconds_per_step <= 0 or self.max_peak_mem_gib <= 0:
            raise ValueError("max_seconds_per_step and max_peak_mem_gib must be positive")


@dataclass
class GateResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    peak_mem_gib: float | None = None
    seconds_per_step: float | None = None
    n_steps: int = 0

    def summary(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        bits = [f"health_gate {status}", f"n_steps={self.n_steps}", f"losses={self.losses}"]
        if self.seconds_per_step is not None:
            bits.append(f"s_per_step={self.seconds_per_step:.2f}")
        if self.peak_mem_gib is not None:
            bits.append(f"peak_mem_gib={self.peak_mem_gib:.2f}")
        if self.reasons:
            bits.append("reasons=" + "; ".join(self.reasons))
        return " ".join(bits)


class HealthGateAbort(SystemExit):
    """Training aborted by the health gate. Status 2 so run.sh does not treat a partial adapter as success."""

    def __init__(self, result: GateResult):
        self.result = result
        super().__init__(2)


def load_gate_config(path: str | Path | None = None) -> GateConfig:
    """Load thresholds from a YAML file (unknown keys ignored). Missing file or path=None -> defaults."""
    if path is None:
        env = os.environ.get("HALO_SFT_HEALTH_GATE")
        path = env if env else None
    if not path:
        return GateConfig()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"health-gate config not found: {p}")
    import yaml
    raw = yaml.safe_load(p.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"health-gate config must be a mapping: {p}")
    allowed = set(GateConfig.__dataclass_fields__)
    return GateConfig(**{k: raw[k] for k in raw if k in allowed})


def evaluate_gate(
    losses: list[float],
    peak_mem_gib: float | None,
    seconds_per_step: float | None,
    config: GateConfig | None = None,
) -> GateResult:
    """Pure check on already-aggregated metrics. Safe to call from CPU unit tests."""
    cfg = config or GateConfig()
    reasons: list[str] = []
    n = len(losses)
    if n < cfg.check_after_steps:
        reasons.append(f"only {n} loss value(s); need {cfg.check_after_steps} to decide")
    finite = True
    for i, x in enumerate(losses):
        try:
            xf = float(x)
        except (TypeError, ValueError):
            finite = False
            reasons.append(f"loss[{i}] is not a number: {x!r}")
            continue
        if xf != xf or xf in (float("inf"), float("-inf")):  # NaN or Inf
            finite = False
            reasons.append(f"loss[{i}] is not finite: {xf}")
    if finite and n >= 2:
        first, last = float(losses[0]), float(losses[-1])
        if last >= first + cfg.max_loss_increase:
            reasons.append(
                f"loss is not falling: last {last} >= first {first} + max_loss_increase {cfg.max_loss_increase}"
            )
    if peak_mem_gib is not None and float(peak_mem_gib) > cfg.max_peak_mem_gib:
        reasons.append(f"peak memory {float(peak_mem_gib):.2f} GiB > {cfg.max_peak_mem_gib} GiB")
    if seconds_per_step is not None and float(seconds_per_step) > cfg.max_seconds_per_step:
        reasons.append(f"seconds per step {float(seconds_per_step):.2f} > {cfg.max_seconds_per_step}")
    return GateResult(
        ok=not reasons,
        reasons=reasons,
        losses=[_as_float(x) for x in losses],
        peak_mem_gib=None if peak_mem_gib is None else float(peak_mem_gib),
        seconds_per_step=None if seconds_per_step is None else float(seconds_per_step),
        n_steps=n,
    )


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def peak_mem_gib() -> float | None:
    """Peak allocated CUDA memory in GiB, or None when CUDA is not in use."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.cuda.max_memory_allocated() / (2**30)
    except Exception:
        return None


def modal_app_id() -> str | None:
    # Modal sets MODAL_APP_ID on containers. Never log anything else from the environment.
    for key in ("MODAL_APP_ID", "MODAL_CLOUD_APP_ID"):
        val = os.environ.get(key)
        if val:
            return val
    return None


def modal_app_stop_argv(app_id: str, modal_bin: str | None = None) -> list[str]:
    """The exact argv used to stop a Modal app. Always includes --yes (a bare `modal app stop` prompts and aborts)."""
    bin_ = modal_bin or os.environ.get("MODAL_BIN") or shutil.which("modal") or "modal"
    return [bin_, "app", "stop", "--yes", app_id]


def stop_modal_app(*, app_id: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Stop the current Modal app so a failed gate does not keep billing. No-op off Modal. Never launched from tests."""
    app_id = app_id or modal_app_id()
    if not app_id:
        return {"stopped": False, "reason": "no Modal app id in the environment"}
    argv = modal_app_stop_argv(app_id)
    if dry_run:
        return {"stopped": False, "reason": "dry_run", "argv": argv, "app_id": app_id}
    try:
        proc = subprocess.run(argv, check=False, capture_output=True, text=True, timeout=60)
        return {"stopped": proc.returncode == 0, "returncode": proc.returncode, "argv": argv, "app_id": app_id}
    except Exception as e:
        return {"stopped": False, "reason": f"{type(e).__name__}: {e}", "argv": argv, "app_id": app_id}


def abort(result: GateResult, *, stop_app: bool = True) -> None:
    print(f"[sft_health_gate] {result.summary()}", flush=True)
    if stop_app:
        info = stop_modal_app()
        print(f"[sft_health_gate] modal_app_stop {info}", flush=True)
    raise HealthGateAbort(result)


def _trainer_callback_base():
    """Late import so this module can be loaded in tests that only exercise evaluate_gate (no transformers needed for those)."""
    from transformers import TrainerCallback
    return TrainerCallback


def install(config: GateConfig | None = None) -> "HealthGateCallback":
    """Patch ``transformers.Trainer.__init__`` so Halo's SFT trainer picks up the callback after ``os.execvpe``
    or an in-process ``runpy`` of ``scripts/training/sft.py``. Idempotent."""
    cfg = config or load_gate_config()
    from transformers import Trainer

    existing = getattr(Trainer, "_halo_sft_health_gate", None)
    if existing is not None:
        return existing
    cb = HealthGateCallback(cfg)
    orig = Trainer.__init__

    def wrapped(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        self.add_callback(cb)

    Trainer.__init__ = wrapped  # type: ignore[method-assign]
    Trainer._halo_sft_health_gate = cb
    return cb


class HealthGateCallback(_trainer_callback_base()):
    """A transformers.TrainerCallback. Subclassing supplies the default hooks (including on_train_begin) that
    transformers 5.24+'s CallbackHandler looks up with bare getattr; gate logic is unchanged."""

    def __init__(self, config: GateConfig | None = None):
        super().__init__()
        self.config = config or GateConfig()
        self.losses: list[float] = []
        self.step_times: list[float] = []
        self._step_t0: float | None = None
        self._checked = False
        self.result: GateResult | None = None
        self.events: list[str] = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.events.append("on_train_begin")
        return super().on_train_begin(args, state, control, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        self.events.append("on_train_end")
        return super().on_train_end(args, state, control, **kwargs)

    def on_step_begin(self, args, state, control, **kwargs):
        self.events.append("on_step_begin")
        self._step_t0 = time.perf_counter()
        return super().on_step_begin(args, state, control, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        self.events.append("on_step_end")
        if self._step_t0 is not None:
            self.step_times.append(time.perf_counter() - self._step_t0)
            self._step_t0 = None
        return super().on_step_end(args, state, control, **kwargs)

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.events.append("on_log")
        super().on_log(args, state, control, logs=logs, **kwargs)
        if self._checked or not logs or "loss" not in logs:
            return
        self.losses.append(float(logs["loss"]))
        if len(self.losses) < self.config.check_after_steps:
            return
        self._checked = True
        # First optimizer step can include compile / cache warmup; prefer the mean of later steps when we have them.
        times = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        step_s = (sum(times) / len(times)) if times else None
        self.result = evaluate_gate(self.losses, peak_mem_gib(), step_s, self.config)
        print(f"[sft_health_gate] {self.result.summary()}", flush=True)
        if not self.result.ok:
            if control is not None:
                control.should_training_stop = True
            abort(self.result)


def as_jsonable(result: GateResult) -> dict[str, Any]:
    return asdict(result)

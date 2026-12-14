"""Rolling token log-prob guard for offline GRPO (efficiency-shot retry, round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md).
Why: the 265-step efficiency shot passed the health gate while the mean token log-prob of its own training completions fell from -0.5 to -4 (steps 25-75)
and both evaluated checkpoints collapsed. This guard stops the run and saves when the rolling mean falls below a floor.

Value per logged step = mean of the finite values among positive/logps_mean and negative/logps_mean (the policy's mean token log-prob on the group's
positive- and negative-advantage completions). Rolling window = the last WINDOW logged steps (logging_steps is 1, so WINDOW steps). The guard trips
when the window is full and its mean is below FLOOR.
Pure functions (no torch / transformers) are importable on CPU; the TrainerCallback is built lazily. Enabled by env EFF_LOGP_GUARD_FLOOR (and optional
EFF_LOGP_GUARD_WINDOW, default 5) through grpo_callbacks.install; off when the env is unset, so every earlier run is unchanged."""
from __future__ import annotations
import json, math, os
from collections import deque
from pathlib import Path

DEFAULT_WINDOW = 5
POS, NEG = "positive/logps_mean", "negative/logps_mean"


def _finite(x):
    try: return math.isfinite(float(x))
    except Exception: return False


def step_value(log):
    """mean of the finite positive/negative mean log-probs of one log row; None when neither is present."""
    v = [float(log[k]) for k in (POS, NEG) if k in log and _finite(log[k])]
    return sum(v) / len(v) if v else None


class RollingLogp:
    def __init__(self, window=DEFAULT_WINDOW, floor=-0.8):
        self.window, self.floor = int(window), float(floor)
        self.buf = deque(maxlen=self.window); self.trip = None

    def push(self, step, value):
        """-> None, or the trip record {step, mean, window, floor} the first time the full window's mean is below the floor."""
        if value is None or self.trip is not None: return self.trip
        self.buf.append(float(value))
        if len(self.buf) == self.window:
            m = sum(self.buf) / self.window
            if m < self.floor:
                self.trip = {"step": int(step), "rolling_mean_logp": round(m, 4), "window": self.window, "floor": self.floor, "values": [round(x, 4) for x in self.buf]}
        return self.trip

    def mean(self):
        return sum(self.buf) / len(self.buf) if self.buf else None


def replay(logs, window=DEFAULT_WINDOW, floor=-0.8):
    """first trip over a list of log rows (each with 'step'), or None."""
    g = RollingLogp(window, floor)
    for l in sorted((l for l in logs if "step" in l), key=lambda l: l["step"]):
        if g.push(l["step"], step_value(l)): return g.trip
    return None


def window_mean_at(logs, upto_step, window=DEFAULT_WINDOW):
    """mean step value over the last <= window logged steps with step <= upto_step (the 'training window' of a checkpoint); None if no values."""
    vals = [(l["step"], step_value(l)) for l in logs if "step" in l and l["step"] <= upto_step]
    vals = [v for s, v in sorted(vals) if v is not None][-window:]
    return sum(vals) / len(vals) if vals else None


def prefilter(logs, ckpt_steps, window=DEFAULT_WINDOW, floor=-1.0):
    """per checkpoint step: the training-window mean log-prob and whether the checkpoint is skipped (window mean < floor, or no window at all)."""
    out = {}
    for s in ckpt_steps:
        m = window_mean_at(logs, s, window)
        out[int(s)] = {"window_mean_logp": None if m is None else round(m, 4), "skip": (m is None) or m < floor, "floor": floor, "window": window}
    return out


def make_guard_callback(out_dir, floor, window=DEFAULT_WINDOW):
    from transformers import TrainerCallback
    state = RollingLogp(window, floor); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    class LogpGuard(TrainerCallback):
        guard = state
        def on_log(self, args, trainer_state, control, logs=None, **kw):
            if not logs or "loss" not in logs: return control
            t = state.push(trainer_state.global_step, step_value(logs))
            if t is not None and not (out / "LOGP_GUARD_HIT").is_file():
                control.should_training_stop = True; control.should_save = True
                (out / "LOGP_GUARD_HIT").write_text(json.dumps(t))
                print(f"[grpo] LOGP_GUARD stop+save at step {trainer_state.global_step}: rolling mean {t['rolling_mean_logp']} < {floor} over {window} steps", flush=True)
            return control
    return LogpGuard()


def from_env(out_dir):
    f = os.environ.get("EFF_LOGP_GUARD_FLOOR")
    if f in (None, ""): return None
    return make_guard_callback(out_dir, float(f), int(os.environ.get("EFF_LOGP_GUARD_WINDOW") or DEFAULT_WINDOW))

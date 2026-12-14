"""Callbacks + pure verdict for the offline-GRPO stage. Importable on CPU (transformers only for the callback classes)."""
from __future__ import annotations
import json, math, os, statistics, time
from pathlib import Path

MAX_S_PER_STEP = 36.0
MAX_PEAK_GIB = 120.0
MIN_STEPS = 20


def _finite(x):
    try: return math.isfinite(float(x))
    except Exception: return False


def _third_means(xs):
    n = len(xs); k = max(1, n // 3)
    return statistics.mean(xs[:k]), statistics.mean(xs[-k:])


def grpo_health_verdict(metrics, max_s=MAX_S_PER_STEP, max_gib=MAX_PEAK_GIB, min_steps=MIN_STEPS):
    """PREREGISTERED Health gate. metrics = {"logs": [log dicts with step/loss/...], "step_times": [s], "peak_mem_gib": float|None}.
    PASS iff: (a) every logged loss is finite; (b) mean s/step (first step excluded) <= max_s; (c) peak memory <= max_gib (None on CPU = not checked);
    (d) >= min_steps optimizer steps completed; (e) TREND: last-third mean loss < first-third mean loss OR the positive-minus-negative mean
    token-logprob gap (logged `positive/logps_mean` - `negative/logps_mean`) is larger in the last third than the first third."""
    logs = [l for l in metrics.get("logs", []) if "loss" in l]; losses = [l["loss"] for l in logs]
    st = metrics.get("step_times", []); st = st[1:] if len(st) > 1 else st
    out = {"n_logged_steps": len(logs), "reasons": []}
    out["loss_finite"] = bool(losses) and all(_finite(x) for x in losses)
    out["mean_s_per_step"] = round(statistics.mean(st), 2) if st else None
    out["peak_mem_gib"] = metrics.get("peak_mem_gib")
    if not out["loss_finite"]: out["reasons"].append("loss not finite or no loss logged")
    if out["mean_s_per_step"] is not None and out["mean_s_per_step"] > max_s: out["reasons"].append(f"s/step {out['mean_s_per_step']} > {max_s}")
    if out["peak_mem_gib"] is not None and out["peak_mem_gib"] > max_gib: out["reasons"].append(f"peak {out['peak_mem_gib']} GiB > {max_gib}")
    if len(logs) < min_steps: out["reasons"].append(f"only {len(logs)} steps < {min_steps}")
    trend = {"loss_down": None, "logp_gap_up": None}
    if out["loss_finite"] and len(losses) >= 3:
        a, b = _third_means(losses); trend["loss_first_third"], trend["loss_last_third"] = round(a, 5), round(b, 5); trend["loss_down"] = bool(b < a)
    gaps = [l["positive/logps_mean"] - l["negative/logps_mean"] for l in logs if _finite(l.get("positive/logps_mean")) and _finite(l.get("negative/logps_mean"))]
    if len(gaps) >= 3:
        a, b = _third_means(gaps); trend["gap_first_third"], trend["gap_last_third"] = round(a, 5), round(b, 5); trend["logp_gap_up"] = bool(b > a)
    out["trend"] = trend; out["trend_ok"] = bool(trend["loss_down"] or trend["logp_gap_up"])
    if not out["trend_ok"]: out["reasons"].append("no loss-down and no logp-gap-up trend")
    out["ok"] = not out["reasons"]
    return out


def _cb_base():
    from transformers import TrainerCallback
    return TrainerCallback


def make_callbacks(out_dir, stop_ts=None):
    """-> (recorder, deadline) TrainerCallback instances. Recorder persists metrics JSON on every log; deadline stops+saves at stop_ts (epoch s)."""
    Base = _cb_base(); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    class Recorder(Base):
        def __init__(self):
            super().__init__(); self.logs = []; self.step_times = []; self._t0 = None; self.t_train0 = None
        def on_train_begin(self, args, state, control, **kw): self.t_train0 = time.time(); return super().on_train_begin(args, state, control, **kw)
        def on_step_begin(self, args, state, control, **kw): self._t0 = time.perf_counter(); return super().on_step_begin(args, state, control, **kw)
        def on_step_end(self, args, state, control, **kw):
            if self._t0 is not None: self.step_times.append(time.perf_counter() - self._t0); self._t0 = None
            return super().on_step_end(args, state, control, **kw)
        def peak(self):
            try:
                import torch
                return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
            except Exception: return None
        def snapshot(self):
            return {"logs": self.logs, "step_times": [round(x, 3) for x in self.step_times], "peak_mem_gib": self.peak(),
                    "train_wall_s": round(time.time() - self.t_train0, 1) if self.t_train0 else None}
        def on_log(self, args, state, control, logs=None, **kw):
            super().on_log(args, state, control, logs=logs, **kw)
            if logs and "loss" in logs:
                row = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in logs.items()}; row["step"] = int(state.global_step)
                row["step_s"] = round(self.step_times[-1], 2) if self.step_times else None; row["peak_gib"] = self.peak(); self.logs.append(row)
                print("[grpo] " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k in ("step", "loss", "grad_norm", "learning_rate", "positive/logps_mean", "negative/logps_mean", "step_s", "peak_gib")}), flush=True)
                try: (out / "grpo_metrics.json").write_text(json.dumps(self.snapshot()))
                except Exception: pass
        def on_train_end(self, args, state, control, **kw):
            try: (out / "grpo_metrics.json").write_text(json.dumps(self.snapshot()))
            except Exception: pass
            return super().on_train_end(args, state, control, **kw)

    class Deadline(Base):
        def __init__(self): super().__init__(); self.hit = False
        def on_step_end(self, args, state, control, **kw):
            if stop_ts and time.time() >= stop_ts and not self.hit:
                self.hit = True; control.should_training_stop = True; control.should_save = True
                print(f"[grpo] DEADLINE stop+save at step {state.global_step}", flush=True)
                (out / "DEADLINE_HIT").write_text(str(state.global_step))
            return super().on_step_end(args, state, control, **kw)

    return Recorder(), Deadline()


def install(out_dir, stop_ts=None):
    """Patch transformers.Trainer.__init__ (like sft_health_gate.install) so the offline-GRPO trainer built inside scripts/training/grpo/offline.py carries them."""
    from transformers import Trainer
    if getattr(Trainer, "_pivot_grpo_cbs", None) is not None: return Trainer._pivot_grpo_cbs
    rec, dl = make_callbacks(out_dir, stop_ts); orig = Trainer.__init__
    import logp_guard as LG   # off unless env EFF_LOGP_GUARD_FLOOR is set (efficiency-shot retry); same dir as this file
    lg = LG.from_env(out_dir)
    def wrapped(self, *a, **k):
        orig(self, *a, **k); self.add_callback(rec); self.add_callback(dl)
        if lg is not None: self.add_callback(lg)
    Trainer.__init__ = wrapped; Trainer._pivot_grpo_cbs = (rec, dl); Trainer._pivot_grpo_orig_init = orig
    return rec, dl

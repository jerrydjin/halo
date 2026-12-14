#!/usr/bin/env python3
"""Halo SFT continued from an existing LoRA adapter (FULL swing arm a). Run from the repo root (or /workspace):

    python round2/fullswing/fsw_sft.py CONFIG.yaml --init-adapter DIR [--init-mode peft_model|load_state] [--expect-lora R,ALPHA] [--key=value ...]

Resolves Halo's own scripts/training/sft.py exactly as `halo launch sft` does (competition/repro/train_with_gate.resolve_sft_script),
loads it with importlib and runs its own main() in this process, after:
 1. the SFT health gate (competition/interp_env/sft_health_gate.install, config HALO_SFT_HEALTH_GATE or competition/configs/sft_health_gate.yaml)
    and a step recorder (FSW_STEP_LOG: per-step wall time, peak GiB, logged loss);
 2. the init adapter. Mode peft_model (default): the module's configure_adapter_training is wrapped so the loaded model becomes
    PeftModel.from_pretrained(model, DIR, is_trainable=True), and the trainer (DistributedSFTTrainer subclass) receives that PeftModel
    with peft_config=None. Mode load_state: Halo builds the LoRA as usual and the trainer subclass loads DIR's tensors with
    set_peft_model_state_dict right after construction (before the optimizer exists).
    Both modes assert r / lora_alpha == --expect-lora (default 16,32) == the config, the adapter's target modules select the same live
    modules as the config regex, every saved lora key loads (no missing / unexpected lora keys), and that the live lora_B abs-sum seen by
    the constructed trainer equals the file's (printed as FSW_INIT_JSON before step 1).
`init_adapter` (YAML key, --init-adapter, env FSW_INIT_ADAPTER) and the wrapper flags are stripped before Halo's parser sees argv/YAML."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FSW_ONLY_KEYS = ("init_adapter",)
INIT_MODES = ("peft_model", "load_state")
DEFAULT_MODE = "peft_model"
DEFAULT_EXPECT_LORA = (16, 32)
GATE_DEFAULT_REL = "competition/configs/sft_health_gate.yaml"


def repo_root() -> Path:
    for c in (os.environ.get("FSW_REPO_ROOT"), Path.cwd(), HERE.parents[1], "/workspace"):
        if c and (Path(c) / "scripts/training/sft.py").is_file() and (Path(c) / "halo").is_dir():
            return Path(c).resolve()
    raise FileNotFoundError("scripts/training/sft.py + halo/ not found (run from the repo / /workspace root or set FSW_REPO_ROOT)")


def _extend_path(root: Path):
    for p in (root, root / "competition" / "repro", root / "competition" / "interp_env", root / "round2" / "pivot" / "forced_stop_train"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ---------------------------------------------------------------- argv / config (pure)
def split_argv(argv):
    """-> dict(config, rest, init_adapter, mode, expect_lora). Wrapper flags never reach Halo."""
    argv = list(argv); out = {"init_adapter": None, "mode": None, "expect_lora": None}; rest = []; i = 0
    flags = {"--init-adapter": "init_adapter", "--init-mode": "mode", "--expect-lora": "expect_lora"}
    while i < len(argv):
        a = argv[i]; key = a.split("=", 1)[0]
        if key in flags:
            if "=" in a:
                out[flags[key]] = a.split("=", 1)[1]; i += 1
            else:
                out[flags[key]] = argv[i + 1]; i += 2
            continue
        rest.append(a); i += 1
    if not rest or not rest[0].endswith((".yaml", ".yml")):
        raise SystemExit("usage: fsw_sft.py CONFIG.yaml --init-adapter DIR [--init-mode peft_model|load_state] [--expect-lora R,ALPHA] [--key=value ...]")
    out["config"], out["rest"] = rest[0], rest[1:]
    out["mode"] = out["mode"] or os.environ.get("FSW_INIT_ADAPTER_MODE") or DEFAULT_MODE
    if out["mode"] not in INIT_MODES:
        raise SystemExit(f"--init-mode must be one of {INIT_MODES}, got {out['mode']!r}")
    el = out["expect_lora"] or os.environ.get("FSW_EXPECT_LORA")
    out["expect_lora"] = tuple(int(x) for x in el.split(",")) if el else DEFAULT_EXPECT_LORA
    return out


def strip_config(cfg_path, out_dir=None):
    """Pop the wrapper-only keys from the YAML (Halo's parser rejects unknown keys). -> (clean_yaml_path, popped)."""
    import yaml
    c = yaml.safe_load(Path(cfg_path).read_text()) or {}
    popped = {k: c.pop(k) for k in FSW_ONLY_KEYS if k in c}
    d = Path(out_dir or tempfile.mkdtemp(prefix="fsw_cfg_")); d.mkdir(parents=True, exist_ok=True)
    clean = d / (Path(cfg_path).stem + ".halo.yaml"); clean.write_text(yaml.safe_dump(c, sort_keys=False))
    return clean, popped


def resolve_init_adapter(argv_value, popped):
    v = argv_value or os.environ.get("FSW_INIT_ADAPTER") or popped.get("init_adapter")
    return str(v) if v else None


def parse_config(cfg_path, root=None):
    """Halo's own parser + dataclasses, exactly as sft.py's parse_script_args reads them (minus the process group)."""
    root = root or repo_root(); _extend_path(root)
    from trl import SFTConfig
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    clean, popped = strip_config(cfg_path)
    try:
        import torch
        no_gpu = not torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        no_gpu = True
    if no_gpu:   # CPU preflight only (the GPU run parses inside sft.py itself): TrainingArguments refuses bf16 without a GPU
        import yaml
        c = yaml.safe_load(Path(clean).read_text()) or {}
        c.update(use_cpu=True, bf16=False); Path(clean).write_text(yaml.safe_dump(c, sort_keys=False))
        popped = dict(popped, _cpu_parse=True)
    out = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)).parse_yaml_file(str(clean))
    return out, popped


# ---------------------------------------------------------------- script
def load_sft_script(root: Path):
    """Halo's sft.py as `halo launch sft` resolves it, loaded as a module (its main() is not run here)."""
    _extend_path(root)
    from train_with_gate import resolve_sft_script
    script = resolve_sft_script(root)
    spec = importlib.util.spec_from_file_location("fsw_halo_sft_script", script)
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    S.__fsw_script_path__ = str(script)
    return S


# ---------------------------------------------------------------- init adapter
def _plain(t):
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def live_lora_b(model):
    import fs_offline_grpo as W
    return W.lora_b_checksum((k, _plain(p)) for k, p in model.named_parameters() if "lora_B" in k)


def _load_report(res, file_sd, model):
    unexpected = [k for k in (getattr(res, "unexpected_keys", None) or []) if "lora_" in k]
    missing = [k for k in (getattr(res, "missing_keys", None) or []) if "lora_" in k]
    n_live = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
    rep = {"unexpected_lora_keys": len(unexpected), "missing_lora_keys": len(missing), "file_tensors": len(file_sd), "live_lora_params": n_live,
           "unexpected_head": unexpected[:3], "missing_head": missing[:3]}
    assert not unexpected and not missing, f"init adapter keys do not load cleanly: {rep}"
    assert n_live == len(file_sd), f"live lora params {n_live} != file tensors {len(file_sd)}"
    return rep


def install_init_adapter(S, adapter_dir, mode=DEFAULT_MODE, expect_lora=DEFAULT_EXPECT_LORA, report_path=None):
    """Patch S.configure_adapter_training and S.DistributedSFTTrainer (see module docstring). -> state dict (filled during the run)."""
    import fs_offline_grpo as W
    assert mode in INIT_MODES, mode
    ad = Path(adapter_dir)
    assert (ad / "adapter_config.json").is_file() and (ad / "adapter_model.safetensors").is_file(), f"init adapter {ad}: files missing"
    ac = json.loads((ad / "adapter_config.json").read_text())
    assert (int(ac["r"]), int(ac["lora_alpha"])) == tuple(expect_lora), f"init adapter r/alpha {ac['r']}/{ac['lora_alpha']} != expected {expect_lora}"
    state = {"mode": mode, "dir": str(ad), "expect_lora": list(expect_lora), "sft_script": getattr(S, "__fsw_script_path__", None)}
    stock_cat = S.configure_adapter_training

    def emit():
        rec = {k: v for k, v in state.items() if k != "peft_model"}
        print("FSW_INIT_JSON " + json.dumps(rec), flush=True)
        if report_path:
            Path(report_path).write_text(json.dumps(rec, indent=1))

    def configure_adapter_training(args, model, model_config, expected_task_type="CAUSAL_LM"):
        peft_config = stock_cat(args, model, model_config, expected_task_type)
        assert peft_config is not None, "init_adapter needs an attention LoRA run (use_peft: true with lora_target_modules)"
        assert (int(model_config.lora_r), int(model_config.lora_alpha)) == tuple(expect_lora), \
            f"config lora_r/alpha {model_config.lora_r}/{model_config.lora_alpha} != expected {expect_lora}"
        W.check_adapter_config(ad, model_config, model, peft_config)
        state["target_modules_matched"] = len(W.matched_modules(model, ac["target_modules"]))
        file_sd, fsum = W.file_checksum(ad)
        state["file_lora_B"] = fsum
        if mode == "peft_model":
            from peft import PeftModel, set_peft_model_state_dict
            pm = PeftModel.from_pretrained(model, str(ad), is_trainable=True)
            assert pm.base_model.model is model, "PeftModel did not wrap the loaded model in place"
            dev = next(p.device for n, p in pm.named_parameters() if "lora_" in n)
            state["key_load"] = _load_report(set_peft_model_state_dict(pm, {k: v.to(dev) for k, v in file_sd.items()}), file_sd, pm)
            state["peft_model"] = pm
            state["trainable_params"] = sum(p.numel() for p in pm.parameters() if p.requires_grad)
            assert state["trainable_params"] > 0, "loaded adapter holds no trainable parameter"
        return peft_config

    Base = S.DistributedSFTTrainer

    class InitAdapterSFTTrainer(Base):
        def __init__(self, *a, model=None, peft_config=None, **kw):
            from peft import PeftModel
            if mode == "peft_model":
                pm = state.get("peft_model")
                assert pm is not None and pm.base_model.model is model, "trainer did not receive the model the init adapter was loaded into"
                super().__init__(*a, model=pm, peft_config=None, **kw)
            else:
                super().__init__(*a, model=model, peft_config=peft_config, **kw)
                from peft import set_peft_model_state_dict
                from halo.models.introspection.unwrapping import find_peft_model
                m = find_peft_model(self.model)
                assert isinstance(m, PeftModel), f"load_state expects a PeftModel inside the trainer, got {type(self.model).__name__}"
                file_sd, _ = W.file_checksum(ad)
                dev = next(p.device for n, p in m.named_parameters() if "lora_" in n)
                state["key_load"] = _load_report(set_peft_model_state_dict(m, {k: v.to(dev) for k, v in file_sd.items()}), file_sd, m)
            from halo.models.introspection.unwrapping import find_peft_model
            held = find_peft_model(self.model)
            assert held is not None, "the trainer holds no PeftModel: the init adapter was merged away or never attached"
            live = live_lora_b(held)
            W._verify_loaded(state["file_lora_B"], live)   # count equal, non-zero, abs-sum within 1e-2 relative
            state["live_lora_B_before_step1"] = live
            state["trainable_params"] = sum(p.numel() for p in held.parameters() if p.requires_grad)
            state["accepts_peft_model_without_config"] = mode == "peft_model"
            emit()

    S.configure_adapter_training = configure_adapter_training
    S.DistributedSFTTrainer = InitAdapterSFTTrainer
    return state


# ---------------------------------------------------------------- gate + recorder
def _callback_base():
    from transformers import TrainerCallback
    return TrainerCallback


def install_step_recorder(path):
    """Per optimizer step: wall seconds, peak allocated GiB, logged loss -> JSON at `path` (rewritten every step). Idempotent."""
    from transformers import Trainer
    if getattr(Trainer, "_fsw_step_recorder", None) is not None:
        return Trainer._fsw_step_recorder

    class StepRecorder(_callback_base()):
        def __init__(self):
            super().__init__(); self.rows = []; self.t0 = None; self.logs = []

        def _peak(self):
            try:
                import torch
                return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None
            except Exception:  # noqa: BLE001
                return None

        def _dump(self):
            Path(path).write_text(json.dumps({"steps": self.rows, "logs": self.logs}))

        def on_step_begin(self, args, state, control, **kw):
            self.t0 = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            if self.t0 is not None:
                self.rows.append({"step": int(state.global_step), "wall_s": round(time.perf_counter() - self.t0, 3), "peak_gib": self._peak()})
                self.t0 = None; self._dump()

        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                self.logs.append(dict(logs, step=int(state.global_step))); self._dump()

    cb = StepRecorder(); orig = Trainer.__init__

    def wrapped(self, *a, **kw):
        orig(self, *a, **kw); self.add_callback(cb)

    Trainer.__init__ = wrapped
    Trainer._fsw_step_recorder = cb
    return cb


def install_gate(root: Path):
    import sft_health_gate as G
    p = os.environ.get("HALO_SFT_HEALTH_GATE") or str(root / GATE_DEFAULT_REL)
    cfg = G.load_gate_config(p if Path(p).is_file() else None)
    print(f"fsw_sft: health_gate={cfg}", flush=True)
    return G.install(cfg)


# ---------------------------------------------------------------- entry
def run(argv, *, model_loader=None, gate=True):
    """Halo's sft.py main() with the init adapter. model_loader replaces the module's load_policy_model (CPU dry run on a tiny model)."""
    a = split_argv(argv)
    root = repo_root(); os.chdir(root); _extend_path(root)
    clean, popped = strip_config(a["config"])
    init = resolve_init_adapter(a["init_adapter"], popped)
    if not init:
        raise SystemExit("fsw_sft: --init-adapter DIR (or init_adapter in the YAML, or FSW_INIT_ADAPTER) is required")
    S = load_sft_script(root)
    print(f"fsw_sft: sft_script={S.__fsw_script_path__} init_adapter={init} mode={a['mode']} expect_lora={a['expect_lora']}", flush=True)
    install_init_adapter(S, init, a["mode"], a["expect_lora"], report_path=os.environ.get("FSW_INIT_REPORT"))
    if model_loader is not None:
        S.load_policy_model = model_loader
    if gate:
        install_gate(root)
    if os.environ.get("FSW_STEP_LOG"):
        install_step_recorder(os.environ["FSW_STEP_LOG"])
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    sys.argv = [S.__fsw_script_path__, str(clean), *a["rest"]]
    S.with_distributed_teardown(S.main)()
    return 0


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))

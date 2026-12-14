#!/usr/bin/env python3
"""Thin wrapper around Halo's own offline GRPO (scripts/training/grpo/offline.py, loaded with importlib and run through its own main()).
Same CLI and config as the stock script:  python fs_offline_grpo.py CONFIG.yaml [--init-adapter DIR] [--key=value ...]
Differences, all installed before main() runs:
 1. render_offline_grpo_row -> pass-through for pre-rendered rows (str prompt, str completions); message-list rows still go to the stock renderer.
 2. halo.data.pipeline.prompt_completion._close_completions -> never appends an eos, only truncates to max_completion_length (patched on the module
    object tokenize_prompt_completions reads it from at call time). Contrast rows are mid-thought slices and must not be taught an eos; forced rows
    already end in <|end_message|><|content_model_end_sampling|>; for stock GRPO rows the only difference is the single 2,047-token truncated sample.
    datasets caching is disabled so a cached stock tokenization (same map fn, same kwargs) can never be reused.
    String prompt columns pass load_script_datasets / reject_image_columns unpatched: drop_empty_conversation_rows only tests len() > 0, and
    the image probe only parses a str cell that opens a JSON list ('['), which a pre-rendered prompt (starts '<|message_') never does; run() asserts that.
 3. Optional init adapter (--init-adapter DIR, env FS_INIT_ADAPTER, or the config key init_adapter, popped before Halo parses the YAML because its
    parser rejects unknown keys): continue training an existing PEFT adapter. Mode FS_INIT_ADAPTER_MODE=peft_model (default): configure_adapter_training
    is wrapped to PeftModel.from_pretrained(model, DIR, is_trainable=True) and the trainer class is subclassed to receive that PeftModel with
    peft_config=None (prepare_policy_model then keeps it as is: no merge, no new adapter). Mode load_state (fallback): Halo creates the adapter as usual
    and the trainer subclass loads DIR's weights into it with set_peft_model_state_dict right after construction (before the optimizer exists).
    Both modes assert r / alpha / target modules equal the config's and log a checksum of the loaded lora_B tensors.
 4. run(argv, model_loader=...) replaces load_model_and_tokenizer (CPU dry-run on a tiny model); the health gate + recorder are installed exactly as
    grpo/train_grpo_with_gate.py does (HALO_SFT_HEALTH_GATE, PIVOT_GRPO_OUT, PIVOT_GRPO_STOP_TS)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_common as F  # noqa: E402

FS_ONLY_KEYS = ("init_adapter",)


def repo_root() -> Path:
    for c in (Path(os.environ["PIVOT_REPO_ROOT"]) if os.environ.get("PIVOT_REPO_ROOT") else None, Path.cwd(), F.REPO, Path("/workspace")):
        if c is not None and (c / "scripts/training/grpo/offline.py").is_file():
            return c.resolve()
    raise FileNotFoundError("scripts/training/grpo/offline.py not found (run from the repo / /workspace root or set PIVOT_REPO_ROOT)")


def _extra_paths(root: Path):
    for p in (root, F.PIVOT / "grpo", Path("/code"), root / "competition" / "interp_env", Path("/workspace/competition/interp_env")):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def load_offline_script(root: Path | None = None):
    root = root or repo_root(); _extra_paths(root)
    spec = importlib.util.spec_from_file_location("fs_offline_script", root / "scripts/training/grpo/offline.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    return S


# ---------------------------------------------------------------- argv / config
def split_argv(argv):
    """-> (config_path, rest, init_adapter_from_argv). Strips --init-adapter DIR / --init-adapter=DIR before Halo sees argv."""
    argv = list(argv); init = None; rest = []; i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--init-adapter":
            init = argv[i + 1]; i += 2; continue
        if a.startswith("--init-adapter="):
            init = a.split("=", 1)[1]; i += 1; continue
        rest.append(a); i += 1
    assert rest and rest[0].endswith((".yaml", ".yml")), "usage: fs_offline_grpo.py CONFIG.yaml [--init-adapter DIR] [--key=value ...]"
    return rest[0], rest[1:], init


def strip_config(cfg_path, out_dir=None):
    """Pop the wrapper-only keys from the YAML (Halo's parser rejects unknown keys). -> (clean_yaml_path, popped dict)."""
    import yaml
    c = yaml.safe_load(Path(cfg_path).read_text()) or {}
    popped = {k: c.pop(k) for k in FS_ONLY_KEYS if k in c}
    d = Path(out_dir or tempfile.mkdtemp(prefix="fs_cfg_")); d.mkdir(parents=True, exist_ok=True)
    clean = d / (Path(cfg_path).stem + ".halo.yaml"); clean.write_text(yaml.safe_dump(c, sort_keys=False))
    return clean, popped


def resolve_init_adapter(argv_value, popped):
    v = argv_value or os.environ.get("FS_INIT_ADAPTER") or popped.get("init_adapter")
    return str(v) if v else None


def parse_config(cfg_path):
    """Parse a config with Halo's own parser and dataclasses, exactly as offline.py does (minus the process group). -> tuple of 4 dataclasses."""
    S_root = repo_root(); sys.path.insert(0, str(S_root))
    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    clean, popped = strip_config(cfg_path)
    out = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)).parse_yaml_file(str(clean))
    return out, popped


# ---------------------------------------------------------------- patches
def install_patches(S):
    """Patch 1 (render pass-through) on the loaded script module and patch 2 (no-eos close) on halo.data.pipeline.prompt_completion. Idempotent."""
    import halo.data.pipeline.prompt_completion as PC
    stock_render = getattr(S, "_fs_stock_render", None) or S.render_offline_grpo_row

    def render_offline_grpo_row(row, tokenizer=None, tools_field=None, reasoning_effort_field=None):
        if F.is_prerendered_row(row):
            return F.passthrough_render_row(row)
        assert not any(isinstance(c, str) for c in row["completions"]), "mixed row: message-list prompt with str completions"
        return stock_render(row, tokenizer=tokenizer, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field)

    S._fs_stock_render = stock_render
    S.render_offline_grpo_row = render_offline_grpo_row
    if not hasattr(PC, "_fs_stock_close"):
        PC._fs_stock_close = PC._close_completions
    PC._close_completions = F.no_eos_close_completions
    try:
        import datasets
        datasets.disable_caching()
    except ImportError:
        pass
    return {"render_patched": S.render_offline_grpo_row is render_offline_grpo_row, "close_patched": PC._close_completions is F.no_eos_close_completions}


def check_prerendered_dataset(path):
    """Every row is a pre-rendered str group whose prompt cannot be mistaken for JSON conversation text by Halo's image probe."""
    n = 0
    for r in F.read_jsonl(path):
        if F.is_prerendered_row(r):
            assert not r["prompt"].lstrip().startswith("["), "pre-rendered prompt opens with '[' (Halo's image probe would parse it as JSON)"
            assert all(isinstance(c, str) for c in r["completions"]) and len(r["completions"]) == len(r["rewards"])
            n += 1
    return n


# ---------------------------------------------------------------- init adapter
def _target_matches(name: str, spec) -> bool:
    if isinstance(spec, str):
        return re.fullmatch(spec, name) is not None
    return any(name == t or name.endswith("." + t) for t in spec)


def matched_modules(model, spec):
    return sorted(n for n, _ in model.named_modules() if n and _target_matches(n, spec))


def _norm_key(k: str) -> str:
    return k.replace(".default", "")


def lora_b_checksum(named_tensors):
    """sha256 (first 16 hex) and abs-sum over float32 lora_B tensors, keys normalized (adapter name stripped) and sorted."""
    import torch
    h = hashlib.sha256(); total = 0.0; n = 0
    for k, v in sorted((_norm_key(k), v) for k, v in named_tensors if "lora_B" in k):
        t = v.detach().to("cpu", torch.float32).contiguous()
        h.update(k.encode()); h.update(t.numpy().tobytes()); total += float(t.abs().sum()); n += 1
    return {"n_lora_B": n, "sha16": h.hexdigest()[:16], "abs_sum": total}


def file_checksum(adapter_dir):
    from safetensors.torch import load_file
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    return sd, lora_b_checksum(sd.items())


def check_adapter_config(adapter_dir, model_config, model=None, peft_config=None):
    """Assert the held adapter's r / alpha / target modules equal the run config's. Target modules compare by the modules each spec matches on the live
    model (Halo may store the regex resolved to paths); without a model they must be equal as written."""
    ac = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    assert (Path(adapter_dir) / "adapter_model.safetensors").is_file(), f"{adapter_dir}: adapter_model.safetensors missing"
    assert int(ac["r"]) == int(model_config.lora_r), f"init adapter r={ac['r']} != config lora_r={model_config.lora_r}"
    assert float(ac["lora_alpha"]) == float(model_config.lora_alpha), f"init adapter alpha={ac['lora_alpha']} != config lora_alpha={model_config.lora_alpha}"
    held = ac["target_modules"]; want = getattr(peft_config, "target_modules", None) or model_config.lora_target_modules
    if model is not None:
        a, b = matched_modules(model, held), matched_modules(model, want)
        assert a and a == b, f"init adapter target modules match {len(a)} modules, the config's match {len(b)}: they differ"
    else:
        assert held == want, f"init adapter target_modules {held!r} != config {want!r}"
    return ac


def install_init_adapter(S, adapter_dir, mode=None):
    mode = mode or os.environ.get("FS_INIT_ADAPTER_MODE", "peft_model")
    assert mode in ("peft_model", "load_state"), mode
    assert (Path(adapter_dir) / "adapter_config.json").is_file(), f"init adapter {adapter_dir}: adapter_config.json missing"
    state = {"mode": mode, "dir": str(adapter_dir)}
    stock_cat = S.configure_adapter_training

    def configure_adapter_training(args, model, model_config, expected_task_type="CAUSAL_LM"):
        peft_config = stock_cat(args, model, model_config, expected_task_type)
        assert peft_config is not None, "init_adapter needs an attention LoRA run (use_peft: true with lora_target_modules)"
        check_adapter_config(adapter_dir, model_config, model, peft_config)
        state["file_checksum"] = file_checksum(adapter_dir)[1]
        if mode == "peft_model":
            from peft import PeftModel
            pm = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
            assert pm.base_model.model is model, "PeftModel did not wrap the loaded model in place"
            live = lora_b_checksum((k, p) for k, p in pm.named_parameters() if "lora_B" in k)
            _verify_loaded(state["file_checksum"], live); state["live_checksum"] = live; state["peft_model"] = pm
            n_tr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
            assert n_tr > 0, "loaded adapter holds no trainable parameter"
            print(f"[fs] init_adapter {adapter_dir} mode=peft_model lora_B={live} trainable_params={n_tr}", flush=True)
        return peft_config

    Base = S.OfflineGRPOTrainer

    class InitAdapterTrainer(Base):
        def __init__(self, *a, model=None, peft_config=None, **kw):
            if mode == "peft_model":
                pm = state.get("peft_model")
                assert pm is not None and pm.base_model.model is model, "trainer did not receive the model the init adapter was loaded into"
                super().__init__(*a, model=pm, peft_config=None, **kw)
            else:
                super().__init__(*a, model=model, peft_config=peft_config, **kw)
                from peft import set_peft_model_state_dict
                from peft import PeftModel
                m = self.model
                assert isinstance(m, PeftModel), f"load_state mode expects the trainer's model to be a PeftModel, got {type(m).__name__}"
                sd, fsum = file_checksum(adapter_dir)
                res = set_peft_model_state_dict(m, sd)
                missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
                assert not missing, f"adapter keys missing after load: {missing[:3]}"
                live = lora_b_checksum((k, p) for k, p in m.named_parameters() if "lora_B" in k)
                _verify_loaded(fsum, live); state["live_checksum"] = live
                print(f"[fs] init_adapter {adapter_dir} mode=load_state lora_B={live}", flush=True)

    S.configure_adapter_training = configure_adapter_training
    S.OfflineGRPOTrainer = InitAdapterTrainer
    return state


def _verify_loaded(fsum, live):
    assert fsum["n_lora_B"] == live["n_lora_B"] and fsum["n_lora_B"] > 0, f"lora_B tensor count file {fsum['n_lora_B']} != live {live['n_lora_B']}"
    assert fsum["abs_sum"] > 0, "init adapter lora_B is all zeros: this is a fresh adapter, not a trained checkpoint"
    rel = abs(fsum["abs_sum"] - live["abs_sum"]) / fsum["abs_sum"]
    assert rel < 1e-2, f"live lora_B abs-sum {live['abs_sum']} differs from the file's {fsum['abs_sum']} (rel {rel:.2e})"


# ---------------------------------------------------------------- gate + entry
def install_gate_and_recorder():
    import grpo_callbacks as C
    import sft_health_gate as G
    gate = G.load_gate_config(os.environ.get("HALO_SFT_HEALTH_GATE") or None)
    print(f"fs_offline_grpo: health_gate={gate}", flush=True); G.install(gate)
    stop = float(os.environ.get("PIVOT_GRPO_STOP_TS", "0") or 0) or None
    C.install(os.environ.get("PIVOT_GRPO_OUT", "/tmp/grpo_out"), stop)


def run(argv, *, model_loader=None, gate=True):
    """Run Halo's offline-GRPO main() with the patches. model_loader replaces load_model_and_tokenizer (same signature)."""
    cfg, rest, init_argv = split_argv(argv)
    root = repo_root(); os.chdir(root)
    clean, popped = strip_config(cfg)
    init = resolve_init_adapter(init_argv, popped)
    import yaml
    _cy = yaml.safe_load(Path(clean).read_text()) or {}
    assert _cy.get("generate_eval_examples") is False, "set generate_eval_examples: false (offline.py would chat-template the str prompt for its generation dataset and crash)"
    assert int(_cy.get("dataset_num_proc") or 1) == 1, "dataset_num_proc must be 1: the monkeypatches do not cross processes"
    for d in _cy.get("dataset") or []:
        if Path(d).is_file():
            print(f"fs_offline_grpo: dataset {d} pre-rendered rows={check_prerendered_dataset(d)}", flush=True)
    S = load_offline_script(root)
    print(f"fs_offline_grpo: patches {install_patches(S)} init_adapter={init}", flush=True)
    if model_loader is not None:
        S.load_model_and_tokenizer = model_loader
    if init:
        install_init_adapter(S, init)
    if gate:
        install_gate_and_recorder()
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    sys.argv = [str(root / "scripts/training/grpo/offline.py"), str(clean), *rest]
    S.with_distributed_teardown(S.main)()
    return 0


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))

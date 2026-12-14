#!/usr/bin/env python3
"""$0, no weights, no GPU: check a trained LoRA adapter's tensor keys and shapes against the REAL Inkling-2-Mini module names, built on the meta device from the
model config with Halo's own class resolution (halo.model_loading.model_preparation.resolve_auto_model_class, text_only=False: the class Halo trains with).
Checks: (1) the adapter's target_modules regex (PEFT re.fullmatch) selects exactly the modules the file has tensors for; (2) every file key maps to a real module
and lora_A [r, in] / lora_B [out, r] shapes equal the module's in/out features; (3) PEFT itself: get_peft_model(meta model, the adapter's LoraConfig) then
set_peft_model_state_dict(file tensors) reports no unexpected and no missing lora keys. Usage: adapter_keycheck.py ADAPTER_DIR CONFIG_DIR_OR_MODEL_ID [--out json]"""
import json, re, sys
from pathlib import Path


def check(adapter_dir, config_src, revision=None):
    import torch
    from transformers import AutoConfig
    from safetensors import safe_open
    from halo.model_loading.model_preparation import resolve_auto_model_class
    ad = Path(adapter_dir); ac = json.loads((ad / "adapter_config.json").read_text())
    with safe_open(str(ad / "adapter_model.safetensors"), "pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    cfg = AutoConfig.from_pretrained(config_src, revision=revision, trust_remote_code=True)
    cls = resolve_auto_model_class(cfg, text_only=False)
    with torch.device("meta"):
        model = cls.from_config(cfg, trust_remote_code=True)
    mods = dict(model.named_modules())
    tm = ac["target_modules"]
    sel = sorted(n for n in mods if (re.fullmatch(tm, n) if isinstance(tm, str) else any(n == t or n.endswith("." + t) for t in tm)))
    pref = "base_model.model."
    file_mods = sorted({k[len(pref):].rsplit(".lora_", 1)[0] for k in shapes if ".lora_" in k})
    rep = {"model_class": type(model).__name__, "auto_class": cls.__name__, "n_modules": len(mods), "n_selected_by_regex": len(sel), "n_file_modules": len(file_mods),
           "n_file_tensors": len(shapes), "r": ac.get("r"), "alpha": ac.get("lora_alpha"), "selected_minus_file": [m for m in sel if m not in set(file_mods)][:10],
           "file_minus_selected": [m for m in file_mods if m not in set(sel)][:10], "file_modules_not_in_model": [m for m in file_mods if m not in mods][:10], "shape_mismatch": []}
    r = ac["r"]
    for k, s in shapes.items():
        if not k.startswith(pref) or ".lora_" not in k:
            rep["shape_mismatch"].append((k, "unexpected key form")); continue
        m = mods.get(k[len(pref):].rsplit(".lora_", 1)[0])
        if m is None: continue
        inf, outf = getattr(m, "in_features", None), getattr(m, "out_features", None)
        want = (r, inf) if ".lora_A." in k else (outf, r)
        if s != want: rep["shape_mismatch"].append((k, s, want))
    rep["shape_mismatch"] = rep["shape_mismatch"][:10]
    try:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from safetensors.torch import load_file
        keep = ("r", "lora_alpha", "lora_dropout", "target_modules", "bias", "use_rslora", "use_dora", "fan_in_fan_out", "modules_to_save", "rank_pattern", "alpha_pattern", "layers_to_transform", "layers_pattern")
        lc = LoraConfig(**{k: v for k, v in ac.items() if k in keep})
        pm = get_peft_model(model, lc)
        sd = load_file(str(ad / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(pm, sd, low_cpu_mem_usage=True)
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        missing_lora = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
        rep["peft_load"] = {"unexpected_keys": len(unexpected), "unexpected_head": unexpected[:5], "missing_lora_keys": len(missing_lora), "missing_head": missing_lora[:5],
                            "lora_params_in_peft_model": sum(1 for n, _ in pm.named_parameters() if "lora_" in n)}
        rep["peft_load"]["ok"] = not unexpected and not missing_lora and rep["peft_load"]["lora_params_in_peft_model"] == len(shapes)
    except Exception as e:  # noqa: BLE001
        rep["peft_load"] = {"ok": False, "error": repr(e)[:400]}
    rep["ok"] = bool(sel and sel == file_mods and not rep["file_modules_not_in_model"] and not rep["shape_mismatch"] and rep["peft_load"].get("ok"))
    return rep


if __name__ == "__main__":
    a = sys.argv[1:]; out = None
    if "--out" in a: i = a.index("--out"); out = a[i + 1]; a = a[:i] + a[i + 2:]
    rep = check(a[0], a[1])
    print(json.dumps(rep, indent=1))
    if out: Path(out).write_text(json.dumps(rep, indent=1))
    sys.exit(0 if rep["ok"] else 1)

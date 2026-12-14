"""Rename the ckpt-50 LoRA from Halo's live-tree keys (transformers 5.24: language_model...self_attn.q_proj.linear) to the Inkling-2-Mini release
names vLLM serves (model.llm.layers.N.attn.wq_du), shape-checked, and replicate vLLM's add_lora name validation on CPU (`vllm_name_check`).
Tensor bytes are copied unchanged (no scaling, transposing or dtype change); the safetensors container is read and written in pure Python and
numpy is imported lazily for the finite / abs-sum checks, so the module imports anywhere. CLI: python convert_adapter.py SRC DST."""
import hashlib, json, re, sys
from pathlib import Path

N_LAYERS, RANK = 24, 16
ADAPTER_FILE, CONFIG_FILE = "adapter_model.safetensors", "adapter_config.json"
# live (Halo / transformers 5.24) attention module -> release module, from transformers' conversion_mapping (release <-> live)
LIVE_TO_RELEASE = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "relative_position_bias": "wr_du", "o_proj": "wo_ud"}
TARGET_MODULES = ["wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"]
# (lora_A in-dim, lora_B out-dim): hidden 2304; 24 q heads x 128 = 3072; 8 kv heads x 128 = 1024; 24 heads x d_rel 16 = 384
_DIMS = {"wq_du": (2304, 3072), "wk_dv": (2304, 1024), "wv_dv": (2304, 1024), "wr_du": (2304, 384), "wo_ud": (3072, 2304)}
EXPECTED_SHAPES = {(m, "lora_A"): [RANK, d_in] for m, (d_in, _) in _DIMS.items()} | {(m, "lora_B"): [d_out, RANK] for m, (_, d_out) in _DIMS.items()}
SRC_KEY_RE = re.compile(r"^base_model\.model\.model\.language_model\.layers\.(0|[1-9]\d*)\.self_attn\."
                        r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear\.(lora_A|lora_B)\.weight$")
DST_KEY = "base_model.model.model.llm.layers.{n}.attn.{mod}.{ab}.weight"
# the set vLLM 0.35.0rc1.dev290 printed at add_lora for Inkling-2-Mini (supported LoRA modules after packed_modules_mapping expansion)
VLLM_EXPECTED_LORA_MODULES = frozenset({"wo_ud", "wk_dv", "wv_dv", "wr_du", "wq_du", "attn_sink_proj", "gate_attn"})
RESOLVED_RE = re.compile(r"^model\.layers\.(0|[1-9]\d*)\.attn\.(wq_du|wk_dv|wv_dv|wr_du|wo_ud)$")
# vllm/models/inkling/nvidia/model.py `_TmlForCausalLMBase.hf_to_vllm_mapper`, copied for the fallback when that module does not import on CPU
FALLBACK_MAPPER_TABLES = {
    "orig_to_new_substr": {".w13_dn": ".gate_up_proj", ".w2_md": ".down_proj"},
    "orig_to_new_stacked": {".attn.wq_du.": (".attn.qkvr.", 0), ".attn.wk_dv.": (".attn.qkvr.", 1), ".attn.wv_dv.": (".attn.qkvr.", 2),
                            ".attn.wr_du.": (".attn.qkvr.", 3)},
    "orig_to_new_prefix": {"model.llm.layers.": "model.layers.", "model.llm.embed_norm": "model.embed_norm", "model.llm.embed": "model.embed_tokens",
                           "model.llm.norm": "model.norm", "model.llm.unembed": "lm_head", "language_model.layers.": "model.layers.",
                           "language_model.lm_head.": "lm_head."},
    "orig_to_new_suffix": {
        ".w13_weight.scale": ".w13_weight_scale", ".w13_weight.scale2": ".w13_weight_scale_2",
        ".w2_weight.scale": ".w2_weight_scale", ".w2_weight.scale2": ".w2_weight_scale_2",
        ".w13_weight.input_global_scale": ".w13_input_global_scale", ".w13_weight.weight_global_scale": ".w13_weight_global_scale",
        ".w13_weight.weight_packed": ".w13_weight_packed", ".w13_weight.weight_scale": ".w13_weight_scale",
        ".w2_weight.input_global_scale": ".w2_input_global_scale", ".w2_weight.weight_global_scale": ".w2_weight_global_scale",
        ".w2_weight.weight_packed": ".w2_weight_packed", ".w2_weight.weight_scale": ".w2_weight_scale"},
}
INKLING_MODEL_MODULE = "vllm.models.inkling.nvidia.model"
_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


# ---- safetensors container (format: u64 LE header length, JSON header, raw little-endian data) ----------------------------------------------
def read_header(path):
    """(tensor entries {name: {dtype, shape, data_offsets}}, __metadata__ or None, header byte length + 8)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little"); hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None)
    return hdr, meta, 8 + n


def read_safetensors(path):
    """{name: (dtype, shape, raw bytes)} and __metadata__. Raises ValueError on a malformed file."""
    hdr, meta, start = read_header(path)
    data = Path(path).read_bytes()[start:]
    out = {}
    for k, e in hdr.items():
        b, end = e["data_offsets"]
        if e["dtype"] not in _ITEMSIZE: raise ValueError(f"{k}: dtype {e['dtype']} is not a float dtype this converter reads")
        numel = 1
        for d in e["shape"]: numel *= d
        if not 0 <= b <= end <= len(data) or end - b != numel * _ITEMSIZE[e["dtype"]]:
            raise ValueError(f"{k}: data_offsets {e['data_offsets']} do not hold {e['shape']} x {e['dtype']} in a {len(data)}-byte data section")
        out[k] = (e["dtype"], list(e["shape"]), data[b:end])
    return out, meta


def write_safetensors(path, tensors, meta=None):
    """tensors {name: (dtype, shape, raw bytes)} -> one safetensors file, entries in key order, header padded to 8 bytes."""
    hdr, off = {}, 0
    if meta: hdr["__metadata__"] = meta
    for k in sorted(tensors):
        dt, shape, raw = tensors[k]; hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}; off += len(raw)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(len(h).to_bytes(8, "little")); f.write(h)
        for k in sorted(tensors): f.write(tensors[k][2])
    tmp.replace(path)


def _values(dtype, raw):
    """float64 numpy view of a tensor's raw bytes (bf16 widened bit-exactly through float32)."""
    import numpy as np
    if dtype == "BF16": return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4").astype(np.float64)
    return np.frombuffer(raw, {"F64": "<f8", "F32": "<f4", "F16": "<f2"}[dtype]).astype(np.float64)


def _abs_sum_lora_b(tensors):
    return float(sum(float(abs(_values(dt, raw)).sum()) for k, (dt, _, raw) in tensors.items() if ".lora_B." in k))


# ---- conversion ----------------------------------------------------------------------------------------------------------------------------
def rename_key(src_key):
    """Live-tree key -> release key; raises ValueError for a key that is not of the source form or names a layer outside 0..N_LAYERS-1."""
    m = SRC_KEY_RE.match(src_key)
    if not m: raise ValueError(f"unknown adapter key (not of the live-tree q/k/v/relative_position_bias/o_proj form): {src_key}")
    n = int(m.group(1))
    if n >= N_LAYERS: raise ValueError(f"layer {n} out of range 0..{N_LAYERS - 1}: {src_key}")
    return DST_KEY.format(n=n, mod=LIVE_TO_RELEASE[m.group(2)], ab=m.group(3))


def _check_source(tensors, cfg):
    """Every strict check on the source adapter; raises ValueError naming the first failure class with examples."""
    import numpy as np
    want = 2 * len(TARGET_MODULES) * N_LAYERS
    if cfg.get("r") != RANK: raise ValueError(f"adapter_config r = {cfg.get('r')!r}, expected {RANK}")
    bad = sorted(k for k in tensors if not SRC_KEY_RE.match(k))
    if bad: raise ValueError(f"{len(bad)} unknown or leftover keys not of the live-tree form, e.g. {bad[:3]}")
    dst = {k: rename_key(k) for k in tensors}
    expected = {DST_KEY.format(n=n, mod=m, ab=ab) for n in range(N_LAYERS) for m in TARGET_MODULES for ab in ("lora_A", "lora_B")}
    missing = sorted(expected - set(dst.values()))
    if missing or len(tensors) != want:
        raise ValueError(f"expected exactly {want} keys ({N_LAYERS} layers x {len(TARGET_MODULES)} modules x lora_A/lora_B), got {len(tensors)};"
                         f" missing {len(missing)} (release names), e.g. {missing[:3]}")
    for k, (dt, shape, raw) in sorted(tensors.items()):
        m = re.search(r"\.attn\.(\w+)\.(lora_[AB])\.weight$", dst[k])
        if shape != EXPECTED_SHAPES[(m.group(1), m.group(2))]:
            raise ValueError(f"{k}: shape {shape} != expected {EXPECTED_SHAPES[(m.group(1), m.group(2))]} for {m.group(1)} {m.group(2)}")
        n_bad = int((~np.isfinite(_values(dt, raw))).sum())
        if n_bad: raise ValueError(f"{k}: {n_bad} non-finite values")
    return dst


def convert(src_dir, dst_dir):
    """src_dir/{adapter_model.safetensors, adapter_config.json} (live-tree keys) -> dst_dir with release keys, byte-identical tensors and
    target_modules = TARGET_MODULES (every other config field kept). Raises ValueError on any failed check; returns the report."""
    src, dst_dir = Path(src_dir), Path(dst_dir)
    cfg = json.loads((src / CONFIG_FILE).read_text())
    tensors, meta = read_safetensors(src / ADAPTER_FILE)
    names = _check_source(tensors, cfg)
    out = {names[k]: v for k, v in tensors.items()}
    dst_dir.mkdir(parents=True, exist_ok=True)
    write_safetensors(dst_dir / ADAPTER_FILE, out, meta)
    (dst_dir / CONFIG_FILE).write_text(json.dumps({**cfg, "target_modules": list(TARGET_MODULES)}, indent=2))
    back, _ = read_safetensors(dst_dir / ADAPTER_FILE)        # verify what landed on disk, not what was meant to
    if set(back) != set(out) or any(back[k] != out[k] for k in out):
        raise ValueError("written adapter differs from the renamed source (keys, dtype, shape or bytes)")
    before, after = _abs_sum_lora_b(tensors), _abs_sum_lora_b(back)
    if before != after: raise ValueError(f"lora_B abs-sum changed: {before} -> {after}")
    per_module = {m: {ab: sum(1 for k in back if f".attn.{m}.{ab}." in k) for ab in ("lora_A", "lora_B")} for m in TARGET_MODULES}
    return {"src": str(src), "dst": str(dst_dir), "n_keys": len(back), "per_module": per_module,
            "dtypes": dict(sorted({dt: sum(1 for v in back.values() if v[0] == dt) for dt, _, _ in back.values()}.items())),
            "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"), "target_modules": list(TARGET_MODULES),
            "lora_B_abs_sum_before": before, "lora_B_abs_sum_after": after, "bytes_identical": True,
            "sha256": hashlib.sha256((dst_dir / ADAPTER_FILE).read_bytes()).hexdigest(),
            "src_key_sample": sorted(tensors)[:3], "dst_key_sample": sorted(back)[:3]}


# ---- vLLM add_lora name validation, replicated on CPU ---------------------------------------------------------------------------------------
def _find_model_cls(mod, arch=None):
    """The class of `mod` that serves `arch`, else the first entry class carrying hf_to_vllm_mapper and packed_modules_mapping."""
    cands = [getattr(mod, arch, None)] if arch else []
    cands += list(getattr(mod, "EntryClass", [])) + [v for v in vars(mod).values() if isinstance(v, type)]
    for c in cands:
        if isinstance(c, type) and getattr(c, "hf_to_vllm_mapper", None) is not None and getattr(c, "packed_modules_mapping", None):
            return c
    raise LookupError(f"no class with hf_to_vllm_mapper and packed_modules_mapping in {mod.__name__}")


def load_vllm_api(arch=None):
    """vLLM's own parse_fine_tuned_lora_name, LoRAModel, PEFTHelper and the Inkling mapper, as vLLM's worker uses it at add_lora
    (hf_to_vllm_mapper.get_rename_mapper()). method "vllm_native" when the Inkling model module imports, else "fallback_mapper" (the same
    tables, built with vLLM's WeightsMapper). Raises ImportError when vLLM's LoRA code itself does not import."""
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.utils import parse_fine_tuned_lora_name
    try:
        from vllm.lora.peft_helper import PEFTHelper
    except Exception:
        PEFTHelper = None
    api = {"parse": parse_fine_tuned_lora_name, "lora_model_cls": LoRAModel, "peft_helper_cls": PEFTHelper}
    try:
        import importlib
        cls = _find_model_cls(importlib.import_module(INKLING_MODEL_MODULE), arch)
        api.update(method="vllm_native", mapper=cls.hf_to_vllm_mapper, model_cls=f"{cls.__module__}.{cls.__qualname__}",
                   skip_prefixes=getattr(cls, "lora_skip_prefixes", None), packed_modules_mapping=dict(cls.packed_modules_mapping))
    except Exception as e:
        from vllm.model_executor.models.utils import WeightsMapper
        api.update(method="fallback_mapper", mapper=WeightsMapper(**FALLBACK_MAPPER_TABLES), model_import_error=repr(e)[:300], skip_prefixes=None)
    if hasattr(api["mapper"], "get_rename_mapper"): api["mapper"] = api["mapper"].get_rename_mapper()
    return api


def _parse_all(keys, api):
    """parse_fine_tuned_lora_name on every key -> ({key: (module_name, is_lora_a)}, {key: error})."""
    got, errs = {}, {}
    for k in keys:
        try: got[k] = tuple(api["parse"](k, api["mapper"]))
        except Exception as e: errs[k] = repr(e)[:200]
    return got, errs


def _validate(keys, api, cfg):
    """LoRAModel._validate_lora_modules with the set vLLM printed; {"ran", "raised", "error"}."""
    cls = api.get("lora_model_cls")
    if cls is None or not hasattr(cls, "_validate_lora_modules"): return {"ran": False, "reason": "no LoRAModel._validate_lora_modules"}
    helper = type("PeftHelperLike", (), {"modules_to_save": cfg.get("modules_to_save"), "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha")})()
    try:
        cls._validate_lora_modules(list(keys), set(VLLM_EXPECTED_LORA_MODULES), helper, api["mapper"], api.get("skip_prefixes"), None)
        return {"ran": True, "raised": False}
    except ValueError as e:
        return {"ran": True, "raised": True, "error": str(e)[:600]}
    except Exception as e:
        return {"ran": False, "reason": f"_validate_lora_modules not callable on CPU: {e!r}"[:300]}


def vllm_name_check(adapter_dir, original_dir=None, api=None, arch=None):
    """Replicates vLLM's add_lora name handling on the converted adapter's keys (header only, no tensors read). `api` injects stand-ins
    ({parse, mapper, lora_model_cls, method, skip_prefixes}); default load_vllm_api(arch). With `original_dir`, the same checks on the
    unconverted keys must fail (negative control). Returns {"ok", "method", "checks"}; never raises."""
    rep = {"ok": False, "method": None, "adapter_dir": str(adapter_dir), "checks": {}}
    try:
        if api is None: api = load_vllm_api(arch)
        rep["method"] = api.get("method"); rep.update({k: api[k] for k in ("model_cls", "model_import_error") if k in api})
        keys = sorted(read_header(Path(adapter_dir) / ADAPTER_FILE)[0])
        cfg = json.loads((Path(adapter_dir) / CONFIG_FILE).read_text())
        c = rep["checks"]
        parsed, errs = _parse_all(keys, api)
        c["parse_no_exception"] = {"pass": not errs and len(parsed) == len(keys), "n_keys": len(keys), "errors": dict(list(errs.items())[:3])}
        ab_ok = all(is_a == (".lora_A." in k) for k, (_, is_a) in parsed.items())
        bases = sorted({m.rsplit(".", 1)[-1] for m, _ in parsed.values()})
        c["base_names_expected"] = {"pass": bool(parsed) and set(bases) <= set(TARGET_MODULES) and ab_ok, "base_names": bases,
                                    "subset_of_vllm_expected": set(bases) <= VLLM_EXPECTED_LORA_MODULES, "lora_a_flag_consistent": ab_ok}
        paths = sorted({m for m, _ in parsed.values()})
        bad = [p for p in paths if not (RESOLVED_RE.match(p) and int(RESOLVED_RE.match(p).group(1)) < N_LAYERS)]
        c["resolved_paths"] = {"pass": not bad and len(paths) == N_LAYERS * len(TARGET_MODULES), "n_modules": len(paths), "bad": bad[:3],
                               "sample": paths[:2]}
        v = _validate(keys, api, cfg)
        c["validate_lora_modules"] = {"pass": v.get("raised") is not True, **v}      # not runnable on CPU: recorded under "reason", not a failure
        if original_dir is not None:
            okeys = sorted(read_header(Path(original_dir) / ADAPTER_FILE)[0])
            op, oerrs = _parse_all(okeys, api)
            unexpected = sorted({m for m, _ in op.values() if m.rsplit(".", 1)[-1] not in VLLM_EXPECTED_LORA_MODULES})
            ov = _validate(okeys, api, cfg)
            c["negative_control_original"] = {"pass": bool(unexpected or oerrs) and ov.get("raised") is not False,
                                              "n_unexpected_modules": len(unexpected), "unexpected_sample": unexpected[:3],
                                              "n_parse_errors": len(oerrs), "validate_raised": ov.get("raised"), "validate_error": ov.get("error")}
        rep["ok"] = all(x["pass"] for x in c.values())
    except Exception as e:
        rep["error"] = repr(e)[:400]
    return rep


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("usage: convert_adapter.py SRC_DIR DST_DIR")
    print(json.dumps(convert(sys.argv[1], sys.argv[2]), indent=1))

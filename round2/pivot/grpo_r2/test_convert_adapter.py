"""CPU tests for convert_adapter.py (live-tree -> release key rename, strict checks, vLLM name-validation replica) and its wiring into
modal_r2_sample._body / r2_sample_stage. No vLLM, torch or network: vLLM's parse_fine_tuned_lora_name and LoRAModel._validate_lora_modules are
exec'd from the copies in vllm_ref/ with their annotations stripped; WeightsMapper is a stand-in."""
import ast, hashlib, json, subprocess, sys, time, types
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import convert_adapter as CA
import r2_sample_stage as R

LIVE = {"q_proj": ("wq_du", 2304, 3072), "k_proj": ("wk_dv", 2304, 1024), "v_proj": ("wv_dv", 2304, 1024),
        "relative_position_bias": ("wr_du", 2304, 384), "o_proj": ("wo_ud", 3072, 2304)}       # written out here, independent of CA's tables
SRC_FMT = "base_model.model.model.language_model.layers.{n}.self_attn.{m}.linear.{ab}.weight"
DST_FMT = "base_model.model.model.llm.layers.{n}.attn.{m}.{ab}.weight"
CFG = {"r": 16, "lora_alpha": 32, "peft_type": "LORA", "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini", "task_type": "CAUSAL_LM",
       "lora_dropout": 0.0, "target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "relative_position_bias.linear", "o_proj.linear"]}


def _write_st(path, arrays, dtypes=None, meta=None):
    """Independent safetensors writer: {name: float32 array}; dtypes {name: "F32"|"BF16"} (bf16 = top 16 bits of the float32)."""
    hdr, blobs, off = ({"__metadata__": meta} if meta else {}), [], 0
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k], dtype="<f4"); dt = (dtypes or {}).get(k, "F32")
        raw = (a.view("<u4") >> 16).astype("<u2").tobytes() if dt == "BF16" else a.tobytes()
        hdr[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}; blobs.append(raw); off += len(raw)
    h = json.dumps(hdr).encode()
    Path(path).write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def _src_arrays(seed=0):
    rng = np.random.default_rng(seed); out = {}
    for n in range(24):
        for m, (_, d_in, d_out) in LIVE.items():
            out[SRC_FMT.format(n=n, m=m, ab="lora_A")] = rng.standard_normal((16, d_in), dtype=np.float32)
            out[SRC_FMT.format(n=n, m=m, ab="lora_B")] = rng.standard_normal((d_out, 16), dtype=np.float32) * 1e-3
    return out


def _make_adapter(d, arrays, cfg=CFG, dtypes=None):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    _write_st(d / "adapter_model.safetensors", arrays, dtypes, meta={"format": "pt"}); (d / "adapter_config.json").write_text(json.dumps(cfg))
    return d


def _raw_tensors(path):
    b = Path(path).read_bytes(); n = int.from_bytes(b[:8], "little"); hdr = json.loads(b[8:8 + n]); hdr.pop("__metadata__", None)
    return {k: (e["dtype"], e["shape"], b[8 + n + e["data_offsets"][0]: 8 + n + e["data_offsets"][1]]) for k, e in hdr.items()}


@pytest.fixture(scope="module")
def arrays():
    return _src_arrays()


@pytest.fixture(scope="module")
def src(tmp_path_factory, arrays):
    return _make_adapter(tmp_path_factory.mktemp("ckpt50"), arrays)


@pytest.fixture(scope="module")
def converted(tmp_path_factory, src):
    dst = tmp_path_factory.mktemp("release") / "out"
    return dst, CA.convert(src, dst)


# ---- conversion -----------------------------------------------------------------------------------------------------------------------------
def test_convert_round_trip(src, converted, arrays):
    dst, rep = converted
    want = {DST_FMT.format(n=n, m=rel, ab=ab) for n in range(24) for rel, _, _ in LIVE.values() for ab in ("lora_A", "lora_B")}
    s, d = _raw_tensors(src / "adapter_model.safetensors"), _raw_tensors(dst / "adapter_model.safetensors")
    assert set(d) == want and len(d) == 240
    for n in range(24):
        for m, (rel, _, _) in LIVE.items():
            for ab in ("lora_A", "lora_B"):
                assert d[DST_FMT.format(n=n, m=rel, ab=ab)] == s[SRC_FMT.format(n=n, m=m, ab=ab)]        # dtype, shape and bytes
    assert d[DST_FMT.format(n=7, m="wr_du", ab="lora_B")][1] == [384, 16] and d[DST_FMT.format(n=7, m="wo_ud", ab="lora_A")][1] == [16, 3072]
    cfg = json.loads((dst / "adapter_config.json").read_text())
    assert cfg == {**CFG, "target_modules": ["wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud"]}
    expect_sum = sum(float(np.abs(a.astype(np.float64)).sum()) for k, a in arrays.items() if ".lora_B." in k)
    assert rep["lora_B_abs_sum_before"] == rep["lora_B_abs_sum_after"] == pytest.approx(expect_sum, rel=1e-12)
    assert rep["n_keys"] == 240 and rep["per_module"] == {m: {"lora_A": 24, "lora_B": 24} for m in ("wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud")}
    assert rep["sha256"] == hashlib.sha256((dst / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert rep["dtypes"] == {"F32": 240} and rep["r"] == 16 and rep["lora_alpha"] == 32
    assert all("language_model" in k for k in rep["src_key_sample"]) and all(".attn." in k and "model.llm." in k for k in rep["dst_key_sample"])


def test_convert_keeps_bf16_bytes(tmp_path, arrays):
    s = _make_adapter(tmp_path / "s", arrays, dtypes={k: "BF16" for k in arrays})
    rep = CA.convert(s, tmp_path / "d")
    assert rep["dtypes"] == {"BF16": 240}
    a, b = _raw_tensors(s / "adapter_model.safetensors"), _raw_tensors(tmp_path / "d" / "adapter_model.safetensors")
    k = SRC_FMT.format(n=3, m="v_proj", ab="lora_B")
    assert b[DST_FMT.format(n=3, m="wv_dv", ab="lora_B")] == a[k] and a[k][0] == "BF16"


def test_cli_prints_report(src, tmp_path):
    out = subprocess.run([sys.executable, str(HERE / "convert_adapter.py"), str(src), str(tmp_path / "d")], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rep = json.loads(out.stdout)
    assert rep["n_keys"] == 240 and rep["lora_B_abs_sum_before"] == rep["lora_B_abs_sum_after"]


def _corrupt(kind, a):
    a = dict(a); k0 = SRC_FMT.format(n=5, m="k_proj", ab="lora_A")
    if kind == "missing": del a[k0]
    elif kind == "extra": a["base_model.model.model.language_model.layers.5.mlp.gate_proj.linear.lora_A.weight"] = np.zeros((16, 2304), np.float32)
    elif kind == "layer_out_of_range": a[SRC_FMT.format(n=24, m="q_proj", ab="lora_A")] = np.zeros((16, 2304), np.float32)
    elif kind == "replaced_by_layer_24":
        del a[k0]; a[SRC_FMT.format(n=24, m="k_proj", ab="lora_A")] = np.zeros((16, 2304), np.float32)
    elif kind == "leftover_release_key":
        del a[k0]; a[DST_FMT.format(n=5, m="wk_dv", ab="lora_A")] = np.zeros((16, 2304), np.float32)
    elif kind == "wrong_shape": a[SRC_FMT.format(n=9, m="o_proj", ab="lora_A")] = np.zeros((16, 2304), np.float32)
    elif kind == "wrong_rank": a[SRC_FMT.format(n=9, m="q_proj", ab="lora_B")] = np.zeros((3072, 8), np.float32)
    elif kind == "nan": a[k0] = a[k0].copy(); a[k0][3, 7] = np.nan
    elif kind == "inf": a[k0] = a[k0].copy(); a[k0][0, 0] = -np.inf
    return a


@pytest.mark.parametrize("kind, match", [
    ("missing", "expected exactly 240 keys"), ("extra", "unknown or leftover keys"), ("layer_out_of_range", "out of range"),
    ("replaced_by_layer_24", "out of range"), ("leftover_release_key", "unknown or leftover keys"), ("wrong_shape", r"shape \[16, 2304\] != expected \[16, 3072\]"),
    ("wrong_rank", r"shape \[3072, 8\] != expected \[3072, 16\]"), ("nan", "1 non-finite"), ("inf", "1 non-finite")])
def test_strict_checks_raise(tmp_path, arrays, kind, match):
    s = _make_adapter(tmp_path / "s", _corrupt(kind, arrays))
    with pytest.raises(ValueError, match=match):
        CA.convert(s, tmp_path / "d")
    assert not (tmp_path / "d" / "adapter_model.safetensors").exists()


def test_config_rank_checked(tmp_path, arrays):
    s = _make_adapter(tmp_path / "s", arrays, cfg={**CFG, "r": 8})
    with pytest.raises(ValueError, match="r = 8"):
        CA.convert(s, tmp_path / "d")


def test_expected_shapes_table():
    assert CA.EXPECTED_SHAPES == {**{(rel, "lora_A"): [16, d_in] for rel, d_in, _ in LIVE.values()},
                                  **{(rel, "lora_B"): [d_out, 16] for rel, _, d_out in LIVE.values()}}
    shapes = json.loads((HERE / "vllm_ref" / "shapes_layer0.json").read_text())
    for k, shp in shapes["adapter_layer0"].items():                                         # the real ckpt-50 layer-0 shapes
        m = CA.SRC_KEY_RE.match(k); assert m, k
        assert CA.EXPECTED_SHAPES[(LIVE[m.group(2)][0], m.group(3))] == shp
        base = shapes["base_layer0_attn"][f"model.llm.layers.0.attn.{LIVE[m.group(2)][0]}.weight"]   # B @ A has the base weight's shape
        assert [CA.EXPECTED_SHAPES[(LIVE[m.group(2)][0], "lora_B")][0], CA.EXPECTED_SHAPES[(LIVE[m.group(2)][0], "lora_A")][1]] == base


# ---- vLLM name check with vLLM's own functions (from vllm_ref/) and a WeightsMapper stand-in --------------------------------------------------
def _vllm_fn_source(fname, names, cls=None):
    tree = ast.parse((HERE / "vllm_ref" / fname).read_text())
    body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else tree.body
    out = []
    for n in body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            for a in n.args.args + n.args.kwonlyargs: a.annotation = None
            n.returns = None
            out.append(ast.unparse(n))
    assert len(out) == len(names), names
    return out


class StandInMapper:
    """vLLM WeightsMapper._map_name semantics (substr, then prefix, then suffix; a None target deletes); get_rename_mapper drops stacking."""
    def __init__(self, orig_to_new_substr=None, orig_to_new_prefix=None, orig_to_new_suffix=None, orig_to_new_stacked=None, stack_in_map_name=False):
        self.substr, self.prefix, self.suffix = orig_to_new_substr or {}, orig_to_new_prefix or {}, orig_to_new_suffix or {}
        self.stacked, self.stack_in_map_name = orig_to_new_stacked or {}, stack_in_map_name

    def get_rename_mapper(self):
        return StandInMapper(self.substr, self.prefix, self.suffix, self.stacked if self.stack_in_map_name else None, self.stack_in_map_name)

    def _map_name(self, key):
        for s, new in self.substr.items():
            if s in key:
                if new is None: return None
                key = key.replace(s, new, 1)
        for s, (new, _) in self.stacked.items():
            if s in key: key = key.replace(s, new, 1)
        for p, new in self.prefix.items():
            if key.startswith(p):
                if new is None: return None
                key = key.replace(p, new, 1)
        for s, new in self.suffix.items():
            if key.endswith(s):
                if new is None: return None
                key = new.join(key.rsplit(s, 1))
        return key


def _standin_api(stack_in_map_name=False):
    ns = {}
    for src in _vllm_fn_source("lora__utils.py", ["parse_fine_tuned_lora_name", "is_base_embedding_weights"]): exec(src, ns)
    meth = _vllm_fn_source("lora__lora_model.py", ["_should_skip_module", "_validate_lora_modules"], cls="LoRAModel")
    exec("class LoRAModel:\n" + "\n".join("    " + line for src in meth for line in src.splitlines()), ns)
    mapper = StandInMapper(**CA.FALLBACK_MAPPER_TABLES, stack_in_map_name=stack_in_map_name).get_rename_mapper()
    return {"parse": ns["parse_fine_tuned_lora_name"], "mapper": mapper, "lora_model_cls": ns["LoRAModel"], "method": "test_standin", "skip_prefixes": None}


def test_fallback_tables_match_vllm_ref():
    src = (HERE / "vllm_ref" / "models__inkling__nvidia__model.py").read_text()
    call = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "_TmlForCausalLMBase")
    mapper = next(s.value for s in call.body if isinstance(s, ast.Assign) and s.targets[0].id == "hf_to_vllm_mapper")
    assert {k.arg: ast.literal_eval(k.value) for k in mapper.keywords} == CA.FALLBACK_MAPPER_TABLES
    packed = next(s.value for s in call.body if isinstance(s, ast.Assign) and s.targets[0].id == "packed_modules_mapping")
    assert set(ast.literal_eval(packed)["qkvr"]) | {"wo_ud"} == set(CA.TARGET_MODULES) <= CA.VLLM_EXPECTED_LORA_MODULES


def test_vllm_name_check_passes_on_converted_and_negative_control_fails(src, converted):
    dst, _ = converted
    r = CA.vllm_name_check(dst, original_dir=src, api=_standin_api())
    assert r["ok"], r
    c = r["checks"]
    assert r["method"] == "test_standin" and c["parse_no_exception"]["n_keys"] == 240
    assert c["base_names_expected"]["base_names"] == ["wk_dv", "wo_ud", "wq_du", "wr_du", "wv_dv"]
    assert c["resolved_paths"]["n_modules"] == 120 and c["resolved_paths"]["sample"][0] == "model.layers.0.attn.wk_dv"
    assert c["validate_lora_modules"] == {"pass": True, "ran": True, "raised": False}
    neg = c["negative_control_original"]
    # vLLM's own error names this exact module for the unconverted ckpt-50
    assert neg["pass"] and neg["validate_raised"] is True and "model.language_model.layers.0.self_attn.k_proj.linear" in neg["unexpected_sample"]
    assert "expected target modules in" in neg["validate_error"] and neg["n_unexpected_modules"] == 120


def test_vllm_name_check_fails_on_unconverted_adapter(src):
    r = CA.vllm_name_check(src, api=_standin_api())
    assert r["ok"] is False
    assert r["checks"]["base_names_expected"]["base_names"] == ["linear"] and r["checks"]["validate_lora_modules"]["raised"] is True


def test_vllm_name_check_flags_stacking_in_map_name(src, converted):
    r = CA.vllm_name_check(converted[0], original_dir=src, api=_standin_api(stack_in_map_name=True))
    assert r["ok"] is False and "qkvr" in r["checks"]["base_names_expected"]["base_names"]
    assert r["checks"]["validate_lora_modules"]["raised"] is True


def test_vllm_name_check_negative_control_must_fail(converted):
    r = CA.vllm_name_check(converted[0], original_dir=converted[0], api=_standin_api())          # "original" already converted: control passes
    assert r["ok"] is False and r["checks"]["negative_control_original"]["pass"] is False


def test_vllm_name_check_never_raises(tmp_path, converted, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    r = CA.vllm_name_check(converted[0])
    assert r["ok"] is False and "vllm" in r["error"]
    r = CA.vllm_name_check(tmp_path / "missing", api=_standin_api())
    assert r["ok"] is False and "error" in r


def test_validate_not_runnable_is_reported_not_failed(converted):
    api = {**_standin_api(), "lora_model_cls": None}
    r = CA.vllm_name_check(converted[0], api=api)
    assert r["ok"] and r["checks"]["validate_lora_modules"]["ran"] is False and "reason" in r["checks"]["validate_lora_modules"]


def _fake_vllm(monkeypatch, model_module):
    api = _standin_api()
    mods = {"vllm": types.ModuleType("vllm"), "vllm.lora": types.ModuleType("vllm.lora"), "vllm.lora.utils": types.ModuleType("vllm.lora.utils"),
            "vllm.lora.lora_model": types.ModuleType("vllm.lora.lora_model"), "vllm.lora.peft_helper": None,
            "vllm.model_executor.models.utils": types.ModuleType("vllm.model_executor.models.utils")}
    mods["vllm.lora.utils"].parse_fine_tuned_lora_name = api["parse"]
    mods["vllm.lora.lora_model"].LoRAModel = api["lora_model_cls"]
    mods["vllm.model_executor.models.utils"].WeightsMapper = StandInMapper
    mods[CA.INKLING_MODEL_MODULE] = model_module
    for k, v in mods.items(): monkeypatch.setitem(sys.modules, k, v)


def test_load_vllm_api_native_and_fallback(monkeypatch, converted, src):
    mod = types.ModuleType(CA.INKLING_MODEL_MODULE)

    class _TmlForCausalLMBase:
        hf_to_vllm_mapper = StandInMapper(**CA.FALLBACK_MAPPER_TABLES)
        packed_modules_mapping = {"qkvr": ["wq_du", "wk_dv", "wv_dv", "wr_du"]}

    class InklingForConditionalGeneration(_TmlForCausalLMBase): pass
    mod.InklingForConditionalGeneration, mod.EntryClass = InklingForConditionalGeneration, [InklingForConditionalGeneration]
    _fake_vllm(monkeypatch, mod)
    api = CA.load_vllm_api("InklingForConditionalGeneration")
    assert api["method"] == "vllm_native" and api["model_cls"].endswith("InklingForConditionalGeneration") and api["mapper"].stacked == {}
    assert CA.vllm_name_check(converted[0], original_dir=src, arch="InklingForConditionalGeneration")["ok"] is True

    _fake_vllm(monkeypatch, None)                                                             # the model module does not import (no CUDA)
    api = CA.load_vllm_api()
    assert api["method"] == "fallback_mapper" and "model_import_error" in api
    r = CA.vllm_name_check(converted[0], original_dir=src)
    assert r["ok"] is True and r["method"] == "fallback_mapper"


# ---- wiring: run_smoke / run_sample serve lora_path; _body converts first ---------------------------------------------------------------------
class _Dead:
    def poll(self): return 1
    def terminate(self): pass


def test_stage_threads_lora_path_and_report(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(R, "launch_vllm_lora", lambda p, enforce_eager, lora_path=R.CKPT50: (seen.append((enforce_eager, lora_path)), (_Dead(), open(p, "w")))[1])
    conv = {"ok": True, "n_keys": 240}
    r = R.run_smoke(time.time(), 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path / "sm"), exit_fn=lambda c: None, lora_path="/tmp/x", adapter_conversion=conv)
    assert r["verdict"] == "STOP_server_not_ready"
    saved = json.loads((tmp_path / "sm" / "smoke_result.json").read_text())
    assert saved["adapter_conversion"] == conv and saved["lora_path"] == "/tmp/x"
    r = R.run_sample(time.time(), 600, 588, None, R.twin_items(2), 2, str(tmp_path / "sa"), exit_fn=lambda c: None, p0_s=5, lora_path="/tmp/x",
                     adapter_conversion=conv)
    assert r["verdict"] == "STOP_server_not_ready" and json.loads((tmp_path / "sa" / "result.json").read_text())["adapter_conversion"] == conv
    assert seen == [(True, "/tmp/x"), (False, "/tmp/x")]
    assert R.vllm_lora_cmd(lora_path="/tmp/x")[-1] == "ckpt50=/tmp/x"


class _Vol:
    def __init__(self): self.n = 0
    def commit(self): self.n += 1


@pytest.fixture
def M(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.delitem(sys.modules, "modal_r2_sample", raising=False)
    import modal_r2_sample as mod
    monkeypatch.setattr(mod, "volume", _Vol()); monkeypatch.setattr(mod, "OUT_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(mod, "ADAPTER_RELEASE_C", str(tmp_path / "release")); monkeypatch.setattr(mod, "HF_REF_C", str(HERE / "out" / "hf_ref.json"))
    monkeypatch.setattr(mod, "PATHS", [])
    return mod


def _record(monkeypatch, events):
    real = CA.convert
    monkeypatch.setattr(CA, "convert", lambda s, d: (events.append(("convert", str(s))), real(s, d))[1])
    monkeypatch.setattr(R, "launch_vllm_lora", lambda *a, **k: events.append(("launch_vllm_lora",)) or (_ for _ in ()).throw(AssertionError("no server")))

    def fake_run(name):
        def run(*a, **kw):
            events.append((name, kw["lora_path"], Path(kw["lora_path"], "adapter_model.safetensors").is_file(), kw["adapter_conversion"]["ok"],
                           kw.get("merged_path")))
            return {"kind": name, "verdict": "DONE", "ok": True, "adapter_conversion": kw["adapter_conversion"]}   # as the real bodies record it
        return run
    monkeypatch.setattr(R, "run_smoke", fake_run("run_smoke")); monkeypatch.setattr(R, "run_sample", fake_run("run_sample"))
    monkeypatch.setattr(R, "read_seeds", lambda p: events.append(("read_seeds",)) or [{"seed": 1, "stratum": "L3-full"}])
    monkeypatch.setattr(R, "build_seed_items", lambda s: [{"id": "x"}])


@pytest.mark.parametrize("kind", ["smoke", "sample"])
@pytest.mark.parametrize("merged", [False, True])
def test_body_converts_before_serving(M, monkeypatch, src, tmp_path, kind, merged):
    monkeypatch.setattr(M, "MERGED_MODE", merged)
    if merged:                                                                                 # a merge of this very adapter is on the volume
        import merge_adapter as MA
        sha = CA.convert(str(src), str(tmp_path / "pre"))["sha256"]; d = tmp_path / "merged"; d.mkdir()
        (d / "config.json").write_text("{}"); (d / MA.SHARD).write_bytes(b"x")
        (d / MA.MARKER).write_text(json.dumps({"adapter_sha256": sha, "n_targets": 120, "shard": MA.SHARD, "verified": {"ok": True}}))
        monkeypatch.setattr(M, "MERGED_C", str(d))
    events = []; _record(monkeypatch, events); monkeypatch.setattr(M, "ADAPTER_C", str(src))
    out = M._body(kind, time.time())
    run = "run_smoke" if kind == "smoke" else "run_sample"
    names = [e[0] for e in events]
    assert names[0] == "convert" and names[-1] == run and "launch_vllm_lora" not in names
    assert events[-1][1:] == (M.ADAPTER_RELEASE_C, True, True, M.MERGED_C if merged else None)   # the converted dir, already written
    assert out["verdict"] == "DONE" and out["adapter_conversion"]["n_keys"] == 240 and M.volume.n == 1


@pytest.mark.parametrize("kind", ["smoke", "sample"])
def test_body_stops_on_conversion_failure(M, monkeypatch, tmp_path, arrays, kind):
    bad = _make_adapter(tmp_path / "bad", _corrupt("nan", arrays))
    events = []; _record(monkeypatch, events); monkeypatch.setattr(M, "ADAPTER_C", str(bad))
    out = M._body(kind, time.time())
    assert [e[0] for e in events] == ["convert"]                                              # no server, no seeds, no run
    assert out["verdict"] == "STOP_convert_failed" and "non-finite" in out["adapter_conversion"]["error"] and out["adapter_conversion"]["ok"] is False
    saved = json.loads((Path(M.OUT_ROOT) / f"r2_{kind}" / M.RESULT_FILE[kind]).read_text())
    assert saved["verdict"] == "STOP_convert_failed" and M.volume.n == 1


def test_preflight_gates_on_conversion_and_name_check():
    src = (HERE / "modal_r2_sample.py").read_text()
    body = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_preflight_body")
    gates = ast.unparse(next(s for s in body.body if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", None) == "gates").value)
    assert "rep['adapter_conversion']['ok']" in gates and "original_dir=ADAPTER_C" in src
    branch = next(s for s in body.body if isinstance(s, ast.If) and ast.unparse(s.test) == "MERGED_MODE")
    assert "merged_gate(rep['merged'])" in ast.unparse(branch.body)                          # merged serving: the merge contract gates
    lora = ast.unparse(branch.orelse)                                                         # LoRA serving: vLLM's name check and LoRA support gate
    assert "rep['vllm_name_check']['ok']" in lora and "lora_gate(rep['lora_supported'])" in lora

"""CPU tests for merge_adapter.py and modal_r2_merge.py: the real merge() on synthetic shards (bit-exact targets, everything else identical, marker
last and idempotent), its refusals, the read-only check on a sparse release-shaped shard, and the Modal file's pinned literals and cost note."""
import ast, json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import convert_adapter as CA
import merge_adapter as MA

QUIET = dict(log=lambda *a: None)


def _read_tensor(shard, name):
    _, hdr, start, _ = MA.parse_header(shard)
    b0, b1 = hdr[name]["data_offsets"]
    with open(shard, "rb") as f: f.seek(start + b0); return f.read(b1 - b0)


def _target_ranges(shard, names):
    _, hdr, start, _ = MA.parse_header(shard)
    return sorted((start + hdr[n]["data_offsets"][0], start + hdr[n]["data_offsets"][1]) for n in names)


@pytest.fixture
def synth(tmp_path):
    base, ad, names = MA.build_synthetic(tmp_path / "s")
    return Path(base), Path(ad), names, tmp_path / "merged"


# ---- numerics -----------------------------------------------------------------------------------------------------------------------------
def test_bf16_rounding_is_nearest_even():
    x = np.array([1.0, 1 + 2 ** -8, 1 + 3 * 2 ** -8, 1 + 2 ** -8 + 2 ** -20, -2.5, 3.0e38], dtype=np.float32)
    got = MA._to_f32("BF16", [6], MA.f32_to_bf16_bits(x).tobytes())
    assert got.tolist()[:5] == [1.0, 1.0, 1 + 2 ** -6, 1 + 2 ** -7, -2.5]        # ties go to the even mantissa; above a tie rounds up
    torch = MA._torch()
    if torch is not None:
        want = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view("<u2")
        assert (MA.f32_to_bf16_bits(x) == want).all()


def test_numpy_and_torch_backends_agree(synth):
    pytest.importorskip("torch")
    base, ad, names, _ = synth
    _, scale, adapter = MA.read_adapter(ad)
    for n in names:
        raw = _read_tensor((base / MA.SHARD).resolve(), n); shape = [adapter[n][1][1][0], adapter[n][0][1][1]]
        a, _, _ = MA.merged_bytes(raw, shape, *adapter[n], scale, backend="numpy")
        b, _, used = MA.merged_bytes(raw, shape, *adapter[n], scale, backend="torch")
        assert used == "torch"
        d = np.abs(np.frombuffer(a, "<u2").astype(int) - np.frombuffer(b, "<u2").astype(int))
        assert d.max() <= 1 and d.mean() < 0.01                                   # fp32 summation order only


# ---- merge() end to end -------------------------------------------------------------------------------------------------------------------
def test_merge_synthetic_exact_and_everything_else_identical(synth, monkeypatch):
    base, ad, names, dst = synth
    writes = []
    real_write = MA._write_json
    monkeypatch.setattr(MA, "_write_json", lambda p, o: (writes.append(Path(p).name), real_write(p, o)))
    rep = MA.merge(base, ad, dst, expect_targets=2, backend="numpy", **QUIET)
    assert writes[-1] == MA.MARKER                                                # the marker is the last thing written
    assert rep["n_targets"] == 2 and rep["scale"] == 2.0 and rep["verified"]["ok"] and rep["backend"] == "numpy"
    assert rep["per_module"] == {"wo_ud": 1, "wq_du": 1}
    assert set(rep) >= {"n_targets", "per_module", "stats", "bytes_copied", "verified", "secs", "adapter_sha256"}
    assert set(rep["stats"]) == {"aggregate", "per_module"} and 0 < rep["stats"]["aggregate"]["frac_changed"] <= 1
    src, out = (base / MA.SHARD).resolve(), dst / MA.SHARD
    assert not out.is_symlink() and out.stat().st_size == src.stat().st_size
    for n in names:                                                               # W + 2 * B @ A, rounded to bf16 (independent reference)
        assert (np.frombuffer(_read_tensor(out, n), "<u2").reshape(MA.expected_merge(base, ad, n).shape) == MA.expected_merge(base, ad, n)).all()
        assert _read_tensor(out, n) != _read_tensor(src, n)
    s, d = src.read_bytes(), out.read_bytes()
    hdr_len = 8 + int.from_bytes(s[:8], "little")
    assert s[:hdr_len] == d[:hdr_len]
    cur = 0; ranges = _target_ranges(src, names)
    for a, b in ranges:
        assert s[cur:a] == d[cur:a]; cur = b
    assert s[cur:] == d[cur:]
    for f in ("config.json", MA.INDEX, "tiktoken/vocab.txt"):
        assert (dst / f).read_bytes() == (base / f).resolve().read_bytes() and not (dst / f).is_symlink()
    assert json.loads((dst / MA.MARKER).read_text())["adapter_sha256"] == rep["adapter_sha256"] == CA.hashlib.sha256(
        (ad / CA.ADAPTER_FILE).read_bytes()).hexdigest()
    assert set(json.loads((dst / MA.STATS_FILE).read_text())) == set(names)


def test_merge_rerun_is_a_noop_and_a_new_adapter_redoes_it(synth, monkeypatch):
    base, ad, names, dst = synth
    first = MA.merge(base, ad, dst, expect_targets=2, **QUIET)
    monkeypatch.setattr(MA, "copy_base", lambda *a: (_ for _ in ()).throw(AssertionError("copied again")))
    again = MA.merge(base, ad, dst, expect_targets=2, **QUIET)
    assert again["reused"] is True and again["adapter_sha256"] == first["adapter_sha256"]
    monkeypatch.undo()
    ten, meta = CA.read_safetensors(ad / CA.ADAPTER_FILE)
    k = sorted(x for x in ten if ".lora_B." in x)[0]; dt, sh, raw = ten[k]
    ten[k] = (dt, sh, MA.f32_to_bf16_bits(MA._to_f32(dt, sh, raw) * 0.5).tobytes())
    CA.write_safetensors(ad / CA.ADAPTER_FILE, ten, meta)
    redo = MA.merge(base, ad, dst, expect_targets=2, **QUIET)
    assert "reused" not in redo and redo["adapter_sha256"] != first["adapter_sha256"]
    for n in names:
        assert (np.frombuffer(_read_tensor(dst / MA.SHARD, n), "<u2") == MA.expected_merge(base, ad, n).ravel()).all()


def test_preflight_merge_runs_the_real_merge(tmp_path):
    base, ad = _sparse_release(tmp_path)
    r = MA.preflight_merge(base, ad, tmp_path / "pf", **QUIET)
    assert r["ok"], r
    assert r["synthetic"]["reused"] is True and r["real_header"]["n_targets_found"] == MA.N_TARGETS and r["real_header"]["adapter"]["n_targets"] == 120


# ---- refusals ----------------------------------------------------------------------------------------------------------------------------
def _cfg(ad, **kw):
    p = Path(ad) / CA.CONFIG_FILE; c = json.loads(p.read_text()); c.update(kw); p.write_text(json.dumps(c))


def _edit_adapter(ad, fn):
    ten, meta = CA.read_safetensors(Path(ad) / CA.ADAPTER_FILE); fn(ten); CA.write_safetensors(Path(ad) / CA.ADAPTER_FILE, ten, meta)


def _nan_a(ten):
    k = sorted(x for x in ten if ".lora_A." in x)[0]; dt, sh, raw = ten[k]
    a = MA._to_f32(dt, sh, raw).copy(); a.flat[3] = np.nan; ten[k] = (dt, sh, MA.f32_to_bf16_bits(a).tobytes())


def _extra_layer(ten):
    for ab, shape in (("lora_A", [2, 8]), ("lora_B", [12, 2])):
        ten[f"base_model.model.model.llm.layers.5.attn.wq_du.{ab}.weight"] = ("BF16", shape, b"\0" * (2 * shape[0] * shape[1]))


def _wrong_shape(ten):
    k = sorted(x for x in ten if "wq_du.lora_A" in x)[0]
    ten[k] = ("BF16", [2, 9], b"\0" * 36)


def _base_target_f32(base, names):
    shard = (Path(base) / MA.SHARD).resolve(); _, hdr, start, _ = MA.parse_header(shard)
    tensors = {}
    with open(shard, "rb") as f:
        for k, e in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            f.seek(start + e["data_offsets"][0]); raw = f.read(e["data_offsets"][1] - e["data_offsets"][0])
            if k == names[0]: raw, e = MA._to_f32("BF16", e["shape"], raw).astype("<f4").tobytes(), {**e, "dtype": "F32"}
            tensors[k] = (e["dtype"], e["shape"], raw)
    MA._write_shard(shard, tensors)


@pytest.mark.parametrize("case, match", [
    ("missing_target", "model.llm.layers.5.attn.wq_du.weight is not in the base shard"),
    ("wrong_shape", "shape"),
    ("non_bf16", "dtype F32; BF16 expected"),
    ("nan_adapter", "non-finite"),
    ("use_rslora", "use_rslora = True"),
    ("use_dora", "use_dora = True"),
    ("fan_in_fan_out", "fan_in_fan_out = True"),
    ("too_few_targets", "2 targets, expected 120"),
])
def test_merge_refuses_and_leaves_no_marker(synth, case, match):
    base, ad, names, dst = synth
    kw = dict(expect_targets=2)
    if case == "missing_target": _edit_adapter(ad, _extra_layer)
    elif case == "wrong_shape": _edit_adapter(ad, _wrong_shape)
    elif case == "non_bf16": _base_target_f32(base, names)
    elif case == "nan_adapter": _edit_adapter(ad, _nan_a)
    elif case == "too_few_targets": kw = {}
    else: _cfg(ad, **{case: True})
    with pytest.raises(MA.MergeError, match=match):
        MA.merge(base, ad, dst, **kw, **QUIET)
    assert not (dst / MA.MARKER).exists()


def test_failed_verification_leaves_no_marker(synth, monkeypatch):
    base, ad, names, dst = synth
    real_copy = MA.copy_base

    def corrupting_copy(b, d, shard, log):
        out = real_copy(b, d, shard, log)
        p = Path(d) / shard; data = bytearray(p.read_bytes()); data[-1] ^= 0xFF; p.write_bytes(bytes(data))   # last tensor is not a target
        return out
    monkeypatch.setattr(MA, "copy_base", corrupting_copy)
    with pytest.raises(MA.MergeError, match="verification failed"):
        MA.merge(base, ad, dst, expect_targets=2, **QUIET)
    assert not (dst / MA.MARKER).exists()


def test_a_stale_marker_is_removed_before_a_redo_that_fails(synth, monkeypatch):
    base, ad, names, dst = synth
    dst.mkdir(); (dst / MA.MARKER).write_text(json.dumps({"adapter_sha256": "0" * 64, "scale": 2.0, "verified": {"ok": True}}))
    monkeypatch.setattr(MA, "copy_base", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        MA.merge(base, ad, dst, expect_targets=2, **QUIET)
    assert not (dst / MA.MARKER).exists()


def test_parse_header_rejects_bad_offsets(tmp_path):
    MA._write_shard(tmp_path / "a.safetensors", {"x": ("BF16", [2, 2], b"\0" * 8)})
    _, hdr, start, end = MA.parse_header(tmp_path / "a.safetensors")
    assert hdr["x"]["data_offsets"] == [0, 8] and end - start == 8
    MA._write_shard(tmp_path / "b.safetensors", {"x": ("BF16", [2, 3], b"\0" * 8)})
    with pytest.raises(MA.MergeError, match="do not hold"):
        MA.parse_header(tmp_path / "b.safetensors")
    (tmp_path / "c.safetensors").write_bytes((10 ** 6).to_bytes(8, "little") + b"{}")
    with pytest.raises(MA.MergeError, match="does not fit"):
        MA.parse_header(tmp_path / "c.safetensors")


# ---- read-only check on a release-shaped (sparse) shard --------------------------------------------------------------------------------------
def _sparse_release(tmp_path, bad_shape=None, extra_size=0):
    """A header-complete sparse copy of the release shard layout (120 targets at their real shapes plus a few others) and a zero adapter of r 16."""
    base, ad = tmp_path / "rel", tmp_path / "rel_adapter"; base.mkdir(parents=True); ad.mkdir()
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    names = ["model.llm.embed.weight"] + [f"model.llm.layers.{n}.attn.{m}.weight" for n in range(CA.N_LAYERS) for m in CA.TARGET_MODULES]
    for k in names:
        shape = [4, 2304] if k.endswith("embed.weight") else list(MA.TARGET_SHAPES[k.rsplit(".", 2)[-2]])
        if k == bad_shape: shape = [shape[0] + 1, shape[1]]
        n = 2 * shape[0] * shape[1]; hdr[k] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + n]}; off += n
    h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
    with open(base / MA.SHARD, "wb") as f:
        f.write(len(h).to_bytes(8, "little")); f.write(h); f.truncate(8 + len(h) + off + extra_size)
    lora = {}
    for n in range(CA.N_LAYERS):
        for m in CA.TARGET_MODULES:
            for ab in ("lora_A", "lora_B"):
                sh = CA.EXPECTED_SHAPES[(m, ab)]
                lora[CA.DST_KEY.format(n=n, mod=m, ab=ab)] = ("BF16", sh, b"\0" * (2 * sh[0] * sh[1]))
    CA.write_safetensors(ad / CA.ADAPTER_FILE, lora)
    (ad / CA.CONFIG_FILE).write_text(json.dumps({"r": 16, "lora_alpha": 32, "use_rslora": False, "use_dora": False, "fan_in_fan_out": False}))
    return base, ad


def test_check_real_header(tmp_path):
    base, ad = _sparse_release(tmp_path / "ok")
    r = MA.check_real_header(base, ad)
    assert r["ok"] and r["n_targets_found"] == 120 and r["size_ok"] and r["adapter"]["scale"] == 2.0
    assert MA.TARGET_SHAPES == {"wq_du": [3072, 2304], "wk_dv": [1024, 2304], "wv_dv": [1024, 2304], "wr_du": [384, 2304], "wo_ud": [2304, 3072]}
    bad, _ = _sparse_release(tmp_path / "shape", bad_shape="model.llm.layers.7.attn.wr_du.weight")
    r = MA.check_real_header(bad)
    assert not r["ok"] and r["n_targets_found"] == 119 and r["bad_targets"][0][0] == "model.llm.layers.7.attn.wr_du.weight"
    long, _ = _sparse_release(tmp_path / "size", extra_size=8)
    assert MA.check_real_header(long)["size_ok"] is False and MA.check_real_header(long)["ok"] is False
    assert MA.check_real_header(tmp_path / "nowhere")["ok"] is False


def test_vllm_ref_layer0_shapes_match_targets():
    ref = json.loads((HERE / "vllm_ref" / "shapes_layer0.json").read_text())["base_layer0_attn"]
    assert {m: ref[f"model.llm.layers.0.attn.{m}.weight"] for m in CA.TARGET_MODULES} == MA.TARGET_SHAPES


# ---- modal_r2_merge.py ---------------------------------------------------------------------------------------------------------------------
def _fns():
    tree = ast.parse((HERE / "modal_r2_merge.py").read_text())
    guard = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "HAS_MODAL")
    return guard, {n.name: n for n in guard.body if isinstance(n, ast.FunctionDef)}


def _kw(fn):
    call = next(d for d in fn.decorator_list if isinstance(d, ast.Call) and ast.unparse(d.func) == "app.function")
    return {k.arg: k.value for k in call.keywords if k.arg}


def _import_merge_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    for m in ("modal_r2_merge", "modal_r2_sample"): monkeypatch.delitem(sys.modules, m, raising=False)
    import modal_r2_merge as MM
    return MM


def test_modal_merge_literals_and_cost(monkeypatch):
    MM = _import_merge_module(monkeypatch)
    guard, fns = _fns()
    assert set(fns) == {"remote_merge", "preflight", "preflight_main", "main"}
    kw = _kw(fns["remote_merge"])
    assert all(isinstance(kw[k], ast.Constant) for k in ("timeout", "cpu", "memory")) and "gpu" not in kw
    lit = {k: kw[k].value for k in ("timeout", "cpu", "memory")}
    assert lit == {"timeout": 1500, "cpu": 4.0, "memory": 32768}
    assert {k: MM.KINDS["merge"][k] for k in lit} == lit and MM.KINDS["merge"]["deadline"] == 1488
    pf = _kw(fns["preflight"])
    assert (pf["timeout"].value, pf["cpu"].value, pf["memory"].value) == (420, 2.0, 8192) and "gpu" not in pf
    kw_assign = next(n for n in guard.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "KW")
    kwd = {k.arg: k.value for k in kw_assign.value.keywords}
    assert kwd["retries"].value == 0 and kwd["max_containers"].value == 1 and ast.unparse(kwd["volumes"]) == "{'/mnt/halo': volume}"
    # (1500 + 100) s x ($0.0000131 x 4 cores + $0.00000222 x 32 GiB)
    cost = (lit["timeout"] + 100) * (0.0000131 * lit["cpu"] + 0.00000222 * lit["memory"] / 1024)
    assert cost == pytest.approx(0.197504) and cost <= 0.30
    assert MM.worst_case_usd(lit["timeout"], lit["cpu"], lit["memory"]) == pytest.approx(cost)
    assert "$0.1975 <= $0.30" in MM.__doc__


def test_modal_merge_reuses_sample_image_and_constants(monkeypatch):
    MM = _import_merge_module(monkeypatch)
    import modal_r2_sample as M
    src = (HERE / "modal_r2_merge.py").read_text()
    assert "image = S._build_image()" in src and "volume = S.volume" in src and 'modal.App("pivot-r2-merge")' in src
    assert "def _build_image" not in src and "VLLM_IMAGE =" not in src
    assert '"[pivot] spawned r2 merge call_id' in src.replace('f"', '"') and "remote_merge.spawn(launch)" in src and ".remote(launch)" not in src
    assert MM.BASE_SNAPSHOT == f"/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/{M.MODEL_REV}"
    assert M.MERGED_C == "/mnt/halo/pivot/r2_merged/ckpt50"
    assert "MA.merge(BASE_SNAPSHOT, S.ADAPTER_RELEASE_C, S.MERGED_C" in src


def test_modal_merge_imports_without_modal():
    code = ("import sys; sys.modules['modal'] = None; sys.path.insert(0, %r); import modal_r2_merge as M; print(M.HAS_MODAL, M.app is None)" % str(HERE))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "True"]


def test_merge_body_end_to_end_on_synthetic(tmp_path, monkeypatch):
    MM = _import_merge_module(monkeypatch)
    base, ad, names = MA.build_synthetic(tmp_path / "s")
    sha = CA.hashlib.sha256((Path(ad) / CA.ADAPTER_FILE).read_bytes()).hexdigest()
    monkeypatch.setattr(MM, "BASE_SNAPSHOT", base); monkeypatch.setattr(MM, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(MM.S, "ADAPTER_RELEASE_C", ad); monkeypatch.setattr(MM.S, "MERGED_C", str(tmp_path / "merged"))
    monkeypatch.setattr(MM.S, "convert_adapter_report", lambda: {"ok": True, "sha256": sha})
    monkeypatch.setattr(MM.S, "PATHS", [])
    real_merge = MA.merge
    monkeypatch.setattr(MA, "merge", lambda *a, **k: real_merge(*a, expect_targets=2, **k))   # the synthetic shard holds 2 targets, not 120

    class Vol:
        n = 0
        def commit(self): Vol.n += 1
    r = MM.merge_body(0.0, Vol())
    assert r["verdict"] == "DONE" and r["merge"]["n_targets"] == 2 and Vol.n == 1
    assert json.loads((tmp_path / "out" / "result.json").read_text())["verdict"] == "DONE"
    import modal_r2_sample as M
    assert M.merged_dir_report(str(tmp_path / "merged"), sha)["state"] == "error"            # n_targets 2 != 120: never served
    monkeypatch.setattr(MM.S, "convert_adapter_report", lambda: {"ok": False, "error": "x"})
    assert MM.merge_body(0.0, Vol())["verdict"] == "STOP_convert_failed"

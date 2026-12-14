"""Tests for the multi-adapter eval stage (fs_eval_stage.py) and its Modal wrapper (modal_fs_eval.py). CPU, no network, no modal needed.
Run: python -m pytest -q round2/pivot/forced_stop_train/test_fs_eval.py"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fs_eval_stage as S  # noqa: E402
import modal_fs_eval as M  # noqa: E402

SEEDS = HERE / "out" / "fresh_screen_seeds_400120_n200.json"


def test_multi_twin_ok():
    r = S.multi_twin()
    assert r["ok"], {k: v for k, v in r.items() if v is not True}


def _import_probe(cwd):
    code = f"import sys; sys.path.insert(0, {str(HERE)!r}); import modal_fs_eval as M; print(M.app is None, M.HAS_MODAL)"
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, timeout=60)


def test_modal_fs_eval_imports_without_modal():
    r = _import_probe(HERE.parent)               # round2/pivot: `modal` resolves to the plain round2/pivot/modal folder (namespace package)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["True", "False"]
    spec = importlib.util.find_spec("modal")
    if spec is not None and spec.origin:          # the real Modal client is installed: the guard is only exercised above
        pytest.skip("modal is installed here; the missing-modal path is not reachable from this interpreter")
    r = _import_probe(HERE)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["True", "False"]
    assert M.app is None


def test_deadline_and_cost_literals():
    assert M.KINDS["dev"] == {"timeout": 1810, "deadline": 1798, "cap_usd": 2.70}
    for k in ("screen1", "screen2"):
        assert M.KINDS[k] == {"timeout": 3610, "deadline": 3598, "cap_usd": 5.25}
    for k, v in M.KINDS.items():
        assert v["deadline"] == v["timeout"] - 12
        assert round(M.worst_cost(k), 2) <= v["cap_usd"]
    # dev: (1810 + 100) x 0.001414 = 2.70074, $2.70 to the cent (the spec's figure); strictly below $2.70 would need timeout <= 1809
    assert M.worst_cost("dev") == pytest.approx(2.70074) and M.worst_cost("dev") < 2.71
    for k in ("screen1", "screen2"):
        assert M.worst_cost(k) <= 5.25                       # 5.24594, strict
    assert M.RATE == 0.001414 and M.OVERHEAD_S == 100


def test_decorator_timeout_literals_match_kinds():
    tree = ast.parse((HERE / "modal_fs_eval.py").read_text())
    want = {"remote_dev": "dev", "remote_dev60": "dev60", "remote_dev60r2": "dev60r2", "remote_screen1": "screen1", "remote_screen2": "screen2"}
    seen = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in want:
            dec = node.decorator_list[0]
            t = next(k.value.value for k in dec.keywords if k.arg == "timeout")
            call = node.body[0].value
            assert isinstance(call, ast.Call) and call.func.id == "gpu_body"
            kind, fn_t = call.args[0].value, call.args[2].value
            assert kind == want[node.name] and t == fn_t == M.KINDS[kind]["timeout"], (node.name, t, fn_t)
            seen[node.name] = t
        if isinstance(node, ast.FunctionDef) and node.name == "preflight":
            assert next(k.value.value for k in node.decorator_list[0].keywords if k.arg == "timeout") == 420
    assert set(seen) == set(want)


def test_parse_requires_matching_deadline(monkeypatch):
    monkeypatch.setenv("PIVOT_DEADLINE_S", "1798")
    assert M._parse("dev") == 1798
    with pytest.raises(AssertionError):
        M._parse("screen1")
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3598")
    assert M._parse("screen2") == 3598
    with pytest.raises(AssertionError):
        M._parse("nope")


def test_launch_seeds_committed_file():
    l1, l2 = M.launch_seeds(SEEDS, "launch_1"), M.launch_seeds(SEEDS, "launch_2")
    assert l1 == list(range(400120, 400220)) and l2 == list(range(400220, 400320))


def _tampered(tmp_path, edit, resha=True):
    d = json.load(open(SEEDS)); d = copy.deepcopy(d); edit(d)
    if resha:
        d["launch_sha256"] = [hashlib.sha256(json.dumps(d["launches"][k]).encode()).hexdigest() for k in ("launch_1", "launch_2")]
    p = tmp_path / "seeds.json"; p.write_text(json.dumps(d)); return p


@pytest.mark.parametrize("edit,resha,msg", [
    (lambda d: d["launches"]["launch_1"].__setitem__(0, 400320), False, "sha mismatch"),           # list changed, recorded sha kept
    (lambda d: d["launch_sha256"].__setitem__(0, "0" * 64), False, "sha mismatch"),               # recorded sha changed
    (lambda d: d["launches"]["launch_1"].__setitem__(0, 400320), True, "outside"),                 # sha consistent, seed past the range
    (lambda d: d["launches"]["launch_1"].__setitem__(0, 400110), True, "outside"),                 # reserved spare
    (lambda d: d["launches"]["launch_1"].__setitem__(0, 400220), True, "overlap"),                 # same seed in both launches
])
def test_launch_seeds_tampered_copy_fails(tmp_path, edit, resha, msg):
    p = _tampered(tmp_path, edit, resha)
    with pytest.raises(AssertionError, match=msg):
        M.launch_seeds(p, "launch_1")


def test_reserved_range_check(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "SCREEN_RANGE", (400000, 400319))          # widen the range so only the reserved-range assertion can fire
    p = _tampered(tmp_path, lambda d: d["launches"]["launch_1"].__setitem__(0, 400005), True)
    with pytest.raises(AssertionError, match="reserved"):
        M.launch_seeds(p, "launch_1")


def _ckpt(root, step, config=True):
    d = root / f"checkpoint-{step}"; d.mkdir(parents=True)
    if config:
        (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}))
    return d


def test_resolve_last_checkpoint_numeric(tmp_path):
    for s in (9, 50, 100):
        _ckpt(tmp_path, s)
    _ckpt(tmp_path, 200, config=False)                                  # newest step without an adapter: ignored
    (tmp_path / "checkpoint-x").mkdir()
    assert M.resolve_last_checkpoint(tmp_path) == str(tmp_path / "checkpoint-100")
    assert M.resolve_last_checkpoint(tmp_path / "missing") is None


def test_read_pick(tmp_path, monkeypatch):
    g, c = tmp_path / "grpo50", tmp_path / "comb50"
    _ckpt(g, 25); _ckpt(g, 50); _ckpt(c, 50)
    monkeypatch.setattr(M, "PICK_ROOTS", {"grpo50": str(g), "combined50": str(c)})
    p = tmp_path / "pick.json"
    with pytest.raises(FileNotFoundError):
        M.read_pick(str(p))
    p.write_text(json.dumps({"pick": "grpo50", "adapter_dir": str(g / "checkpoint-50"), "rule_commit": "abc"}))
    assert M.read_pick(str(p)) == ("grpo50", str(g / "checkpoint-50"))
    p.write_text(json.dumps({"pick": "combined50", "adapter_dir": str(c), "rule_commit": "abc"}))
    assert M.read_pick(str(p)) == ("combined50", str(c / "checkpoint-50"))
    for bad in ({"pick": "base", "adapter_dir": str(g / "checkpoint-50"), "rule_commit": "abc"},
                {"pick": "grpo50", "adapter_dir": str(c / "checkpoint-50"), "rule_commit": "abc"},      # other run's checkpoint
                {"pick": "grpo50", "adapter_dir": str(g / "checkpoint-50")}):                         # no rule commit
        p.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            M.read_pick(str(p))
    monkeypatch.setattr(M, "PICK_IMG", str(p))
    p.write_text(json.dumps({"pick": "grpo50", "adapter_dir": str(g / "checkpoint-25"), "rule_commit": "abc"}))
    assert M.kind_arms("screen1", str(p)) == [("ckpt50", M.CKPT50), ("grpo50", str(g / "checkpoint-25"))]


def test_dev_arms_resolve(monkeypatch, tmp_path):
    g, c = tmp_path / "g", tmp_path / "c"
    _ckpt(g, 10); _ckpt(g, 50); _ckpt(c, 40)
    monkeypatch.setattr(M, "GRPO50", str(g)); monkeypatch.setattr(M, "COMB50", str(c))
    assert M.kind_arms("dev") == [("ckpt50", M.CKPT50), ("grpo50", str(g / "checkpoint-50")), ("combined50", str(c / "checkpoint-40"))]


def test_dev60r2_kind(monkeypatch, tmp_path):
    r, f = tmp_path / "grpo_r2", tmp_path / "fix50"
    _ckpt(r, 10); _ckpt(r, 50); _ckpt(f, 50)
    monkeypatch.setattr(M, "GRPOR2", str(r)); monkeypatch.setattr(M, "FIX50", str(f))
    assert M.kind_arms("dev60r2") == [("ckpt50", M.CKPT50), ("grpo_r2", str(r / "checkpoint-50"))]
    assert M.kind_arms("dev60") == [("ckpt50", M.CKPT50), ("fix50", str(f / "checkpoint-50"))]       # dev60 unchanged
    assert M.KINDS["dev60r2"] == M.KINDS["dev60"] == {"timeout": 2190, "deadline": 2178, "cap_usd": 3.24}
    assert M.EXPECT_CHUNKS["dev60r2"] == M.EXPECT_CHUNKS["dev60"] == 2
    monkeypatch.setenv("PIVOT_DEADLINE_S", "2178"); assert M._parse("dev60r2") == 2178
    src = (HERE / "modal_fs_eval.py").read_text()
    assert '"dev60r2": remote_dev60r2' in src and 'kind in ("dev60", "dev60r2", "dev3")' in src


def test_dev60r2_items_and_constants(monkeypatch):
    import types
    calls = []
    fake = types.SimpleNamespace(l3_item=lambda s, tier: (calls.append((s, tier)), {"prompt": str(s)})[1])
    monkeypatch.setitem(sys.modules, "build_ladder", fake)
    its = M.kind_items("dev60r2")
    assert [it["id"] for it in its] == [f"L3-full-{s}" for s in range(20000, 20060)] and calls == [(s, "full") for s in range(20000, 20060)]
    assert M.GRPOR2 == "/mnt/halo/checkpoints/interp-pivot-fs-grpo_r2-lora"


def test_adapter_config_ok(tmp_path):
    S._write_fake_adapter(str(tmp_path / "a"), 1.0)
    assert M.adapter_config_ok(str(tmp_path / "a"))["ok"]
    (tmp_path / "b").mkdir(); (tmp_path / "b" / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 32}))
    assert not M.adapter_config_ok(str(tmp_path / "b"))["ok"]
    assert not M.adapter_config_ok(str(tmp_path / "none"))["ok"]


def test_safetensors_reader_bf16_and_lora_b_filter(tmp_path):
    a = np.array([1.5, -2.0, 0.25], dtype=np.float32)
    bf = (a.view(np.uint32) >> 16).astype("<u2").tobytes()           # exact in bf16
    f32 = np.array([3.0, -4.0], dtype="<f4").tobytes()
    hdr = {"__metadata__": {"format": "pt"},
           "m.q_proj.lora_B.weight": {"dtype": "BF16", "shape": [3], "data_offsets": [0, len(bf)]},
           "m.q_proj.lora_A.weight": {"dtype": "F32", "shape": [2], "data_offsets": [len(bf), len(bf) + len(f32)]}}
    h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
    d = tmp_path / "ad"; d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bf + f32)
    ts = S.read_safetensors(d / "adapter_model.safetensors")
    assert ts["m.q_proj.lora_B.weight"].tolist() == [1.5, -2.0, 0.25] and ts["m.q_proj.lora_A.weight"].tolist() == [3.0, -4.0]
    assert S.file_fingerprint(str(d)) == (3.75, 1)


def test_writer_round_trip(tmp_path):
    t = {"x.lora_B.weight": np.arange(6, dtype=np.float32).reshape(2, 3) - 2.5}
    S._save_safetensors_np(t, tmp_path / "f.safetensors")
    assert np.array_equal(S.read_safetensors(tmp_path / "f.safetensors")["x.lora_B.weight"], t["x.lora_B.weight"])


def test_arms_errors():
    assert S._arms_error([("a", "/x"), ("a", None)]) and S._arms_error([("base", None)])
    assert S._arms_error([("a", "/x"), ("default", "/y")])
    assert S._arms_error([("a", "/x"), ("base", None), ("b", "/y")]) is None


def test_zero_adapter_refused(tmp_path):
    class V:
        def commit(self):
            pass
    S._write_fake_adapter(str(tmp_path / "z"), 0.0)
    r = S.run_multi(0, 600, 588, V(), [], [("z", str(tmp_path / "z"))], str(tmp_path), "z", loader=lambda d: pytest.fail("loaded"), log=lambda *a, **k: None)
    assert "no non-zero lora_B" in r["error"]

"""CPU tests of FULL swing arm (b) Part C (no modal, no torch): the DAgger config against arm (a)'s, the train entrypoint's literals (read
with ast), its max_steps and local-rows checks (executed from the file's own source), and the fsw_train_lib parameters it adds."""
import ast
import hashlib
import inspect
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "competition" / "interp_env"), str(REPO / "round2" / "fullcap")]
import fsw_train_lib as TL            # noqa: E402
import fullcap_lib as FL              # noqa: E402

DAG = HERE / "modal_dagger_train.py"
ARM_A = HERE / "modal_fullswing_train.py"
CFG = HERE / "configs" / "fullswing-dagger-from-ckpt50.yaml"
CFG_A = HERE / "configs" / "fullswing-sft-from-ckpt50.yaml"


def _tree(path):
    return ast.parse(path.read_text())


def _literal(path, name):
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level literal in {path.name}")


def _value_src(path, name):
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.dump(node.value)
    raise AssertionError(f"{name} is not assigned at module level in {path.name}")


def _decorator_kwargs(path, fn_name):
    for node in _tree(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and d.keywords:
                    return {k.arg: ast.literal_eval(k.value) for k in d.keywords if k.arg is not None}
    raise AssertionError(f"{fn_name} has no decorator call with keywords")


def _app_name(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "App":
            return ast.literal_eval(node.args[0])
    raise AssertionError("no modal.App(...) call")


@pytest.fixture(scope="module")
def dag_fns():
    """check_max_steps / check_local_rows compiled from modal_dagger_train.py's own source, with its literals (modal is not importable)."""
    tree = _tree(DAG)
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("MAX_STEPS_CAP", "ARM_A_MAX_STEPS")
                                                                       for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in ("check_max_steps", "check_local_rows"))]
    assert len(keep) == 4
    ns = {"hashlib": hashlib, "Path": Path}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(DAG), "exec"), ns)
    return ns


# ---------------------------------------------------------------- config
def test_config_is_arm_a_with_only_the_spec_changes():
    c, a = yaml.safe_load(CFG.read_text()), yaml.safe_load(CFG_A.read_text())
    want = {"dataset": ["/workspace/fsw_data/dagger_rows.jsonl"], "learning_rate": 5.0e-05, "warmup_steps": 1, "gradient_accumulation_steps": 8,   # prereg amendment 3
            "output_dir": "/mnt/halo/checkpoints/interp-fullswing-dagger-lora"}
    assert set(c) == set(a)
    for k in a:
        if k in ("max_steps", "save_steps"):
            continue   # set from the preflight's steps_per_epoch_est (prereg amendment 3), checked below
        assert c[k] == want.get(k, a[k]), k
    assert c["save_steps"] == c["max_steps"] <= 12 < 23
    assert (c["lora_r"], c["lora_alpha"], c["num_train_epochs"], c["gradient_accumulation_steps"]) == (16, 32, 1.0, 8)


def test_config_paths_match_the_entrypoint():
    c = yaml.safe_load(CFG.read_text())
    assert c["output_dir"] == _literal(DAG, "CKPT_ROOT")
    assert c["dataset"] == [_literal(DAG, "DATA_DST")]
    assert _literal(DAG, "CONFIG") == "/workspace/round2/fullswing/configs/" + CFG.name
    assert _literal(DAG, "DATA_SRC") == "/workspace/" + _literal(DAG, "DATA_LOCAL") == "/workspace/round2/fullswing/data/dagger/rows.jsonl"


# ---------------------------------------------------------------- entrypoint literals
def test_spend_literals_and_app():
    t_fn = _literal(DAG, "T_FN")
    tr = _decorator_kwargs(DAG, "train")
    assert t_fn == 900 and tr == {"gpu": "H200", "timeout": t_fn}
    rate, cap = _literal(DAG, "RATE"), _literal(DAG, "CAP_USD")
    assert rate == 0.001414 and cap == 1.42 and (t_fn + 100) * rate <= cap and (t_fn + 100) * rate > 1.41   # 1.41 would break the assertion
    assert _decorator_kwargs(DAG, "preflight") == {"timeout": 900, "cpu": 4.0, "memory": 32768}
    assert _app_name(DAG) == "interp-fullswing-dagger-train" != _app_name(ARM_A)
    assert "modal.Secret" not in DAG.read_text()


def test_reused_literals_equal_arm_a():
    for name in ("INIT", "INIT_SHA", "INIT_MODE", "GATE", "RUN_ROOT", "HF_HOME", "RATE", "ENV", "IGN", "PIVOT_FILES", "image", "KW0"):
        assert _value_src(DAG, name) == _value_src(ARM_A, name), name
    assert _literal(DAG, "INIT_SHA") == FL.ADAPTER_SHA256
    assert _literal(DAG, "GATE").endswith("configs/fullswing_health_gate.yaml")
    assert _literal(DAG, "CKPT_ROOT") == "/mnt/halo/checkpoints/interp-fullswing-dagger-lora" != _literal(ARM_A, "CKPT_ROOT")
    assert _literal(DAG, "EFFECT_MIN") == 0.02 and _literal(DAG, "EXPECT_SHA") is None and _literal(DAG, "EXPECT_ROWS") is None


def test_lit_dict_carries_effect_min_and_no_frozen_sha():
    node = next(n for n in _tree(DAG).body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "LIT" for t in n.targets))
    keys = {k.arg: k.value.id for k in node.value.keywords}
    assert keys == {k: k for k in ("T_FN", "INIT", "INIT_SHA", "INIT_MODE", "EXPECT_SHA", "EXPECT_ROWS", "CONFIG", "DATA_SRC", "DATA_DST", "GATE",
                                   "CKPT_ROOT", "RUN_ROOT", "EFFECT_MIN")}


def test_arm_a_literals_untouched():
    assert (_literal(ARM_A, "T_FN"), _literal(ARM_A, "CAP_USD"), _literal(ARM_A, "EXPECT_ROWS")) == (1950, 3.00, 1031)
    assert _literal(ARM_A, "EXPECT_SHA") == "863b9a324fdf5ec70bbcfe73f894cc9c5c27492cf9ee9242c20d5354095171d7"
    assert _literal(ARM_A, "CONFIG").endswith("fullswing-sft-from-ckpt50.yaml") and TL.EFFECT_MIN == 1e-3


def test_main_checks_local_rows_before_spawning():
    tree = _tree(DAG)
    for name in ("main", "preflight_main"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        calls = [getattr(c.func, "id", None) or getattr(c.func, "attr", None) for c in ast.walk(fn) if isinstance(c, ast.Call)]
        remote = "spawn" if name == "main" else "remote"
        assert "check_local_rows" in calls and calls.index("check_local_rows") < calls.index(remote), name
        assert [a.arg for a in fn.args.args] == ["expect_sha", "expect_rows"]
    decorated = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.decorator_list]
    assert {"train", "preflight", "preflight_main", "main"} <= set(decorated)


# ---------------------------------------------------------------- max_steps and local-rows checks
@pytest.mark.parametrize("max_steps,save_steps,spe", [(12, 12, 30), (5, 5, 5), (1, 1, 1), (12, 12, 12)])
def test_max_steps_rule_accepts(dag_fns, max_steps, save_steps, spe):
    r = dag_fns["check_max_steps"](max_steps, save_steps, spe)
    assert r["ok"] and r["final_max_steps"] == min(12, spe)


@pytest.mark.parametrize("max_steps,save_steps,spe,msg", [
    (13, 13, 30, "min\\(12"), (12, 12, 7, "steps_per_epoch_est 7"), (12, 6, 30, "save_steps"), (23, 23, 40, "min\\(12"),
    (12, 12, None, "not a positive int"), (12, 12, 0, "not a positive int")])
def test_max_steps_rule_refuses(dag_fns, max_steps, save_steps, spe, msg):
    with pytest.raises(AssertionError, match=msg):
        dag_fns["check_max_steps"](max_steps, save_steps, spe)


def test_max_steps_rule_holds_on_the_committed_config(dag_fns):
    c = yaml.safe_load(CFG.read_text())
    assert dag_fns["check_max_steps"](c["max_steps"], c["save_steps"], 12)["ok"]


def test_check_local_rows(dag_fns, tmp_path):
    p = tmp_path / "rows.jsonl"; p.write_text('{"a": 1}\n\n{"b": 2}\n')
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert dag_fns["check_local_rows"](p, sha, 2) == (sha, 2)
    assert dag_fns["check_local_rows"](p, sha, "2") == (sha, 2)
    with pytest.raises(AssertionError, match="differ"):
        dag_fns["check_local_rows"](p, sha, 3)
    with pytest.raises(AssertionError, match="differ"):
        dag_fns["check_local_rows"](p, "0" * 64, 2)


# ---------------------------------------------------------------- fsw_train_lib parameters (arm (a) defaults unchanged)
def test_logprob_check_default_effect_min_is_arm_a():
    assert inspect.signature(TL.logprob_check).parameters["effect_min"].default == TL.EFFECT_MIN == 1e-3


def _lit(tmp_path, **kw):
    init = tmp_path / "ck"; init.mkdir(exist_ok=True); (init / "adapter_model.safetensors").write_bytes(b"init")
    rows = tmp_path / "rows.jsonl"; rows.write_text('{"messages": []}\n{"messages": []}\n')
    lit = dict(T_FN=900, INIT=str(init), INIT_SHA=TL.sha256_file(init / "adapter_model.safetensors"), INIT_MODE="peft_model", EXPECT_SHA=None,
               EXPECT_ROWS=None, CONFIG="c", DATA_SRC=str(rows), DATA_DST=str(tmp_path / "dst" / "rows.jsonl"), GATE="g",
               CKPT_ROOT=str(tmp_path / "out"), RUN_ROOT=str(tmp_path / "runs"))
    lit.update(kw)
    return lit, TL.sha256_file(rows)


def test_train_body_without_frozen_sha_checks_the_staged_copy(tmp_path):
    lit, sha = _lit(tmp_path)
    res = TL.train_body(1.0, "f" * 64, 2, lit=lit)
    assert res["error"] == "staged data sha/rows mismatch" and res["data"]["sha256"] == sha
    res = TL.train_body(2.0, sha, 3, lit=lit)
    assert res["error"] == "staged data sha/rows mismatch" and res["data"]["rows"] == 2
    (tmp_path / "out" / "checkpoint-1").mkdir(parents=True)
    res = TL.train_body(3.0, sha, 2, lit=lit)          # the staged copy passed; next refusal is the existing checkpoint
    assert res["data"]["ok"] and "already holds checkpoints" in res["error"]


def test_train_body_frozen_sha_still_refuses_for_arm_a(tmp_path):
    lit, sha = _lit(tmp_path, EXPECT_SHA="a" * 64, EXPECT_ROWS=2)
    assert "differ from the frozen" in TL.train_body(4.0, sha, 2, lit=lit)["error"]


@pytest.mark.parametrize("extra,want", [({"EFFECT_MIN": 0.02}, 0.02), ({}, 1e-3)])
def test_train_body_passes_effect_min_to_the_logprob_gate(tmp_path, monkeypatch, extra, want):
    lit, sha = _lit(tmp_path, **extra)
    seen = {}
    monkeypatch.setattr(FL, "run_guarded", lambda cmd, **kw: {"rc": 0, "tripped": False})
    monkeypatch.setattr(TL, "train_summary", lambda *a: {"adapter_dir": str(tmp_path / "out" / "checkpoint-12"), "lora_B": {"changed": True},
                                                         "gate_lines": []})

    def fake_check(adapter_dir, init, rows, n=2, effect_min=None):
        seen["effect_min"] = effect_min
        return {"adapter_effect_ok": effect_min < 0.03}
    monkeypatch.setattr(TL, "logprob_check", fake_check)
    res = TL.train_body(5.0, sha, 2, lit=lit)
    assert res["trained_ok"] and seen["effect_min"] == want
    assert res["adapter_effect_ok"] is True

"""CPU tests of the full-cap wrapper: the twin, the spend literals and that the cap-2048 argv is the manifest protocol.
The Modal file is read with ast (its literals and decorator timeouts), never imported, so modal is not needed."""
import ast, json, sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import fullcap_lib as L  # noqa: E402

MODAL_FILE = HERE / "modal_fullcap_eval.py"


def _modal_tree():
    return ast.parse(MODAL_FILE.read_text())


def _modal_literal(name):
    for node in _modal_tree().body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level literal in {MODAL_FILE.name}")


def _decorator_kwargs(fn_name):
    for node in _modal_tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    return {k.arg: ast.literal_eval(k.value) for k in d.keywords if k.arg is not None}
    raise AssertionError(f"{fn_name} has no decorator call")


T_FN = _modal_literal("T_FN")
DEADLINE_BY_CAP = _modal_literal("DEADLINE_BY_CAP")


def test_wrapper_twin_ok():
    twin = L.wrapper_twin()
    assert twin["ok"], json.dumps(twin["checks"], indent=1)
    assert set(twin["checks"]) == {"a_parse", "b_refuse", "c_guard_kills", "d_trip_spend", "e_turn_table", "f_stub_run"}


def test_spend_literals():
    assert (T_FN + 100) * L.RATE <= L.HARD_STOP_USD
    assert L.guard_trip_s() < T_FN
    assert DEADLINE_BY_CAP == {2048: 0}   # no deadline cuts an episode; 1,024/4,096 not launchable
    assert L.est_spend(L.guard_trip_s()) <= L.HARD_STOP_USD - 0.25
    assert set(DEADLINE_BY_CAP) <= set(L.ALLOWED_CAPS)


def test_decorator_timeouts_match_literals():
    assert _decorator_kwargs("remote_eval")["timeout"] == T_FN
    assert _decorator_kwargs("preflight")["timeout"] == 300
    assert _modal_literal("CKPT50") == json.loads((REPO / "competition/ckpt50/pins.json").read_text())["adapter"]["runtime_path"]


def test_adapter_sha_matches_pins():
    pins = json.loads((REPO / "competition/ckpt50/pins.json").read_text())
    want = next(f["sha256"] for f in pins["adapter"]["files"] if f["name"] == "adapter_model.safetensors")
    assert L.ADAPTER_SHA256 == want
    assert (pins["adapter"]["lora"]["r"], pins["adapter"]["lora"]["lora_alpha"]) == (L.ADAPTER_R, L.ADAPTER_ALPHA)


@pytest.mark.parametrize("cap", [4096, 512, 0, 3000])
def test_disallowed_cap_raises(cap):
    with pytest.raises(ValueError, match="4096 is held for Jerry"):
        L.build_eval_cmd(cap, 1, "/a", "/o")


def test_cap2048_argv_is_manifest_protocol(tmp_path):
    """Every protocol field equals eval_interp's default (the manifest eval_command) except the five this run sets on purpose."""
    ev = L.load_eval_interp()
    defaults = L.parse_eval_cmd([None, None], ev)
    cmd = L.build_eval_cmd(2048, DEADLINE_BY_CAP[2048], "/mnt/adapter", str(tmp_path / "out"))
    got = L.parse_eval_cmd(cmd, ev)
    changed = {"cap": 2048, "repeats": 1, "adapter": "/mnt/adapter", "deadline_s": float(DEADLINE_BY_CAP[2048]), "out": str(tmp_path / "out")}
    for field, value in changed.items():
        assert getattr(got, field) == value, field
    same = ["model", "revision", "seed", "target_seed_start", "n_targets", "rounds", "limit", "temperature", "top_p", "effort",
            "stop_frac", "attn", "loader", "backend", "dry_run"]
    for field in same:
        assert getattr(got, field) == getattr(defaults, field), field
    assert got.revision == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
    assert got.arms_list == ["base", "trained"] and got.seed == 0
    assert set(vars(got)) - set(changed) - set(same) == {"arms", "arms_list"}
    assert cmd[1] == L.EVAL_SCRIPT


def test_child_env_drops_overrides():
    env = L.child_env({"SEED": "5", "REPEATS": "3", "EVAL_OUT": "/x", "PATH": "/bin"})
    assert env == {"PATH": "/bin"}


def test_collect_outputs_records_missing(tmp_path):
    got = L.collect_outputs(tmp_path)
    assert got["metrics"] is None and len(got["missing"]) == 5

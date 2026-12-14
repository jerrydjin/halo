"""CPU tests of arm C Part 5 (CLOUD_SPEC_ARM_C.md): the cdev60 kind literals and its modal function, the adapter-root allow list and sha
check, the exact argv through the real eval_interp parser, the guarded body on a fake eval, and the dev60 verdict with arm "curric"
(prereg section 4 rule, missing seeds as failures, success by gate). No network, no modal, no torch; arms a/b's kinds stay unchanged."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

HERE = Path(__file__).resolve().parent
FSW = HERE.parent
REPO = FSW.parents[1]
ENV_DIR = REPO / "competition" / "interp_env"
sys.path[:0] = [str(HERE), str(FSW), str(ENV_DIR), str(REPO / "round2" / "fullcap")]
import full_eval_lib as E               # noqa: E402
import fullcap_lib as FL                # noqa: E402
import summarize_armc_dev60 as AC       # noqa: E402
import summarize_dagger_dev60 as DG     # noqa: E402
from toy import GATES                   # noqa: E402

MODAL_EVAL = HERE / "modal_armc_eval.py"
PROTOCOL = {"rounds": 4, "limit": 24, "cap": 2048, "temperature": 1.0, "top_p": 1.0, "effort": 0.1, "stop_frac": 0.9, "attn": "eager",
            "loader": "multimodal", "repeats": 1, "seed": 0, "deadline_s": 0.0, "backend": "hf", "dry_run": False}
FAKE_EVAL = """import json, os, sys
a = sys.argv[1:]; out = a[a.index('--out') + 1]
os.makedirs(out + '/trained/repeat0', exist_ok=True)
json.dump({'complete': True, 'arms': {'trained': {'score': 0, 'solved_total': 0, 'n_total': 30, 'buckets_total': {}}}}, open(out + '/metrics.json', 'w'))
json.dump([], open(out + '/trained/repeat0/records.json', 'w')); json.dump([], open(out + '/trained/repeat0/scored.json', 'w'))
"""


def _tree():
    return ast.parse(MODAL_EVAL.read_text())


def _timeout(fn_name):
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    return next(ast.literal_eval(k.value) for k in d.keywords if k.arg == "timeout")
    raise AssertionError(f"no decorated {fn_name}")


def _modal_eval_module():
    """Import modal_armc_eval with a stand-in `modal` (decorators become mocks; check_args stays real)."""
    with mock.patch.dict(sys.modules, {"modal": mock.MagicMock()}):
        sys.modules.pop("modal_armc_eval", None)
        import modal_armc_eval as M   # noqa: PLC0415 - needs the stand-in modal above
    return M


# ---------------------------------------------------------------- literals
def test_cdev60_literals_and_arms_ab_unchanged():
    assert E.ARMC_KINDS == {"cdev60": {"adapter": "armc", "arms": "trained", "blocks": ((20000, 30), (20060, 30)), "t_fn": 2900, "cap_usd": 4.25}}
    assert E.ARMC_ROOTS == ("/mnt/halo/checkpoints/interp-armc-s1-lora", "/mnt/halo/checkpoints/interp-armc-s2-lora",
                            "/mnt/halo/checkpoints/interp-armc-s3-lora")
    assert set(E.ALL_KINDS) == set(E.KINDS) | set(E.DAGGER_KINDS) and "cdev60" not in E.ALL_KINDS
    assert E.require_kind("cdev60") is E.ARMC_KINDS["cdev60"] and E.require_kind("dagdev60") is E.ALL_KINDS["dagdev60"]
    with pytest.raises(ValueError, match="cdev60"):
        E.require_kind("nope")
    assert round(E.worst_case_usd("cdev60"), 4) == 4.242 and E.worst_case_usd("cdev60") <= 4.25 <= 10.0
    assert E.guard_trip_s("cdev60") < 2900 and FL.est_spend(E.guard_trip_s("cdev60")) <= 4.25 - 0.25
    assert E.script_for("cdev60") == E.EVAL_SCRIPT and E.skip_rest_by_rule(E.require_kind("cdev60"), 0, 1) is False
    M = _modal_eval_module()
    assert M.T_FN == {"cdev60": 2900} == {"cdev60": _timeout("eval_cdev60")} and M.KIND == "cdev60"


def test_cdev60_argv_parses_to_the_protocol(tmp_path, monkeypatch):
    for k in ("SEED", "REPEATS", "EVAL_OUT"):
        monkeypatch.delenv(k, raising=False)
    for start, n in E.ARMC_KINDS["cdev60"]["blocks"]:
        cmd = E.build_eval_cmd("cdev60", "/mnt/adapter", start, n, str(tmp_path / "o"))
        assert cmd[1] == E.EVAL_SCRIPT
        a = FL.parse_eval_cmd(cmd)
        for k, v in PROTOCOL.items():
            assert getattr(a, k) == v, k
        assert (a.target_seed_start, a.n_targets, a.adapter, a.arms_list) == (start, n, "/mnt/adapter", ["trained"])
    with pytest.raises(ValueError):
        E.build_eval_cmd("cdev60", "/a", 20030, 30, "/o")


# ---------------------------------------------------------------- adapters + body
def _fake_stage(tmp_path, stage=2):
    root = tmp_path / f"interp-armc-s{stage}-lora"
    for n in (10, 27):
        d = root / f"checkpoint-{n}"; d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32})); (d / "adapter_model.safetensors").write_bytes(b"w%d" % n)
    fake = tmp_path / "fake_eval.py"; fake.write_text(FAKE_EVAL)
    return root, fake, FL.file_sha256(root / "checkpoint-27" / "adapter_model.safetensors")


def test_adapter_root_allow_list_and_sha(tmp_path):
    root, _, sha = _fake_stage(tmp_path)
    other, _, other_sha = _fake_stage(tmp_path / "x", 3)
    allowed = (str(root),)
    rep = E.resolve_adapter("cdev60", sha, adapter_root=str(root), armc_roots=allowed)
    assert rep["ok"] and rep["dir"] == str(root / "checkpoint-27") and rep["kind_adapter"] == "armc"
    assert not E.resolve_adapter("cdev60", "", adapter_root=str(root), armc_roots=allowed)["ok"]
    assert not E.resolve_adapter("cdev60", "0" * 64, adapter_root=str(root), armc_roots=allowed)["ok"]
    refused = E.resolve_adapter("cdev60", other_sha, adapter_root=str(other), armc_roots=allowed)   # a valid adapter outside the list
    assert not refused["ok"] and "not one of" in refused["errors"][0]
    assert not E.resolve_adapter("cdev60", sha, sft_root=root, dagger_root=root, armc_roots=allowed)["ok"]   # no root given: never falls back
    assert not E.resolve_adapter("cdev60", sha, adapter_root=str(root))["ok"]   # default list: only the three /mnt/halo stage roots


def test_eval_body_runs_both_cdev60_blocks(tmp_path):
    root, fake, sha = _fake_stage(tmp_path)
    res = E.eval_body("cdev60", 5.0, sha, run_root=tmp_path / "runs", eval_script=str(fake), launcher=str(fake), tmp_root=tmp_path / "t",
                      adapter_root=str(root), armc_roots=(str(root),))
    assert res["complete"] and [b["start"] for b in res["blocks"]] == [20000, 20060] and "skipped_by_rule" not in res
    on_disk = json.loads((tmp_path / "runs" / "eval_cdev60_5" / "result.json").read_text())
    assert on_disk["adapter_sha256"] == sha and on_disk["adapter"]["dir"] == str(root / "checkpoint-27") and on_disk["launcher_sha256"] is None
    bad = E.eval_body("cdev60", 6.0, sha, run_root=tmp_path / "runs", eval_script=str(fake), launcher=str(fake), adapter_root=str(root))
    assert bad["error"].startswith("adapter check failed") and bad["blocks"] == []


def test_preflight_body_and_modal_arg_checks(tmp_path):
    root, fake, sha = _fake_stage(tmp_path)
    rep = E.preflight_body("cdev60", True, sha, eval_script=str(fake), launcher=str(fake), adapter_root=str(root), armc_roots=(str(root),))
    assert rep["adapter"]["ok"] and [d["rc"] for d in rep["dry_runs"]] == [0, 0]
    assert rep["literals"]["ADAPTER_ROOT"] == str(root) and rep["literals"]["spec"]["t_fn"] == 2900
    assert E.preflight_body("cdev60", True, "", eval_script=str(fake), launcher=str(fake), adapter_root=str(root),
                            armc_roots=(str(root),))["ok"] is False
    M = _modal_eval_module()
    assert M.check_args(E.ARMC_ROOTS[2], "a" * 64) is E.ARMC_KINDS["cdev60"]
    M.check_args(E.ARMC_ROOTS[0], "", require_sha=False)
    with pytest.raises(ValueError, match="expect-sha"):
        M.check_args(E.ARMC_ROOTS[0], "")
    with pytest.raises(ValueError, match="adapter-root"):
        M.check_args("/mnt/halo/checkpoints/interp-fullswing-dagger-lora", "a" * 64)


# ---------------------------------------------------------------- verdict
def test_gate_and_success_by_gate():
    assert all(AC.gate_of(s) == GATES[s % 3] for s in DG.DEV60)
    facts = [{"seed": 20000, "success": True, "finish": True, "comps_ok": True}, {"seed": 20003, "success": False, "finish": True, "comps_ok": True},
             {"seed": 20001, "success": False, "finish": False, "comps_ok": False}, {"seed": 20002, "success": True, "finish": True, "comps_ok": False}]
    assert [AC.gate_of(s) for s in (20000, 20001, 20002, 20003)] == ["AND_NOT", "AND", "OR", "AND_NOT"]
    assert AC.success_by_gate(facts) == {"AND": {"n": 1, "success": 0, "finish": 0, "comps_ok": 0},
                                         "OR": {"n": 1, "success": 1, "finish": 1, "comps_ok": 0},
                                         "AND_NOT": {"n": 2, "success": 1, "finish": 2, "comps_ok": 2}}


def test_empty_cdev60_run_counts_every_seed_against(tmp_path):
    v = AC.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path)
    d = v["dev60"]
    assert set(d) == {"base", "ckpt50", "curric"} and "dagger" not in json.dumps(v)
    assert (d["base"]["success"], d["base"]["finish"], d["ckpt50"]["success"], d["ckpt50"]["finish"]) == (4, 54, 3, 56)
    assert d["curric"]["missing"] == 60 and d["curric"]["success"] == 0 and not v["rule"]["dev_winner"]
    assert v["verdict"] == "STOP arm C: no L3 guard, no screen" and v["sources"]["cdev60"] == str(tmp_path)
    assert v["rule"]["thresholds"]["cwf_floor"] == DG.CWF_FLOOR_PREREG and set(v["mcnemar_report_only"]) == {"curric_vs_base", "curric_vs_ckpt50"}
    g = v["success_by_gate"]
    assert all(sum(r["n"] for r in g[a].values()) == 60 for a in AC.ARMS) and sum(r["success"] for r in g["base"].values()) == 4
    assert sum(r["success"] for r in g["ckpt50"].values()) == 3 and g["curric"]["OR"] == {"n": 20, "success": 0, "finish": 0, "comps_ok": 0}
    with pytest.raises(FileNotFoundError, match="--cdev60"):
        AC.summarize(DG.SD.E6371479, DG.DEV30NEW, tmp_path / "nope")


def _stub_eval(out, start, n):
    env = {k: v for k, v in os.environ.items() if k not in ("SEED", "REPEATS", "EVAL_OUT")}
    r = subprocess.run([sys.executable, str(ENV_DIR / "eval_interp.py"), "--backend", "stub", "--arms", "trained", "--target-seed-start", str(start),
                        "--n-targets", str(n), "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", str(out)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-2000:]


def test_end_to_end_full_run_and_main(tmp_path):
    run = tmp_path / "eval_cdev60_1"
    _stub_eval(run / "block0_20000", 20000, 30); _stub_eval(run / "block1_20060", 20060, 30)
    out = tmp_path / "v"
    assert AC.main(["--cdev60", str(run), "--out-dir", str(out)]) == 0
    v = json.loads((out / "ARMC_DEV60_VERDICT.json").read_text())
    c = v["dev60"]["curric"]
    assert c["missing"] == 0 and v["rule"]["dev_winner"] and v["verdict"].startswith("DEV WINNER")
    assert sum(r["success"] for r in v["success_by_gate"]["curric"].values()) == c["success"]
    md = (out / "ARMC_DEV60_VERDICT.md").read_text()
    assert md.startswith("# FULL dev60 verdict, arm C curriculum GRPO from ckpt-50") and "| curric | dev60 |" in md
    assert "| arm | AND | OR | AND_NOT |" in md and "success curric-only" in md and "dagger" not in md

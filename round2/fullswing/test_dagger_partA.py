"""CPU tests of arm (b) Part A (CLOUD_SPEC_DAGGER.md): the dagsample / dagdev60 kind literals, their modal functions and timeouts, the launcher
use and its lifted seed range, the exact argv through the real eval_interp parser, the dagger adapter resolution and the prereg early-stop rule.
No network, no modal import, no torch; arm (a)'s kinds are checked to be unchanged."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "competition" / "interp_env"), str(REPO / "round2" / "fullcap")]
import full_eval_lib as E             # noqa: E402
import eval_interp_anyseed as AS      # noqa: E402
import fsw_train_lib as TL            # noqa: E402
import fullcap_lib as FL              # noqa: E402

EVAL_MODAL = HERE / "modal_full_eval.py"
DAG = ("dagsample", "dagdev60")
PROTOCOL = {"rounds": 4, "limit": 24, "cap": 2048, "temperature": 1.0, "top_p": 1.0, "effort": 0.1, "stop_frac": 0.9, "attn": "eager",
            "loader": "multimodal", "repeats": 1, "seed": 0, "deadline_s": 0.0, "backend": "hf", "dry_run": False}


def _tree():
    return ast.parse(EVAL_MODAL.read_text())


def _literal(name):
    for node in _tree().body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level literal")


def _timeout(fn_name):
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for d in node.decorator_list:
                if isinstance(d, ast.Call):
                    return next(ast.literal_eval(k.value) for k in d.keywords if k.arg == "timeout")
    raise AssertionError(f"no decorated {fn_name}")


def test_arm_a_kinds_unchanged():
    assert E.KINDS == {
        "dev30new": {"adapter": "ckpt50", "arms": "base,trained", "blocks": ((20060, 30),), "t_fn": 2000, "cap_usd": 2.97},
        "sftdev60": {"adapter": "sft", "arms": "trained", "blocks": ((20000, 30), (20060, 30)), "t_fn": 3300, "cap_usd": 4.81},
        "screen": {"adapter": "sft", "arms": "base,trained", "blocks": ((510000, 100),), "t_fn": 6500, "cap_usd": 9.34}}
    assert _literal("T_FN") == {"dev30new": 2000, "sftdev60": 3300, "screen": 6500}
    assert AS.SCREEN_RANGE == (500000, 510100) and E.script_for("sftdev60") == E.EVAL_SCRIPT and E.script_for("screen") == E.LAUNCHER


def test_dagger_kind_literals():
    s, d = E.DAGGER_KINDS["dagsample"], E.DAGGER_KINDS["dagdev60"]
    assert (s["adapter"], s["arms"], s["blocks"], s["t_fn"], s["cap_usd"]) == ("ckpt50", "trained", ((610013, 60),), 1500, 2.27)
    assert (d["adapter"], d["arms"], d["blocks"], d["t_fn"], d["cap_usd"]) == ("dagger", "trained", ((20000, 30), (20060, 30)), 2900, 4.25)
    assert d["early_stop_min_success"] == 8 and "early_stop_min_success" not in s
    assert E.DAGGER_ROOT == "/mnt/halo/checkpoints/interp-fullswing-dagger-lora"
    t_fn = _literal("DAGGER_T_FN")
    assert t_fn == {"dagsample": 1500, "dagdev60": 2900}
    for kind in DAG:
        spec = E.require_kind(kind)
        assert E.worst_case_usd(kind) <= spec["cap_usd"] <= 10.0 and spec["cap_usd"] - E.worst_case_usd(kind) < 0.01, kind
        assert t_fn[kind] == spec["t_fn"] == _timeout(f"eval_{kind}")
        assert E.guard_trip_s(kind) < spec["t_fn"] and FL.est_spend(E.guard_trip_s(kind)) <= spec["cap_usd"] - 0.25
    assert round(E.worst_case_usd("dagsample"), 4) == 2.2624 and round(E.worst_case_usd("dagdev60"), 4) == 4.242
    funcs = next(n for n in _tree().body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "FUNCS")
    assert {ast.literal_eval(k): v.id for k, v in zip(funcs.value.keys, funcs.value.values)}["dagdev60"] == "eval_dagdev60"
    assert set(E.ALL_KINDS) == set(E.KINDS) | set(DAG) and not set(E.KINDS) & set(DAG)


def test_launcher_use():
    assert E.script_for("dagsample") == E.LAUNCHER and E.script_for("dagdev60") == E.EVAL_SCRIPT
    assert E.build_eval_cmd("dagsample", "/a", 610013, 60, "/o")[1] == E.LAUNCHER
    assert E.build_eval_cmd("dagdev60", "/a", 20060, 30, "/o")[1] == E.EVAL_SCRIPT
    with pytest.raises(ValueError):
        E.build_eval_cmd("dagsample", "/a", 610012, 60, "/o")
    with pytest.raises(ValueError):
        E.build_eval_cmd("dagdev60", "/a", 20030, 30, "/o")


@pytest.mark.parametrize("kind", DAG)
def test_dagger_argv_parses_to_the_protocol(kind, tmp_path, monkeypatch):
    for k in ("SEED", "REPEATS", "EVAL_OUT"):
        monkeypatch.delenv(k, raising=False)
    spec = E.require_kind(kind)
    for start, n in spec["blocks"]:
        cmd = E.build_eval_cmd(kind, "/mnt/adapter", start, n, str(tmp_path / "o"))
        assert cmd[cmd.index("--cap") + 1] == "2048" and cmd[cmd.index("--backend") + 1] == "hf"
        a = AS.parse(cmd[2:]) if kind == "dagsample" else FL.parse_eval_cmd(cmd)
        for k, v in PROTOCOL.items():
            assert getattr(a, k) == v, (kind, k)
        assert (a.target_seed_start, a.n_targets, a.adapter, a.arms_list) == (start, n, "/mnt/adapter", ["trained"])


def test_launcher_lifts_exactly_the_dagsample_block(tmp_path, monkeypatch):
    for k in ("SEED", "REPEATS"):
        monkeypatch.delenv(k, raising=False)
    ev = AS.load_eval_interp()
    common = ["--adapter", "/a", "--arms", "trained"] + E.PROTOCOL_ARGV + ["--out", str(tmp_path / "o")]
    a = AS.parse(["--target-seed-start", "610013", "--n-targets", "60"] + common, ev)
    assert ev.protocol(a)["target_seeds"] == [610013, 610072]
    for bad in (("610012", "60"), ("610013", "61"), ("610014", "60"), ("600000", "60"), ("610073", "1")):
        with pytest.raises(SystemExit):
            AS.parse(["--target-seed-start", bad[0], "--n-targets", bad[1]] + common, ev)


def test_launcher_stub_run_at_610013(tmp_path):
    out = tmp_path / "stub"
    env = {k: v for k, v in os.environ.items() if k not in ("SEED", "REPEATS", "EVAL_OUT")}
    r = subprocess.run([sys.executable, str(HERE / "eval_interp_anyseed.py"), "--backend", "stub", "--target-seed-start", "610013", "--n-targets", "2",
                        "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", str(out)], capture_output=True, text=True,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert json.loads((out / "metrics.json").read_text())["protocol"]["target_seeds"] == [610013, 610014]


# ---------------------------------------------------------------- adapters + body
FAKE_EVAL = """import json, os, sys
a = sys.argv[1:]; out = a[a.index('--out') + 1]; start = int(a[a.index('--target-seed-start') + 1])
solved = int(os.environ.get('FAKE_SOLVED', '0'))
os.makedirs(out + '/trained/repeat0', exist_ok=True)
json.dump({'complete': True, 'arms': {'trained': {'score': 0, 'solved_total': solved, 'n_total': 30, 'buckets_total': {}}}}, open(out + '/metrics.json', 'w'))
json.dump([], open(out + '/trained/repeat0/records.json', 'w')); json.dump([], open(out + '/trained/repeat0/scored.json', 'w'))
"""


def _fake_dagger(tmp_path):
    root = tmp_path / "dagger"
    for n in (6, 12):
        d = root / f"checkpoint-{n}"; d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32})); (d / "adapter_model.safetensors").write_bytes(b"w%d" % n)
    fake = tmp_path / "fake_eval.py"; fake.write_text(FAKE_EVAL)
    return root, fake, TL.sha256_file(root / "checkpoint-12" / "adapter_model.safetensors")


def test_dagger_adapter_needs_expect_sha_and_newest_checkpoint(tmp_path):
    root, _, sha = _fake_dagger(tmp_path)
    rep = E.resolve_adapter("dagdev60", sha, sft_root=tmp_path / "nope", dagger_root=root)
    assert rep["ok"] and rep["dir"] == str(root / "checkpoint-12") and rep["kind_adapter"] == "dagger"
    assert not E.resolve_adapter("dagdev60", "", dagger_root=root)["ok"]
    assert not E.resolve_adapter("dagdev60", "0" * 64, dagger_root=root)["ok"]
    assert not E.resolve_adapter("dagdev60", sha, sft_root=root, dagger_root=tmp_path / "nope")["ok"]   # never falls back to the SFT root


def test_skip_rule():
    spec = E.require_kind("dagdev60")
    assert not E.skip_rest_by_rule(spec, 0, 30)                 # 0 + 30 >= 8: the prereg rule cannot trigger with 30 seeds left
    assert E.skip_rest_by_rule({"early_stop_min_success": 8}, 0, 7) and not E.skip_rest_by_rule({"early_stop_min_success": 8}, 1, 7)
    assert not E.skip_rest_by_rule(spec, 0, 0) and not E.skip_rest_by_rule(E.require_kind("sftdev60"), 0, 1)


def test_eval_body_runs_both_dagdev60_blocks(tmp_path):
    root, fake, sha = _fake_dagger(tmp_path)
    res = E.eval_body("dagdev60", 5.0, sha, run_root=tmp_path / "runs", dagger_root=root, eval_script=str(fake), launcher=str(fake),
                      tmp_root=tmp_path / "t")
    assert res["complete"] and [b["start"] for b in res["blocks"]] == [20000, 20060] and "skipped_by_rule" not in res
    on_disk = json.loads((tmp_path / "runs" / "eval_dagdev60_5" / "result.json").read_text())
    assert on_disk["adapter_sha256"] == sha and on_disk["launcher_sha256"] is None
    assert (tmp_path / "runs" / "eval_dagdev60_5" / "block1_20060" / "trained" / "repeat0" / "records.json").is_file()


@pytest.mark.parametrize("solved,skipped", [(0, True), (1, False)])
def test_eval_body_skips_block2_by_rule(tmp_path, monkeypatch, solved, skipped):
    root, fake, sha = _fake_dagger(tmp_path)
    monkeypatch.setitem(E.DAGGER_KINDS, "dagdev60", {**E.DAGGER_KINDS["dagdev60"], "early_stop_min_success": 31})
    monkeypatch.setitem(E.ALL_KINDS, "dagdev60", E.DAGGER_KINDS["dagdev60"])
    monkeypatch.setenv("FAKE_SOLVED", str(solved))
    res = E.eval_body("dagdev60", 6.0, sha, run_root=tmp_path / "runs", dagger_root=root, eval_script=str(fake), launcher=str(fake),
                      tmp_root=tmp_path / "t")
    on_disk = json.loads((tmp_path / "runs" / "eval_dagdev60_6" / "result.json").read_text())
    assert res["complete"] and on_disk["complete"]
    if skipped:
        assert len(res["blocks"]) == 1 and on_disk["skipped_by_rule"] == {
            "after_block": "block0_20000", "solved_so_far": 0, "seeds_left": 30, "min_success": 31, "skipped_blocks": ["block1_20060"]}
    else:
        assert len(res["blocks"]) == 2 and "skipped_by_rule" not in on_disk


def test_dagsample_body_uses_launcher_and_pinned_ckpt50(tmp_path):
    _, fake, _ = _fake_dagger(tmp_path)
    bad = E.eval_body("dagsample", 7.0, run_root=tmp_path / "runs", ckpt50=str(tmp_path / "nope"), eval_script=str(fake), launcher=str(fake))
    assert bad["error"].startswith("adapter check failed") and bad["script"] == str(fake) and bad["launcher_sha256"] == TL.sha256_file(fake)


def test_preflight_without_adapter_checks_literals_only(tmp_path):
    root, fake, _ = _fake_dagger(tmp_path)
    rep = E.preflight_body("dagdev60", False, "", eval_script=str(fake), launcher=str(fake), dagger_root=tmp_path / "nope")
    assert not rep["adapter"]["ok"] and [d["rc"] for d in rep["dry_runs"]] == [0, 0]
    assert rep["literals"]["spec"]["blocks"] == [[20000, 30], [20060, 30]] and str(rep["literals"]["DAGGER_ROOT"]) == str(tmp_path / "nope")
    req = E.preflight_body("dagdev60", True, "", eval_script=str(fake), launcher=str(fake), dagger_root=tmp_path / "nope")
    assert req["ok"] is False
    assert E.preflight_body("nope")["ok"] is False

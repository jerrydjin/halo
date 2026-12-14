"""Tests for arm A2's training wiring (fs-grpo-a2-from-ckpt50.yaml, modal_preflight_train.py, run_tiny_fs_grpo.py), its eval kinds dev60a2 and
screen_a2 (modal_fs_eval.py) and its pick rule (dev_pick_a2.py). CPU, no network; the tiny-trainer and Halo-parse tests skip without torch/transformers."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_pick_a2 as DP  # noqa: E402
import fs_common as F  # noqa: E402
import fs_eval_stage as S  # noqa: E402
import fs_offline_grpo as W  # noqa: E402
import modal_fs_eval as E  # noqa: E402
import modal_preflight_train as M  # noqa: E402


# ---------------------------------------------------------------- config
def test_a2_config_is_r2_plus_the_prereg_diffs():
    r2 = yaml.safe_load((HERE / "configs" / M.ARMS["grpo_r2"]).read_text())
    a2 = yaml.safe_load((HERE / "configs" / M.ARMS["grpo_a2"]).read_text())
    diff = {k: (r2.get(k), a2.get(k)) for k in set(r2) | set(a2) if r2.get(k) != a2.get(k)}
    assert diff == {"learning_rate": (1e-4, 5e-5), "max_steps": (50, 40), "save_steps": (10, 20), "save_total_limit": (2, 3),
                    "max_completion_length": (2048, 4096),
                    "output_dir": ("checkpoints/interp-pivot-fs-grpo_r2-lora", "checkpoints/interp-pivot-fs-grpo_a2-lora")}
    assert a2["max_steps"] % a2["save_steps"] == 0 and a2["max_steps"] // a2["save_steps"] == 2 <= a2["save_total_limit"]   # checkpoint-20 and -40 survive
    assert (a2["policy_gradient_formulation"], a2["max_prompt_length"]) == M.CFG_OBJECTIVE["grpo_a2"] == ("prob_weighted", 2048)
    assert a2["init_adapter"] == M.GRPO50_ADAPTER and a2["lr_scheduler_type"] == "cosine" and a2["warmup_steps"] == 3
    head = (HERE / "configs" / M.ARMS["grpo_a2"]).read_text().split("init_adapter:")[0]
    assert "PREREG_GRPO_A2.md" in head and all(w in head for w in ("5.0e-05", "max_steps 50 -> 40", "save_steps 10 -> 20", "4096", "grpo_a2-lora"))


def test_a2_config_parses_with_halo(tmp_path):
    clean, popped = W.strip_config(HERE / "configs" / M.ARMS["grpo_a2"], tmp_path)
    assert popped == {"init_adapter": M.GRPO50_ADAPTER} and "init_adapter" not in clean.read_text()
    pytest.importorskip("torch"); pytest.importorskip("transformers"); pytest.importorskip("datasets")
    sys.path.insert(0, str(F.REPO)); pytest.importorskip("halo.configs.grpo_offline")
    (sa, cfg, mc, pa), _ = W.parse_config(HERE / "configs" / M.ARMS["grpo_a2"])
    assert (cfg.policy_gradient_formulation, cfg.max_prompt_length, cfg.max_completion_length) == ("prob_weighted", 2048, 4096)
    assert cfg.learning_rate == 5e-5 and cfg.max_steps == 40 and cfg.save_steps == 20 and cfg.save_total_limit >= 2 and mc.lora_r == 16


# ---------------------------------------------------------------- train wiring
def test_a2_arm_wiring():
    assert M.dkey("grpo_a2") == "a2" and M.dkey("grpo_r2") == "r2" and "grpo_a2" in M.INIT_ARMS
    assert M.DATA_LOCAL["a2"] == HERE / "data" / "a2_groups.jsonl" and M.DATA_IMG["a2"] == "/workspace/fs_data/a2_groups.jsonl"
    assert M.A2_EXPECT_LOCAL == HERE / "data" / "a2_groups_expect.json"
    assert (M.T_FN_A2, M.DL_A2) == (1200, 1188) and (M.T_FN, M.DL) == (980, 968) and (M.T_FN_C, M.DL_C) == (890, 878)
    assert M.stage_limits("a2") == (1200, 1188) and M.stage_limits("r2") == M.stage_limits("groups") == (980, 968) and M.stage_limits("combined") == (890, 878)
    assert round((M.T_FN_A2 + 100) * 0.001414, 2) == 1.84                       # prereg section 6 cap


def test_a2_expect_absent_is_a_clear_refusal(tmp_path, monkeypatch):
    assert M.load_a2_expect(tmp_path / "none.json") is None
    monkeypatch.delitem(M.EXPECT, "a2", raising=False)
    with pytest.raises(AssertionError, match="build_a2_groups.py"):
        M.gpu_stage_body(0.0, "grpo_a2", "x" * 64, 300)
    (tmp_path / "e.json").write_text(json.dumps({"sha256": "ab" * 32, "rows": 321}))
    assert M.load_a2_expect(tmp_path / "e.json") == ("ab" * 32, 321)
    monkeypatch.setitem(M.EXPECT, "a2", ("ab" * 32, 321))
    with pytest.raises(AssertionError, match="frozen"):
        M.gpu_stage_body(0.0, "grpo_a2", "cd" * 32, 321)                       # a sha other than the frozen one is refused


def test_a2_expect_matches_the_data_when_built():
    p = M.A2_EXPECT_LOCAL
    if not p.is_file():
        assert "a2" not in M.EXPECT; pytest.skip("a2 groups not built yet (build_a2_groups.py runs after the a2sample launch)")
    raw = M.DATA_LOCAL["a2"].read_bytes()
    assert M.EXPECT["a2"] == (hashlib.sha256(raw).hexdigest(), raw.count(b"\n"))
    rows = F.read_jsonl(M.DATA_LOCAL["a2"])
    assert all(2 <= len(r["completions"]) == len(r["rewards"]) <= 4 and set(r["rewards"]) == {0.0, 1.0} for r in rows)
    assert all(340000 <= r["meta"]["seed"] <= 399999 for r in rows) and F.check_seeds(r["meta"]["seed"] for r in rows) == len(rows)


def import_copy(tmp_path, monkeypatch, img_expect):
    """modal_preflight_train imported as the container runs it: from a directory with no data/ (HERE=/root there), with A2_EXPECT_IMG pointed at
    img_expect (the image copy); modal absent so only the module body runs."""
    root = tmp_path / "root"; root.mkdir()
    src = (HERE / "modal_preflight_train.py").read_text(); lit = '"/code/data/a2_groups_expect.json"'
    assert src.count(lit) == 1
    (root / "modal_preflight_train.py").write_text(src.replace(lit, repr(str(img_expect))))
    monkeypatch.setitem(sys.modules, "modal", None)
    spec = importlib.util.spec_from_file_location("mpt_container_copy", root / "modal_preflight_train.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.HERE == root and not (root / "data").exists() and not mod.A2_EXPECT_LOCAL.exists()
    return mod


def test_a2_expect_loaded_from_the_image_path_in_the_container(tmp_path, monkeypatch):
    img = tmp_path / "code" / "data" / "a2_groups_expect.json"; img.parent.mkdir(parents=True)
    img.write_text(json.dumps({"sha256": "ab" * 32, "rows": 249}))
    mod = import_copy(tmp_path, monkeypatch, img)
    assert mod.EXPECT["a2"] == ("ab" * 32, 249) == mod.require_expect("a2") == mod.require_expect(mod.dkey("grpo_a2"))
    with pytest.raises(AssertionError, match="frozen"):
        mod.gpu_stage_body(0.0, "grpo_a2", "cd" * 32, 249)                              # the entrypoint's values are checked, never adopted


def test_a2_expect_absent_everywhere_refuses(tmp_path, monkeypatch):
    mod = import_copy(tmp_path, monkeypatch, tmp_path / "code" / "data" / "a2_groups_expect.json")
    assert "a2" not in mod.EXPECT and mod.load_a2_expect() is None
    for f in (lambda: mod.require_expect("a2"), lambda: mod.gpu_stage_body(0.0, "grpo_a2", "ab" * 32, 249)):
        with pytest.raises(AssertionError, match="build_a2_groups.py"):
            f()
    assert mod.expect_report("grpo_a2", str(tmp_path / "none.jsonl"))["ok"] is False


def test_a2_expect_local_copy_wins_and_is_mounted(tmp_path):
    loc, img = tmp_path / "loc.json", tmp_path / "img.json"
    loc.write_text(json.dumps({"sha256": "ab" * 32, "rows": 1})); img.write_text(json.dumps({"sha256": "cd" * 32, "rows": 2}))
    assert M.load_a2_expect(loc, img) == ("ab" * 32, 1) and M.load_a2_expect(tmp_path / "none.json", img) == ("cd" * 32, 2)
    assert M.A2_EXPECT_IMG == "/code/data/a2_groups_expect.json"
    if M.A2_EXPECT_LOCAL.is_file():                                                     # mounted (and so sha-checked by the preflight) whenever built
        assert M.mounted_files()[str(M.A2_EXPECT_LOCAL)] == M.A2_EXPECT_IMG and M.A2_EXPECT_IMG in M.local_shas()


def test_expect_report_checks_the_dataset_against_the_frozen_values(tmp_path, monkeypatch):
    ds = tmp_path / "a2.jsonl"; ds.write_bytes(b'{"a": 1}\n{"a": 2}\n')
    good = (hashlib.sha256(ds.read_bytes()).hexdigest(), 2)
    monkeypatch.setitem(M.EXPECT, "a2", good)
    assert M.expect_report("grpo_a2", str(ds)) == {"key": "a2", "frozen_sha": good[0], "frozen_rows": 2, "present": True, "sha_match": True,
                                                   "rows_match": True, "ok": True}
    monkeypatch.setitem(M.EXPECT, "a2", ("0" * 64, 2)); assert M.expect_report("grpo_a2", str(ds))["sha_match"] is False
    monkeypatch.setitem(M.EXPECT, "a2", (good[0], 3)); assert M.expect_report("grpo_a2", str(ds))["ok"] is False
    monkeypatch.setitem(M.EXPECT, "a2", good); assert M.expect_report("grpo_a2", str(tmp_path / "none.jsonl"))["ok"] is False
    monkeypatch.delitem(M.EXPECT, "a2")
    r = M.expect_report("grpo_a2", str(ds)); assert r["ok"] is False and "build_a2_groups.py" in r["error"]


def all_ok_report():
    return {"ok": True, "sha_ok": True, "dataset": {"ok": True}, "expect": {"ok": True}, "patches": {"ok": True}, "config_parse": {"grpo_a2": {"ok": True}},
            "grpo50_adapter": {"ok": True}, "adapter_keycheck": {"ok": True}, "stage_twin": {"ok": True}, "tiny_trainer": {"ok": True}}


def test_preflight_gate_includes_the_expect_check():
    assert M.preflight_ok(all_ok_report(), "grpo_a2") is True
    for bad in ({"ok": False}, {"ok": False, "error": "absent"}, {}):
        rep = all_ok_report(); rep["expect"] = bad
        assert M.preflight_ok(rep, "grpo_a2") is False
    body = ast.unparse(next(n for n in ast.walk(ast.parse((HERE / "modal_preflight_train.py").read_text()))
                            if isinstance(n, ast.FunctionDef) and n.name == "preflight_body"))
    assert "rep['expect'] = expect_report(arm, ds_img)" in body and "rep['ok'] = preflight_ok(rep, arm)" in body


def test_preflight_body_runs_the_expect_check(tmp_path, monkeypatch):
    """preflight_body itself (container-only modules stubbed): its report carries the GPU stage's expect check and its gate fails without it."""
    ok = lambda *a, **k: {"ok": True}  # noqa: E731
    stubs = {"pivot_modal_lib": types.SimpleNamespace(preflight_report=ok), "fs_stage": types.SimpleNamespace(check_adapter_dir=ok, stage_twin=ok),
             "adapter_keycheck": types.SimpleNamespace(check=ok), "run_tiny_fs_grpo": types.SimpleNamespace(main=ok)}
    for k, v in stubs.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for k in ("PIVOT_REPO_ROOT", "PIVOT_MODAL_DIR", "PIVOT_TOKDIR", "FS_CFG_DIR", "PIVOT_GATE_CFG"):
        monkeypatch.setenv(k, "")
    rows = variable_rows(); ds = tmp_path / "a2.jsonl"; F.write_jsonl(ds, rows)
    monkeypatch.setitem(M.DATA_IMG, "a2", str(ds))
    monkeypatch.setitem(M.EXPECT, "a2", (hashlib.sha256(ds.read_bytes()).hexdigest(), len(rows)))
    rep = M.preflight_body({str(ds): F.sha256_file(ds)}, "grpo_a2")
    assert rep["expect"]["ok"] is True and rep["dataset"]["ok"] is True and rep["ok"] == M.preflight_ok(rep, "grpo_a2")
    monkeypatch.delitem(M.EXPECT, "a2")
    rep = M.preflight_body({str(ds): F.sha256_file(ds)}, "grpo_a2")
    assert rep["expect"]["ok"] is False and "build_a2_groups.py" in rep["expect"]["error"] and rep["dataset"]["ok"] is True and rep["ok"] is False


def test_a2_launch_deadline_and_function():
    tree = ast.parse((HERE / "modal_preflight_train.py").read_text())
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    src = ast.unparse(main)
    assert "if key == 'a2':\n        want = DL_A2" in src and "'a2': remote_fs_train_a2" in src and "require_expect(key)" in src
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "remote_fs_train_a2")
    kw = {k.arg: ast.unparse(k.value) for k in fn.decorator_list[0].keywords if k.arg}
    assert kw["timeout"] == "T_FN_A2" and kw["gpu"] == "'H200'"
    for name, t in (("remote_fs_train", "T_FN"), ("remote_fs_train_c", "T_FN_C")):           # the other arms keep their limits
        f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        assert {k.arg: ast.unparse(k.value) for k in f.decorator_list[0].keywords if k.arg}["timeout"] == t


def test_a2_tiny_runner_arm():
    src = (HERE / "run_tiny_fs_grpo.py").read_text()
    assert '"grpo_a2": "fs-grpo-a2-from-ckpt50.yaml"' in src and src.count('"ansstop50", "grpo_r2") + ("grpo_a2",)') == 3


def variable_rows(n=3):
    """Real pre-rendered round-2 rows cut to 2, 3 and 4 completions with mixed 1/0 rewards: the shape build_a2_groups.py writes."""
    rows = F.read_jsonl(HERE / "data" / "r2_groups.jsonl")[:n]
    out = []
    for i, r in enumerate(rows):
        k = 2 + i % 3
        out.append({"prompt": r["prompt"], "completions": r["completions"][:k], "rewards": [1.0] + [0.0] * (k - 1), "meta": r["meta"]})
    return out


def test_variable_group_sizes_pure_path(tmp_path):
    rows = variable_rows(); p = tmp_path / "rows.jsonl"; F.write_jsonl(p, rows)
    assert [len(r["completions"]) for r in rows] == [2, 3, 4] and W.check_prerendered_dataset(p) == 3
    for r in rows:
        adv = F.local_group_advantages(r["rewards"], "quantile_norm")
        assert len(adv) == len(r["completions"]) and adv[0] > 0 and all(a < 0 for a in adv[1:])
    src = (F.REPO / "halo/trainers/grpo/offline/group_rows.py").read_text()
    assert 'columns["group_size"].append(len(completions_list))' in src           # Halo weights each row by its own group's size


def test_tiny_trainer_variable_rows(tmp_path):
    for m in ("torch", "transformers", "peft", "datasets", "yaml"):
        pytest.importorskip(m)
    try:
        F.load_tokenizer()
    except FileNotFoundError:
        pytest.skip("Mini tokenizer.json not available (set PIVOT_TOKDIR)")
    import run_tiny_fs_grpo as T
    p = tmp_path / "rows.jsonl"; F.write_jsonl(p, variable_rows())
    r = T.main(work=str(tmp_path / "w"), arm="grpo_a2", steps=2, accum=3, n_groups=3, max_len=256, timeout=1500, dataset=str(p))
    assert r["ok"], r
    n = r["tokstats"]["rows"]; assert n > 0 and n % (2 + 3 + 4) == 0 and r["init_adapter_line"]   # the token-stats hook counts every tokenisation pass (Halo tokenises the dataset twice locally: 18)


# ---------------------------------------------------------------- eval kind dev60a2
def test_dev60a2_kind(monkeypatch):
    assert E.KINDS["dev60a2"] == E.KINDS["dev3"] == {"timeout": 3040, "deadline": 3028, "cap_usd": 4.44}
    assert E.EXPECT_CHUNKS["dev60a2"] == 2 and round(E.worst_cost("dev60a2"), 2) <= 4.44
    assert E.GRPOA2 == "/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora"
    assert E.kind_arms("dev60a2") == [("ckpt50", E.CKPT50), ("a2_s20", "/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora/checkpoint-20"),
                                      ("a2_s40", "/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora/checkpoint-40")]
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3028"); assert E._parse("dev60a2") == 3028
    monkeypatch.setenv("PIVOT_DEADLINE_S", "2178")
    with pytest.raises(AssertionError):
        E._parse("dev60a2")
    tree = ast.parse((HERE / "modal_fs_eval.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "remote_dev60a2")
    t = next(k.value.value for k in fn.decorator_list[0].keywords if k.arg == "timeout"); call = fn.body[0].value
    assert t == call.args[2].value == 3040 and call.args[0].value == "dev60a2"
    assert '"dev60a2": remote_dev60a2' in (HERE / "modal_fs_eval.py").read_text()


def test_dev60a2_explicit_checkpoints_not_last(monkeypatch, tmp_path):
    root = tmp_path / "a2"
    for n in (20, 40, 60):
        (root / f"checkpoint-{n}").mkdir(parents=True); (root / f"checkpoint-{n}" / "adapter_config.json").write_text("{}")
    monkeypatch.setattr(E, "GRPOA2", str(root))
    assert [d for _, d in E.kind_arms("dev60a2")[1:]] == [f"{root}/checkpoint-20", f"{root}/checkpoint-40"]


def test_dev60a2_items(monkeypatch):
    import types
    fake = types.SimpleNamespace(l3_item=lambda s, tier: {"prompt": f"{s}-{tier}"})
    monkeypatch.setitem(sys.modules, "build_ladder", fake)
    its = E.kind_items("dev60a2")
    assert [it["id"] for it in its] == [f"L3-full-{s}" for s in range(20000, 20060)] and its[0]["prompt"] == "20000-full"


# ---------------------------------------------------------------- pick rule
IDS = [f"L3-full-{s}" for s in range(20000, 20060)]
GOOD = "<|message_model|><|content_thinking|>" + "think " * 10 + "<|end_message|><|message_model|><|content_text|>CLAIM the answer is f<|end_message|>"
NOANS = "<|message_model|><|content_thinking|>" + "think " * 10 + "<|end_message|><|message_model|><|content_text|>no idea<|end_message|>"
UNFIN = "<|message_model|><|content_thinking|>" + "still thinking " * 40


def arm(n_fin, n_succ, n_noans=0, fin_len=500):
    """60 records: the first n_succ finished correct, then finished wrong (the first n_noans of those with no CLAIM), the rest unfinished."""
    assert n_succ + n_noans <= n_fin <= 60
    out = {}
    for i, iid in enumerate(IDS):
        fin = i < n_fin
        text = GOOD if i < n_succ else (NOANS if i < n_succ + n_noans else GOOD) if fin else UNFIN
        out[iid] = {"text": text, "n_tokens": fin_len if fin else 2048, "finished": fin, "ok": fin and i < n_succ}
    return out


def fake_gate(items, rec, new_arms, champion, m=1):
    """screen_gate.gate's shape, scored from the synthetic records' `ok` field."""
    def st(a):
        r = rec[a]; f = sum(x["finished"] for x in r.values()); s = sum(x["ok"] for x in r.values())
        return {"n": len(r), "finished": f, "success": s, "cwf_rate": round(s / f, 4) if f else None, "p90_finished_len": None, "mean_tokens_all": None}
    return {"gates": {a: {"vs_champion": {"arms": {a: st(a), champion: st(champion)}, "success": {"stub": a}, "finish": {"stub": a}}} for a in new_arms}}


def pick(tmp_path, ck, s20, s40, arms=("ckpt50", "a2_s20", "a2_s40")):
    rec = {"ckpt50": ck, "a2_s20": s20, "a2_s40": s40}
    res = {"arms": [[a, f"/mnt/halo/x/{a}"] for a in arms]}
    (tmp_path / "rec.json").write_text(json.dumps(rec)); (tmp_path / "res.json").write_text(json.dumps(res))
    out = tmp_path / "pick.json"
    DP.main([str(tmp_path / "rec.json"), str(tmp_path / "res.json"), "--out", str(out)], items=[{"id": i} for i in IDS], gate=fake_gate)
    return json.loads(out.read_text())


CK = arm(34, 23)                                   # dev60r2's ckpt50: 34 finished, 23 success, CWF 0.676


def test_pick_both_pass_higher_success_wins(tmp_path):
    d = pick(tmp_path, CK, arm(36, 25), arm(37, 26))
    assert d["pass"] == {"a2_s20": True, "a2_s40": True} and d["pick"] == "a2_s40" and d["verdict"] == "PICK" and d["adapter_dir"] == "/mnt/halo/x/a2_s40"
    assert d["table"]["ckpt50"]["success"] == 23 and d["cwf_exact"]["ckpt50"] == "23/34" and d["status"].startswith("DEV_RESULT_ONLY")
    assert set(d["checks"]["a2_s20"]) == {"1_strict_success_beat", "2_cwf_ge_ckpt50", "3a_cwf_ge_half_ckpt50", "3b_success_ge_12", "3c_no_answer_le_10pct",
                                          "3d_median_finished_ge_300"}


def test_pick_tie_breaks(tmp_path):
    assert pick(tmp_path, CK, arm(36, 25), arm(35, 25))["pick"] == "a2_s40"           # equal success: higher CWF (25/35 > 25/36)
    d = pick(tmp_path, CK, arm(36, 25), arm(36, 25))
    assert d["pick"] == "a2_s20" and d["tie_break"]                                    # full tie: step 20


def test_pick_one_passes(tmp_path):
    d = pick(tmp_path, CK, arm(60, 24), arm(34, 24))                                   # s20: CWF 24/60 < 23/34
    assert d["pass"] == {"a2_s20": False, "a2_s40": True} and d["pick"] == "a2_s40"
    assert d["checks"]["a2_s20"]["2_cwf_ge_ckpt50"] is False and d["checks"]["a2_s20"]["3a_cwf_ge_half_ckpt50"] is True


@pytest.mark.parametrize("cand,failed", [
    (arm(34, 23), "1_strict_success_beat"),                                            # equal success is not a beat
    (arm(35, 24, n_noans=7), "3c_no_answer_le_10pct"),                                 # 7/60 > 10%
    (arm(35, 24, fin_len=299), "3d_median_finished_ge_300"),
    (arm(60, 24), "2_cwf_ge_ckpt50"),
])
def test_each_condition_fails_alone(tmp_path, cand, failed):
    d = pick(tmp_path, CK, cand, arm(30, 10))
    assert [k for k, v in d["checks"]["a2_s20"].items() if not v] == [failed]
    assert d["verdict"] == "STOP" and d["pick"] is None and d["adapter_dir"] is None and d["passed"] == []


def test_no_answer_boundary_and_floor(tmp_path):
    assert pick(tmp_path, CK, arm(35, 24, n_noans=6), arm(30, 10))["pick"] == "a2_s20"   # exactly 10% passes
    low = arm(20, 9)                                                                    # a weak same-load ckpt50: 9 success, CWF 0.45
    d = pick(tmp_path, low, arm(25, 11), arm(14, 11, fin_len=400))
    assert d["checks"]["a2_s20"]["1_strict_success_beat"] and not d["checks"]["a2_s20"]["3b_success_ge_12"] and d["verdict"] == "STOP"
    assert DP.checks({"success": 12, "finished": 60, "n": 60, "empty_or_no_answer": 0, "median_finished_len": 400},
                     {"success": 11, "finished": 20, "n": 60})["3a_cwf_ge_half_ckpt50"] is False         # 0.2 < 0.5 x 0.55


def test_pick_refuses_wrong_arms_or_incomplete_records(tmp_path):
    with pytest.raises(AssertionError, match="result arms"):
        pick(tmp_path, CK, arm(36, 25), arm(36, 25), arms=("ckpt50", "a2_s40", "a2_s20"))
    short = dict(list(arm(36, 25).items())[:59])
    with pytest.raises(AssertionError, match="incomplete"):
        pick(tmp_path, CK, short, arm(36, 25))


def test_pick_default_out_path():
    assert 'str(HERE / "out" / "DEV_PICK_a2.json")' in (HERE / "dev_pick_a2.py").read_text() and DP.CANDIDATES == ("a2_s20", "a2_s40") and DP.SUCCESS_FLOOR == 12


# ---------------------------------------------------------------- eval kind screen_a2 (confirmation screen, prereg section 5 + amendment 1)
SCREEN_SEEDS = HERE / "out" / "fresh_screen_seeds_400120_n200.json"


def a2_root(tmp_path, monkeypatch):
    """A fake GRPOA2 run with checkpoint-20 and checkpoint-40 (distinct fake adapters), patched into modal_fs_eval."""
    root = tmp_path / "grpo_a2"
    for step, scale in ((20, 2.0), (40, 3.0)):
        S._write_fake_adapter(str(root / f"checkpoint-{step}"), scale)
    monkeypatch.setattr(E, "GRPOA2", str(root)); monkeypatch.setitem(E.PICK_ROOTS, "a2_s20", str(root)); monkeypatch.setitem(E.PICK_ROOTS, "a2_s40", str(root))
    return root


def pick_file(tmp_path, pick, adapter_dir, rule_commit="182f898c", **extra):
    p = tmp_path / "DEV_PICK_a2.json"; p.write_text(json.dumps({"pick": pick, "adapter_dir": adapter_dir, "rule_commit": rule_commit, **extra})); return p


def test_screen_a2_kind_table(monkeypatch):
    assert E.KINDS["screen_a2"] == {"timeout": 5410, "deadline": 5398, "cap_usd": 7.79}
    assert E.worst_cost("screen_a2") == pytest.approx((5410 + 100) * 0.001414) and round(E.worst_cost("screen_a2"), 2) == 7.79
    assert E.EXPECT_CHUNKS["screen_a2"] == 3 and E.SCREEN_LAUNCH["screen_a2"] == "launch_1"
    assert (E.PICK_A2_IMG, E.PICK_A2_LOCAL) == ("/code/dev_pick_a2.json", HERE / "out" / "DEV_PICK_a2.json") and E.PICK_A2_IMG != E.PICK_IMG
    monkeypatch.setenv("PIVOT_DEADLINE_S", "5398"); assert E._parse("screen_a2") == 5398
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3598")
    with pytest.raises(AssertionError, match="deadline"):
        E._parse("screen_a2")


def test_screen_a2_remote_function_and_dispatch():
    src = (HERE / "modal_fs_eval.py").read_text(); tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "remote_screen_a2")
    t = next(k.value.value for k in fn.decorator_list[0].keywords if k.arg == "timeout"); call = fn.body[0].value
    assert t == call.args[2].value == 5410 and call.args[0].value == "screen_a2"
    assert '"screen_a2": remote_screen_a2' in src and "add_local_file(str(PICK_A2_LOCAL), PICK_A2_IMG" in src
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = ast.unparse(main)
    assert "read_pick_doc(PICK_A2_LOCAL)" in body and body.index("read_pick_doc(PICK_A2_LOCAL)") < body.index(".spawn(")   # refusal before any spawn


def test_screen_a2_items_are_launch_1(monkeypatch):
    fake = type(sys)("build_ladder"); fake.l3_item = lambda s, tier: {"seed": s, "tier": tier, "prompt": f"p{s}"}
    monkeypatch.setitem(sys.modules, "build_ladder", fake)
    its = E.kind_items("screen_a2", str(SCREEN_SEEDS))
    assert [it["id"] for it in its] == [f"L3-full-{s}" for s in range(400120, 400220)] == [it["id"] for it in E.kind_items("screen1", str(SCREEN_SEEDS))]
    assert {it["tier"] for it in its} == {"full"}


@pytest.mark.parametrize("pick,step", [("a2_s20", 20), ("a2_s40", 40)])
def test_screen_a2_arms_order(tmp_path, monkeypatch, pick, step):
    root = a2_root(tmp_path, monkeypatch); p = pick_file(tmp_path, pick, f"{root}/checkpoint-{step}")
    arms = E.kind_arms("screen_a2", str(p))
    assert arms == [("base", None), ("ckpt50", E.CKPT50), (pick, f"{root}/checkpoint-{step}")]
    monkeypatch.setattr(E, "PICK_A2_IMG", str(p))
    assert E.kind_arms("screen_a2") == arms                                         # default path is the a2 pick, not DEV_PICK.json
    monkeypatch.setattr(E, "PICK_IMG", str(tmp_path / "absent.json"))
    assert E.kind_arms("screen_a2") == arms


def test_screen_a2_preflight_arms_report(tmp_path, monkeypatch):
    root = a2_root(tmp_path, monkeypatch); S._write_fake_adapter(str(tmp_path / "ckpt50"), 1.0)
    arms = [("base", None), ("ckpt50", str(tmp_path / "ckpt50")), ("a2_s40", f"{root}/checkpoint-40")]
    rep, ok = E.arms_report(arms)
    assert ok and rep["base"] == {"adapter_dir": None, "ok": True, "base": "disable_adapter"} and rep["a2_s40"]["lora_B_abs_sum"] > 0
    assert E.arms_report([("ckpt50", str(tmp_path / "ckpt50")), ("grpo_r2", None)])[1] is False     # a missing checkpoint (non-base None) still fails
    assert E.arms_report(arms[:2] + [("a2_s40", str(tmp_path / "ckpt50"))])[1] is False              # duplicate adapter


def test_screen_a2_runs_base_first_in_one_load(tmp_path, monkeypatch):
    """The real run_multi on screen_a2's arm list: base inside disable_adapter, ckpt50 the first PEFT adapter, the pick loaded second."""
    root = a2_root(tmp_path, monkeypatch); S._write_fake_adapter(str(tmp_path / "ckpt50"), 1.0)
    monkeypatch.setattr(E, "CKPT50", str(tmp_path / "ckpt50"))
    arms = E.kind_arms("screen_a2", str(pick_file(tmp_path, "a2_s20", f"{root}/checkpoint-20")))
    items = [{"id": f"it{i}", "prompt": f"p{i} " + "x" * (40 + 4 * i)} for i in range(8)]
    events, st = [], {}

    def loader(first_dir):
        st["loads"] = st.get("loads", 0) + 1; st["first"] = first_dir; m = S._FakePeft(first_dir, events, {}); st["gen"] = S._FakeGenerate(m, events)
        return st["gen"], (lambda s, add_special_tokens=False: {"input_ids": list(range(len(s) // 4))})
    r = S.run_multi(time.time(), 600, 588, S._Vol(), items, arms, str(tmp_path / "out"), "screen_a2", max_b=4, loader=loader, log=lambda *a, **k: None)
    assert r.get("done") is True and "error" not in r and st["loads"] == 1 and st["first"] == str(tmp_path / "ckpt50")
    assert [e for e in events if e[0] == "load"] == [("load", "a2_s20")]
    assert [c["state"] for c in st["gen"].calls] == ["base", S.FIRST_ADAPTER_NAME, "a2_s20"] * 2
    assert r["arms"] == [["base", None], ["ckpt50", str(tmp_path / "ckpt50")], ["a2_s20", f"{root}/checkpoint-20"]]
    assert json.loads((tmp_path / "out" / "screen_a2" / "result.json").read_text())["done"] is True


def test_screen_a2_refuses_null_pick(tmp_path, monkeypatch):
    root = a2_root(tmp_path, monkeypatch)
    p = pick_file(tmp_path, None, None, verdict="STOP")
    for f in (lambda: E.read_pick_doc(str(p)), lambda: E.read_pick(str(p)), lambda: E.kind_arms("screen_a2", str(p))):
        with pytest.raises(ValueError, match="STOP"):
            f()
    with pytest.raises(FileNotFoundError):
        E.kind_arms("screen_a2", str(tmp_path / "missing.json"))
    assert (root / "checkpoint-20").is_dir()                                         # refusal is the pick, not missing adapters


def test_read_pick_a2(tmp_path, monkeypatch):
    root = a2_root(tmp_path, monkeypatch)
    assert E.PICK_ROOTS["a2_s20"] == E.PICK_ROOTS["a2_s40"] == str(root)
    for pick, step in (("a2_s20", 20), ("a2_s40", 40)):
        assert E.read_pick(str(pick_file(tmp_path, pick, f"{root}/checkpoint-{step}"))) == (pick, f"{root}/checkpoint-{step}")
    assert E.read_pick(str(pick_file(tmp_path, "a2_s40", str(root)))) == ("a2_s40", f"{root}/checkpoint-40")   # run root -> last checkpoint, which is 40
    for bad in (pick_file(tmp_path, "a2_s20", f"{root}/checkpoint-40"),                 # the other candidate's checkpoint
                pick_file(tmp_path, "a2_s20", str(root)),                                # root resolves to checkpoint-40, not step 20
                pick_file(tmp_path, "a2_s20", f"{root}/checkpoint-30"),                  # no such adapter
                pick_file(tmp_path, "a2_s20", f"{tmp_path}/elsewhere/checkpoint-20"),    # outside the A2 run
                pick_file(tmp_path, "a2_s20", f"{root}/checkpoint-20", rule_commit="")):
        with pytest.raises(ValueError):
            E.read_pick(str(bad))
    assert all(E.PICK_ROOTS[k] == v for k, v in {"grpo50": E.GRPO50, "combined50": E.COMB50, "fix50": E.FIX50, "grpo_r2": E.GRPOR2,
                                                  "ansstop50": E.ANSSTOP50}.items())


def test_dev_pick_a2_file_feeds_the_screen(tmp_path, monkeypatch):
    """dev_pick_a2.py's own output is what read_pick accepts: rule_commit is the prereg commit; a STOP file is refused."""
    root = a2_root(tmp_path, monkeypatch)
    rec = {"ckpt50": CK, "a2_s20": arm(36, 25), "a2_s40": arm(37, 26)}
    res = {"arms": [["ckpt50", E.CKPT50], ["a2_s20", f"{root}/checkpoint-20"], ["a2_s40", f"{root}/checkpoint-40"]]}
    (tmp_path / "rec.json").write_text(json.dumps(rec)); (tmp_path / "res.json").write_text(json.dumps(res)); out = tmp_path / "pick.json"
    DP.main([str(tmp_path / "rec.json"), str(tmp_path / "res.json"), "--out", str(out)], items=[{"id": i} for i in IDS], gate=fake_gate)
    d = json.loads(out.read_text())
    assert d["rule_commit"] == DP.RULE_COMMIT == "182f898c" and d["pick"] == "a2_s40"
    assert E.kind_arms("screen_a2", str(out)) == [("base", None), ("ckpt50", E.CKPT50), ("a2_s40", f"{root}/checkpoint-40")]
    rec["a2_s20"] = rec["a2_s40"] = arm(30, 10); (tmp_path / "rec.json").write_text(json.dumps(rec))
    DP.main([str(tmp_path / "rec.json"), str(tmp_path / "res.json"), "--out", str(out)], items=[{"id": i} for i in IDS], gate=fake_gate)
    d = json.loads(out.read_text())
    assert d["verdict"] == "STOP" and d["pick"] is None and d["rule_commit"] == "182f898c"
    with pytest.raises(ValueError, match="STOP"):
        E.kind_arms("screen_a2", str(out))

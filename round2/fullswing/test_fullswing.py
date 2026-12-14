"""CPU tests of the FULL swing arm (a) code (no network, no modal import, no torch): the expert leak guard, the train-seed leak report, Part A
determinism and the committed data, the SFT config, fsw_sft's argv/YAML handling, the train/eval spend literals (modal files read with ast),
the exact eval argv of every kind through the REAL eval_interp parser, the seed-range launcher, the guarded eval body and the dev60 rule."""
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ENV_DIR = REPO / "competition" / "interp_env"
sys.path[:0] = [str(HERE), str(ENV_DIR), str(REPO / "round2" / "fullcap")]
import build_sft_data as A            # noqa: E402
import full_eval_lib as E             # noqa: E402
import eval_interp_anyseed as AS      # noqa: E402
import fsw_sft as W                   # noqa: E402
import fsw_train_lib as TL            # noqa: E402
import summarize_dev60 as SD          # noqa: E402
import fullcap_lib as FL              # noqa: E402
from toy import make_target           # noqa: E402
from scorer import score              # noqa: E402

TRAIN_MODAL = HERE / "modal_fullswing_train.py"
EVAL_MODAL = HERE / "modal_full_eval.py"
CONFIG = HERE / "configs" / "fullswing-sft-from-ckpt50.yaml"
DATA = HERE / "data"


def _tree(path):
    return ast.parse(path.read_text())


def _literal(path, name):
    for node in _tree(path).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level literal in {path.name}")


def _decorator_kwargs(path, fn_name):
    for node in _tree(path).body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and d.keywords:
                    return {k.arg: ast.literal_eval(k.value) for k in d.keywords if k.arg is not None}
    raise AssertionError(f"{fn_name} has no decorator call with keywords in {path.name}")


def _app_name(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "App":
            return ast.literal_eval(node.args[0])
    raise AssertionError("no modal.App(...) call")


# ---------------------------------------------------------------- Part A: guard
def test_guarded_solver_runs_a_full_episode():
    t, gt = make_target(600000)
    rec = A.run_expert([t])[0]
    assert rec["final"] is not None and rec["final"]["claim"] is not None
    assert rec["calls_used"] > 0 and rec["msgs"][0]["content"] == A.first_prompt(t, 24, 4)
    assert score(t, gt, rec)["bucket"] == "success"


def _cheat(read):
    def gen(msgs_list, max_new, metas):
        for t, env, rnd in metas:
            read(t, env)
        return [("CALL run {\"inputs\": \"all\"}", 0, True) for _ in msgs_list]
    return gen


@pytest.mark.parametrize("read", [
    lambda t, env: t["params"],
    lambda t, env: t["target_output"],
    lambda t, env: t.get("params"),
    lambda t, env: "params" in t,
    lambda t, env: env.M,
    lambda t, env: env.t,
    lambda t, env: env.ledger,
    lambda t, env: env.used,
    lambda t, env: env.call("run", {"inputs": "all"}),
    lambda t, env: getattr(env, "M", None),
    lambda t, env: setattr(env, "used", 0),
])
def test_cheating_solver_raises_leak_error(read):
    t, _ = make_target(600001)
    with pytest.raises(A.LeakError):
        A.run_expert([t], gen=A.guarded(_cheat(read)))


def test_guard_allows_only_seed_and_r1():
    gt_, genv = A.GuardedTarget(7), A.GuardedEnv()
    assert gt_["seed"] == 7 and list(gt_) == ["seed"] and len(gt_) == 1 and dict(gt_) == {"seed": 7}
    assert getattr(genv, "_r1", None) is None
    genv._r1 = {"x": 1}
    assert genv._r1 == {"x": 1}


# ---------------------------------------------------------------- Part A: seeds, determinism, committed data
def test_train_seeds_leak_report():
    seeds, skipped = A.train_seeds(12)
    rep = A.leak_report(seeds, skipped)
    assert rep["pass"] and rep["overlaps"] == {"seed": 0, "exact": 0, "struct": 0}
    assert seeds[0] >= A.TRAIN_BASE and not any(A.in_reserved(s) for s in seeds)
    assert rep["reserved_targets"] == 36 + 100 + 320 + 10100


def test_train_seeds_skip_a_colliding_target(monkeypatch):
    ex, st = A.reserved_hashes()
    _, g = make_target(600002)
    monkeypatch.setattr(A, "reserved_hashes", lambda: (ex, st | {A.struct_h(g)}))
    seeds, skipped = A.train_seeds(5)
    assert 600002 in skipped and 600002 not in seeds


def test_reserved_ranges_are_the_prereg_ones():
    assert A.RESERVED == ((7700, 7736), (20000, 20100), (400000, 400320), (500000, 510100))
    assert A.in_reserved(510099) and not A.in_reserved(510100) and A.in_reserved(20060) and not A.in_reserved(600000)


def test_part_a_deterministic_and_rows_round_trip(tmp_path):
    s1 = A.build(12, tmp_path / "a", log=lambda *_: None)
    s2 = A.build(12, tmp_path / "b", log=lambda *_: None)
    assert s1["sft_rows_sha256"] == s2["sft_rows_sha256"] and s1["kept_records_gz_sha256"] == s2["kept_records_gz_sha256"]
    assert s1["leak_check"]["rows_with_violations"] == 0 and s1["per_input_read_activations_rate"] == 1.0
    rows = [json.loads(line) for line in open(tmp_path / "a" / "sft_rows.jsonl")]
    assert len(rows) == s1["rows"] and all(json.loads(json.dumps(r)) == r for r in rows)
    for r in rows:
        last = r["messages"][-1]
        assert last["role"] == "assistant" and last["reasoning_content"] and r["reasoning_effort"] == "minimal"
        assert all("reasoning_content" not in m for m in r["messages"][:-1])
        assert TL.expected_completion(r).startswith("<|message_model|><|content_thinking|>" + last["reasoning_content"])


def test_committed_data_matches_stats_and_train_literals():
    stats = json.loads((DATA / "sft_stats.json").read_text())
    sha = hashlib.sha256((DATA / "sft_rows.jsonl").read_bytes()).hexdigest()
    rows = sum(1 for line in open(DATA / "sft_rows.jsonl") if line.strip())
    assert sha == stats["sft_rows_sha256"] == _literal(TRAIN_MODAL, "EXPECT_SHA")
    assert rows == stats["rows"] == _literal(TRAIN_MODAL, "EXPECT_ROWS")
    assert stats["n_seeds"] == 240 and stats["leak_report_pass"] and stats["leak_check"]["rows_with_violations"] == 0
    assert json.loads((DATA / "leak_report.json").read_text())["pass"] is True
    assert json.loads((DATA / "train_seeds.json").read_text()) == A.train_seeds(240)[0]
    total = sum(p.stat().st_size for p in DATA.iterdir())
    assert total < 10 * 2**20


# ---------------------------------------------------------------- Part B: config, wrapper argv
def test_config_parses_with_required_keys():
    c = yaml.safe_load(CONFIG.read_text())
    r1 = yaml.safe_load((REPO / "competition" / "configs" / "interp-round1-mini-lora.yaml").read_text())
    want = {"dataset": ["/workspace/fsw_data/sft_rows.jsonl"], "num_train_epochs": 1.0, "max_steps": 23, "warmup_steps": 2,
            "output_dir": "/mnt/halo/checkpoints/interp-fullswing-sft-lora", "save_strategy": "steps", "save_steps": 23, "eval_strategy": "no",
            "report_to": "none", "seed": 0, "lora_r": 16, "lora_alpha": 32}
    for k, v in want.items():
        assert c[k] == v, k
    changed = set(want) | {"eval_steps"}
    for k, v in r1.items():
        if k not in changed:
            assert c[k] == v, f"{k} changed from the round-1 config"
    assert set(c) - set(r1) == {"max_steps", "save_steps", "lora_r", "lora_alpha"}
    assert c["output_dir"] == _literal(TRAIN_MODAL, "CKPT_ROOT") == E.SFT_ROOT
    assert c["dataset"][0] == _literal(TRAIN_MODAL, "DATA_DST")
    assert c["lora_target_modules"] == json.loads((REPO / "competition/ckpt50/pins.json").read_text())["adapter"]["lora"]["target_modules"]


def test_fsw_split_argv_strips_wrapper_flags(monkeypatch):
    monkeypatch.delenv("FSW_INIT_ADAPTER_MODE", raising=False); monkeypatch.delenv("FSW_EXPECT_LORA", raising=False)
    a = W.split_argv(["c.yaml", "--init-adapter", "/x", "--learning_rate=1e-5", "--init-mode=load_state", "--expect-lora", "4,8"])
    assert a == {"config": "c.yaml", "rest": ["--learning_rate=1e-5"], "init_adapter": "/x", "mode": "load_state", "expect_lora": (4, 8)}
    b = W.split_argv(["c.yaml", "--init-adapter=/y"])
    assert b["mode"] == "peft_model" and b["expect_lora"] == (16, 32) and b["rest"] == []
    with pytest.raises(SystemExit):
        W.split_argv(["c.yaml", "--init-mode", "merge"])
    with pytest.raises(SystemExit):
        W.split_argv(["--init-adapter", "/x"])


def test_fsw_strip_config_pops_init_adapter(tmp_path):
    src = tmp_path / "c.yaml"; src.write_text(CONFIG.read_text() + "init_adapter: /mnt/x\n")
    clean, popped = W.strip_config(src, tmp_path / "out")
    assert popped == {"init_adapter": "/mnt/x"} and "init_adapter" not in yaml.safe_load(clean.read_text())
    assert W.resolve_init_adapter(None, popped) == "/mnt/x" and W.resolve_init_adapter("/a", popped) == "/a"


def test_train_spend_literals_and_app():
    t_fn = _literal(TRAIN_MODAL, "T_FN")
    assert t_fn == 1950 and _decorator_kwargs(TRAIN_MODAL, "train")["timeout"] == t_fn and _decorator_kwargs(TRAIN_MODAL, "train")["gpu"] == "H200"
    assert (t_fn + 100) * _literal(TRAIN_MODAL, "RATE") <= _literal(TRAIN_MODAL, "CAP_USD") == 3.00
    pf = _decorator_kwargs(TRAIN_MODAL, "preflight")
    assert pf == {"timeout": 900, "cpu": 4.0, "memory": 32768} and "gpu" not in pf
    assert _app_name(TRAIN_MODAL) == "interp-fullswing-train"
    assert _literal(TRAIN_MODAL, "INIT_SHA") == FL.ADAPTER_SHA256 and _literal(TRAIN_MODAL, "INIT") == E.CKPT50
    assert _literal(TRAIN_MODAL, "INIT_MODE") in W.INIT_MODES
    assert "modal.Secret" not in TRAIN_MODAL.read_text() and "modal.Secret" not in EVAL_MODAL.read_text()


def test_train_body_refuses_before_loading(tmp_path):
    init = tmp_path / "ck"; init.mkdir(); (init / "adapter_model.safetensors").write_bytes(b"not ckpt-50")
    lit = dict(T_FN=1950, INIT=str(init), INIT_SHA=FL.ADAPTER_SHA256, INIT_MODE="peft_model", EXPECT_SHA="x", EXPECT_ROWS=1, CONFIG="c",
               DATA_SRC=str(tmp_path / "rows.jsonl"), DATA_DST=str(tmp_path / "dst.jsonl"), GATE="g", CKPT_ROOT=str(tmp_path / "out"),
               RUN_ROOT=str(tmp_path / "runs"))
    res = TL.train_body(123.0, "x", 1, lit=lit)
    assert "sha256 mismatch" in res["error"] and res["rc"] is None
    assert json.loads((tmp_path / "runs" / "train_123" / "result.json").read_text())["error"] == res["error"]
    rows = tmp_path / "rows.jsonl"; rows.write_text('{"a": 1}\n')
    lit.update(INIT_SHA=TL.sha256_file(init / "adapter_model.safetensors"), EXPECT_SHA="wrong", EXPECT_ROWS=1)
    assert "differ from the frozen" in TL.train_body(124.0, "other", 1, lit=lit)["error"]
    res = TL.train_body(125.0, "wrong", 1, lit=lit)
    assert res["error"] == "staged data sha/rows mismatch" and res["data"]["rows"] == 1


def test_find_adapter_picks_largest_complete(tmp_path):
    for n, full in ((10, True), (30, True), (40, False)):
        d = tmp_path / f"checkpoint-{n}"; d.mkdir()
        (d / "adapter_config.json").write_text("{}")
        if full:
            (d / "adapter_model.safetensors").write_bytes(b"x")
    assert TL.find_adapter(tmp_path) == str(tmp_path / "checkpoint-30") == E.find_sft_adapter(tmp_path)


# ---------------------------------------------------------------- Part C: kinds, argv, launcher
def test_kind_table_literals():
    assert set(E.KINDS) == {"dev30new", "sftdev60", "screen"}
    assert E.KINDS["dev30new"]["blocks"] == ((20060, 30),) and E.KINDS["dev30new"]["arms"] == "base,trained"
    assert E.KINDS["sftdev60"]["blocks"] == ((20000, 30), (20060, 30)) and E.KINDS["sftdev60"]["arms"] == "trained"
    assert E.KINDS["screen"]["blocks"] == ((510000, 100),) and E.KINDS["screen"]["arms"] == "base,trained"
    t_fn = _literal(EVAL_MODAL, "T_FN")
    for kind, spec in E.KINDS.items():
        assert (spec["t_fn"] + 100) * 0.001414 <= spec["cap_usd"] <= 10.0, kind
        assert t_fn[kind] == spec["t_fn"] == _decorator_kwargs(EVAL_MODAL, f"eval_{kind}")["timeout"]
        assert _decorator_kwargs(EVAL_MODAL, f"eval_{kind}").get("timeout") and E.guard_trip_s(kind) < spec["t_fn"]
        assert FL.est_spend(E.guard_trip_s(kind)) <= spec["cap_usd"] - 0.25
    assert _app_name(EVAL_MODAL) == "interp-fullswing-eval"
    with pytest.raises(ValueError):
        E.require_kind("dev60")
    with pytest.raises(ValueError):
        E.build_eval_cmd("dev30new", "/a", 20000, 30, "/o")


PROTOCOL = {"rounds": 4, "limit": 24, "cap": 2048, "temperature": 1.0, "top_p": 1.0, "effort": 0.1, "stop_frac": 0.9, "attn": "eager",
            "loader": "multimodal", "repeats": 1, "seed": 0, "deadline_s": 0.0, "backend": "hf", "dry_run": False,
            "model": "thinkingmachines/Inkling-2-Mini", "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"}


def _parse(kind, cmd, monkeypatch):
    for k in ("SEED", "REPEATS", "EVAL_OUT"):
        monkeypatch.delenv(k, raising=False)
    if kind == "screen":
        return AS.parse(cmd[2:])
    return FL.parse_eval_cmd(cmd)


@pytest.mark.parametrize("kind", sorted(E.KINDS))
def test_eval_argv_parses_to_the_protocol(kind, tmp_path, monkeypatch):
    spec = E.KINDS[kind]
    for start, n in spec["blocks"]:
        cmd = E.build_eval_cmd(kind, "/mnt/adapter", start, n, str(tmp_path / "o"))
        assert cmd[1] == (E.LAUNCHER if kind == "screen" else E.EVAL_SCRIPT)
        a = _parse(kind, cmd, monkeypatch)
        for k, v in PROTOCOL.items():
            assert getattr(a, k) == v, (kind, k)
        assert (a.target_seed_start, a.n_targets, a.adapter, a.arms_list) == (start, n, "/mnt/adapter", spec["arms"].split(","))
        assert a.out == str(tmp_path / "o")


def test_launcher_lifts_only_the_seed_range(tmp_path, monkeypatch):
    for k in ("SEED", "REPEATS"):
        monkeypatch.delenv(k, raising=False)
    ev = AS.load_eval_interp()
    common = ["--adapter", "/a", "--arms", "base,trained"] + E.PROTOCOL_ARGV + ["--out", str(tmp_path / "o")]
    scr = AS.parse(["--target-seed-start", "510000", "--n-targets", "100"] + common, ev)
    dev = AS.parse(["--target-seed-start", "20000", "--n-targets", "30"] + common, ev)
    ps, pd = ev.protocol(scr), ev.protocol(dev)
    assert ps["target_seeds"] == [510000, 510099] and ps["n_targets"] == 100
    assert {k: v for k, v in ps.items() if k not in ("target_seeds", "n_targets")} == {k: v for k, v in pd.items() if k not in ("target_seeds", "n_targets")}
    for bad in (["--target-seed-start", "400000", "--n-targets", "30"], ["--target-seed-start", "510050", "--n-targets", "100"],
                ["--target-seed-start", "499990", "--n-targets", "20"], ["--target-seed-start", "510000", "--n-targets", "0"]):
        with pytest.raises(SystemExit):
            AS.parse(bad + common, ev)
    with pytest.raises(SystemExit):   # every other stock check still runs: an --out inside the repo is refused
        AS.parse(["--target-seed-start", "510000", "--n-targets", "100", "--adapter", "/a", "--out", str(HERE / "x")], ev)
    with pytest.raises(SystemExit):
        AS.parse(["--target-seed-start", "510000", "--n-targets", "100", "--arms", "trained", "--out", str(tmp_path / "o")], ev)


def test_launcher_stub_run_at_510000(tmp_path):
    out = tmp_path / "stub"
    env = {k: v for k, v in os.environ.items() if k not in ("SEED", "REPEATS", "EVAL_OUT")}
    r = subprocess.run([sys.executable, str(HERE / "eval_interp_anyseed.py"), "--backend", "stub", "--target-seed-start", "510000", "--n-targets", "2",
                        "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", str(out)], capture_output=True, text=True,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    m = json.loads((out / "metrics.json").read_text())
    assert m["complete"] and m["protocol"]["target_seeds"] == [510000, 510001]
    assert len(json.loads((out / "trained" / "repeat0" / "records.json").read_text())) == 2


FAKE_EVAL = """import json, os, sys
a = sys.argv[1:]; out = a[a.index('--out') + 1]; start = int(a[a.index('--target-seed-start') + 1])
if os.environ.get('FAKE_CRASH_AT') == str(start):
    sys.exit(3)
os.makedirs(out + '/trained/repeat0', exist_ok=True)
json.dump({'complete': True, 'argv': a, 'arms': {}}, open(out + '/metrics.json', 'w'))
json.dump([], open(out + '/trained/repeat0/records.json', 'w')); json.dump([], open(out + '/trained/repeat0/scored.json', 'w'))
"""


def _fake_sft(tmp_path):
    root = tmp_path / "sft"; d = root / "checkpoint-30"; d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32})); (d / "adapter_model.safetensors").write_bytes(b"weights")
    fake = tmp_path / "fake_eval.py"; fake.write_text(FAKE_EVAL)
    return root, fake, TL.sha256_file(d / "adapter_model.safetensors")


def test_eval_body_runs_blocks_in_order_and_writes_result(tmp_path):
    root, fake, sha = _fake_sft(tmp_path)
    res = E.eval_body("sftdev60", 7.0, sha, run_root=tmp_path / "runs", sft_root=root, eval_script=str(fake), launcher=str(fake), tmp_root=tmp_path / "tmp")
    assert res["complete"] and [b["start"] for b in res["blocks"]] == [20000, 20060] and all(b["rc"] == 0 for b in res["blocks"])
    on_disk = json.loads((tmp_path / "runs" / "eval_sftdev60_7" / "result.json").read_text())
    assert on_disk["adapter_sha256"] == sha and on_disk["eval_interp_sha256"] == TL.sha256_file(fake)
    assert (tmp_path / "runs" / "eval_sftdev60_7" / "block1_20060" / "metrics.json").is_file()
    assert res["blocks"][0]["argv"][res["blocks"][0]["argv"].index("--arms") + 1] == "trained"


def test_eval_body_crash_and_bad_adapter(tmp_path, monkeypatch):
    root, fake, sha = _fake_sft(tmp_path)
    monkeypatch.setenv("FAKE_CRASH_AT", "20000")
    res = E.eval_body("sftdev60", 8.0, sha, run_root=tmp_path / "runs", sft_root=root, eval_script=str(fake), launcher=str(fake), tmp_root=tmp_path / "t")
    assert not res["complete"] and len(res["blocks"]) == 1 and res["blocks"][0]["rc"] == 3
    assert json.loads((tmp_path / "runs" / "eval_sftdev60_8" / "result.json").read_text())["complete"] is False
    bad = E.eval_body("sftdev60", 9.0, "0" * 64, run_root=tmp_path / "runs", sft_root=root, eval_script=str(fake), launcher=str(fake))
    assert bad["error"].startswith("adapter check failed") and bad["blocks"] == []
    assert not E.resolve_adapter("sftdev60", "", sft_root=root)["ok"]


# ---------------------------------------------------------------- dev60 rule + summarizer
def _counts(base, ckpt, sft):
    return {"base": base, "ckpt50": ckpt, "sft": sft}


def test_pick_rule_synthetic():
    fin, mal = _counts(54, 54, 54), _counts(1, 2, 1)
    assert SD.pick_rule(_counts(2, 2, 8), fin, mal)["dev_winner"]
    assert not SD.pick_rule(_counts(2, 8, 8), fin, mal)["items"]["1_strict_beat"]          # tie with ckpt-50 fails
    assert not SD.pick_rule(_counts(8, 2, 8), fin, mal)["dev_winner"]                       # tie with base fails
    r = SD.pick_rule(_counts(2, 2, 7), fin, mal)
    assert r["items"]["1_strict_beat"] and not r["items"]["2_minimum"] and not r["dev_winner"]
    assert SD.pick_rule(_counts(8, 9, 10), fin, mal)["dev_winner"]                          # 8/60 alone is not enough: beats needed
    assert not SD.pick_rule(_counts(9, 2, 8), fin, mal)["dev_winner"]
    r = SD.pick_rule(_counts(2, 2, 12), _counts(54, 54, 47), mal)                             # finish collapse: 47 < 54 - 6
    assert not r["items"]["3a_finish_guard"] and not r["dev_winner"]
    assert SD.pick_rule(_counts(2, 2, 12), _counts(54, 54, 48), mal)["items"]["3a_finish_guard"]
    r = SD.pick_rule(_counts(2, 2, 12), fin, _counts(1, 2, 3))                                # malformed above both
    assert not r["items"]["3b_malformed_guard"] and not r["dev_winner"]


def _stub_eval(out, start, n, arms):
    env = {k: v for k, v in os.environ.items() if k not in ("SEED", "REPEATS", "EVAL_OUT")}
    r = subprocess.run([sys.executable, str(ENV_DIR / "eval_interp.py"), "--backend", "stub", "--arms", arms, "--target-seed-start", str(start),
                        "--n-targets", str(n), "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", str(out)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-2000:]


def test_summarize_dev60_end_to_end_on_stub_runs(tmp_path):
    dev30 = tmp_path / "eval_dev30new_1" / "block0_20060"; _stub_eval(dev30, 20060, 30, "base,trained")
    sft = tmp_path / "eval_sftdev60_2"
    _stub_eval(sft / "block0_20000", 20000, 30, "trained"); _stub_eval(sft / "block1_20060", 20060, 30, "trained")
    v = SD.summarize(SD.E6371479, tmp_path / "eval_dev30new_1", sft)
    d = v["dev60"]
    assert d["base"]["n"] == d["ckpt50"]["n"] == d["sft"]["n"] == 60
    assert v["per_block"]["20000-20029"]["base"]["success"] == 1 and v["per_block"]["20000-20029"]["ckpt50"]["success"] == 1   # e6371479
    assert v["per_block"]["20060-20089"]["base"]["success"] == 0       # stub base never leaves thinking
    assert d["sft"]["success"] >= 50 and d["sft"]["probing_read_activations"] == 60 and v["rule"]["dev_winner"]
    assert v["mcnemar_report_only"]["sft_vs_base"]["success"]["p_exact_two_sided"] < 1e-6
    out = tmp_path / "v"; SD.main(["--dev30new", str(tmp_path / "eval_dev30new_1"), "--sftdev60", str(sft), "--out-dir", str(out)])
    assert json.loads((out / "DEV60_VERDICT.json").read_text())["rule"]["dev_winner"] and "DEV WINNER" in (out / "DEV60_VERDICT.md").read_text()
    with pytest.raises(ValueError, match="missing"):
        SD.summarize(SD.E6371479, tmp_path / "eval_dev30new_1", sft / "block0_20000")


# ---------------------------------------------------------------- modal files
@pytest.mark.parametrize("path", [TRAIN_MODAL, EVAL_MODAL])
def test_modal_files_parse_and_use_module_scope_functions(path):
    tree = _tree(path)
    decorated = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.decorator_list]
    nested = [n.name for top in tree.body if isinstance(top, ast.FunctionDef) for n in ast.walk(top)
              if isinstance(n, ast.FunctionDef) and n is not top and n.decorator_list]   # every modal function sits at module scope
    assert "preflight" in decorated and "preflight_main" in decorated and "main" in decorated and not nested
    assert ".remote(" not in ast.get_source_segment(path.read_text(), next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"))

"""Tests for the ship decision's eval kinds ship300_1..3 and the block-1 re-run ship300_1r (modal_fs_eval.py; ship300/PREREG_SHIP300.md section 3,
Amendment 1). CPU, no network, no modal needed."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "ship300"))
import fresh_seeds_ship as FS  # noqa: E402
import fs_eval_stage as S  # noqa: E402
import modal_fs_eval as E  # noqa: E402
import ship_decision as SD  # noqa: E402

KINDS = ("ship300_1", "ship300_2", "ship300_3")
RERUN = "ship300_1r"                                     # Amendment 1: block 1 again, timeout 4,000 s
TIMEOUT = {**{k: 3300 for k in KINDS}, RERUN: 4000}
SEEDS = list(range(360000, 360600, 2))                    # 300 stand-in seeds in the ship range


def seeds_file(tmp_path, seeds=SEEDS, edit=None, name="ship300_seeds.json"):
    d = FS.seeds_doc(seeds)
    if edit: edit(d)
    p = tmp_path / name; p.write_text(json.dumps(d)); return p


def resha(d):
    d["sha256"] = hashlib.sha256(json.dumps(d["seeds"]).encode()).hexdigest()
    d["block_sha256"] = [hashlib.sha256(json.dumps(d["blocks"][k]).encode()).hexdigest() for k in ("1", "2", "3")]


def test_kind_table_and_cost(monkeypatch):
    for k in KINDS:
        assert E.KINDS[k] == {"timeout": 3300, "deadline": 3288, "cap_usd": 4.81}
        assert E.worst_cost(k) == pytest.approx((3300 + 100) * 0.001414) and round(E.worst_cost(k), 2) == 4.81
        assert E.EXPECT_CHUNKS[k] == 3
    assert round(sum(E.worst_cost(k) for k in KINDS), 2) == 14.42 and 3 * 4.81 == pytest.approx(14.43)   # prereg: 3 x $4.81 = $14.43
    assert E.SHIP_KINDS == {"ship300_1": "1", "ship300_2": "2", "ship300_3": "3", "ship300_1r": "1"}
    assert E.KINDS[RERUN] == {"timeout": 4000, "deadline": 3988, "cap_usd": 5.80} and E.EXPECT_CHUNKS[RERUN] == 3
    assert E.worst_cost(RERUN) == pytest.approx(5.7974) and E.worst_cost(RERUN) <= E.KINDS[RERUN]["cap_usd"] <= 15
    assert 2 * 4.81 + E.KINDS[RERUN]["cap_usd"] == pytest.approx(15.42)                    # Amendment 1: TL-18 cap across the three counted runs
    assert (E.SHIP_SEEDS_IMG, E.SHIP_SEEDS_LOCAL) == ("/code/ship300_seeds.json", HERE.parent / "ship300" / "out" / "ship300_seeds.json")
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3288"); assert all(E._parse(k) == 3288 for k in KINDS)
    with pytest.raises(AssertionError, match="deadline"):
        E._parse(RERUN)
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3988"); assert E._parse(RERUN) == 3988
    monkeypatch.setenv("PIVOT_DEADLINE_S", "3598")
    with pytest.raises(AssertionError, match="deadline"):
        E._parse("ship300_1")


def test_existing_kinds_unchanged():
    assert E.KINDS["screen_a2"] == {"timeout": 5410, "deadline": 5398, "cap_usd": 7.79} and E.KINDS["dev60a2"] == {"timeout": 3040, "deadline": 3028, "cap_usd": 4.44}
    assert E.EXPECT_CHUNKS["screen1"] == E.EXPECT_CHUNKS["screen_a2"] == 3 and E.SCREEN_LAUNCH == {"screen1": "launch_1", "screen2": "launch_2", "screen_a2": "launch_1"}


def test_old_ship_kinds_unchanged():
    """ship300_1r adds a kind; the three first-run kinds keep their table rows, blocks, chunks, arms, functions and out dirs."""
    for b, k in enumerate(KINDS, 1):
        assert E.KINDS[k] == {"timeout": 3300, "deadline": 3288, "cap_usd": 4.81} and E.SHIP_KINDS[k] == str(b) and E.EXPECT_CHUNKS[k] == 3
        assert E.kind_arms(k) == E.kind_arms(RERUN)
    src = (HERE / "modal_fs_eval.py").read_text()
    for k in KINDS:
        assert f'@app.function(timeout=3300, **KW)\n    def remote_{k}(launch: float) -> dict:\n        return gpu_body("{k}", launch, 3300, volume)' in src
    sh = (HERE / "run_fs.sh").read_text()
    for k in KINDS:
        assert f'  {k}) F=modal_fs_eval.py;         EA="--kind {k}"; T=3300; DL=3288; CAP=4.81;;' in sh
    assert '  ship300_1r)  F=modal_fs_eval.py; EA="--kind ship300_1r"; T=4000; DL=3988; CAP=5.80;;' in sh
    assert list(dict.fromkeys(E.SHIP_KINDS.values())) == ["1", "2", "3"]                   # the decision's block order, block 1 once


def test_ship_decision_reads_each_block_once(monkeypatch, tmp_path):
    fake = type(sys)("build_ladder"); fake.l3_item = lambda s, tier: {"seed": s, "tier": tier, "prompt": f"p{s}"}
    monkeypatch.setitem(sys.modules, "build_ladder", fake)
    assert [it["id"] for it in SD.ship_items(str(seeds_file(tmp_path)))] == [f"L3-full-{s}" for s in SEEDS]   # 300, not 400 with block 1 twice


def test_remote_functions_and_dispatch():
    src = (HERE / "modal_fs_eval.py").read_text(); tree = ast.parse(src)
    for k in (*KINDS, RERUN):
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == f"remote_{k}")
        kw = {x.arg: x.value for x in fn.decorator_list[0].keywords}
        call = fn.body[0].value
        assert kw["timeout"].value == call.args[2].value == TIMEOUT[k] == E.KINDS[k]["timeout"] == E.KINDS[k]["deadline"] + 12
        assert call.args[0].value == k and call.func.id == "gpu_body"
        assert ast.unparse(fn.decorator_list[0]).endswith("**KW)")                      # the H200 KW, like every GPU kind
        assert f'"{k}": remote_{k}' in src
    assert "add_local_file(str(SHIP_SEEDS_LOCAL), SHIP_SEEDS_IMG" in src
    body = ast.unparse(next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main"))
    assert "ship_block_seeds(SHIP_SEEDS_LOCAL" in body and body.index("ship_block_seeds(SHIP_SEEDS_LOCAL") < body.index(".spawn(")   # refusal before any spawn


def test_arms_exact_checkpoint_not_last(monkeypatch, tmp_path):
    for k in (*KINDS, RERUN):
        assert E.kind_arms(k) == [("ckpt50", "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"),
                                  ("a2_s40", "/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora/checkpoint-40")]
    root = tmp_path / "a2"
    for step in (20, 40, 60):
        S._write_fake_adapter(str(root / f"checkpoint-{step}"), float(step))
    monkeypatch.setattr(E, "GRPOA2", str(root))
    assert E.kind_arms("ship300_2")[1] == E.kind_arms(RERUN)[1] == ("a2_s40", f"{root}/checkpoint-40")   # checkpoint-60 exists, never picked


def test_items_per_block(monkeypatch, tmp_path):
    fake = type(sys)("build_ladder"); fake.l3_item = lambda s, tier: {"seed": s, "tier": tier, "prompt": f"p{s}"}
    monkeypatch.setitem(sys.modules, "build_ladder", fake)
    p = seeds_file(tmp_path)
    for b, k in enumerate(KINDS):
        its = E.kind_items(k, ship_seeds_path=str(p))
        assert [it["id"] for it in its] == [f"L3-full-{s}" for s in SEEDS[100 * b:100 * (b + 1)]] and {it["tier"] for it in its} == {"full"}
    assert E.kind_items(RERUN, ship_seeds_path=str(p)) == E.kind_items("ship300_1", ship_seeds_path=str(p))   # the re-run is block 1, same 100 items
    monkeypatch.setattr(E, "SHIP_SEEDS_IMG", str(p))
    assert [i["id"] for i in E.kind_items(RERUN)] == [f"L3-full-{s}" for s in SEEDS[:100]]
    assert [i["id"] for i in E.kind_items("ship300_3")] == [f"L3-full-{s}" for s in SEEDS[200:]]   # default path is the mounted ship file
    assert [i["id"] for i in E.kind_items("screen1", str(HERE / "out" / "fresh_screen_seeds_400120_n200.json"))][0] == "L3-full-400120"   # screens untouched


@pytest.mark.parametrize("edit,fix,msg", [
    (lambda d: d["seeds"].__setitem__(0, 360001), False, "list sha mismatch"),
    (lambda d: d["block_sha256"].__setitem__(1, "0" * 64), False, "block 2: sha mismatch"),
    (lambda d: d["blocks"]["1"].pop(), True, "99 seeds"),
    (lambda d: (d["seeds"].__setitem__(5, 400005), d["blocks"]["1"].__setitem__(5, 400005)), True, "outside"),
    (lambda d: (d["seeds"].__setitem__(5, 20050), d["blocks"]["1"].__setitem__(5, 20050)), True, "outside"),
    (lambda d: d["blocks"].update({"1": d["blocks"]["2"], "2": d["blocks"]["1"]}), True, "in order"),
    (lambda d: (d["seeds"].__setitem__(150, d["seeds"][0]), d["blocks"]["2"].__setitem__(50, d["seeds"][0])), True, "duplicates"),
])
def test_tampered_seed_file_fails(tmp_path, edit, fix, msg):
    def ed(d):
        edit(d)
        if fix: resha(d)
    p = seeds_file(tmp_path, edit=ed)
    with pytest.raises(AssertionError, match=msg):
        E.ship_block_seeds(p, "1")
    assert E.ship_seed_report(p)["ok"] is False


def test_reserved_ranges_asserted_even_inside_widened_range(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "SHIP_RANGE", (0, 999999))                                     # only the reserved-range assertion can fire
    for bad in (400000, 400319, 20000, 20099):
        p = seeds_file(tmp_path, edit=lambda d: (d["seeds"].__setitem__(7, bad), d["blocks"]["1"].__setitem__(7, bad), resha(d)))
        with pytest.raises(AssertionError, match="400000-400319 or 20000-20099"):
            E.ship_block_seeds(p, "1")


def test_seed_report_ok(tmp_path):
    p = seeds_file(tmp_path); d = json.loads(p.read_text())
    assert E.ship_seed_report(p) == {"ok": True, "sha256": d["sha256"], "block_sha256": d["block_sha256"], "n": 300}
    assert E.ship_seed_report(tmp_path / "missing.json")["ok"] is False


def test_preflight_covers_ship_kinds():
    src = (HERE / "modal_fs_eval.py").read_text()
    body = ast.unparse(next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "preflight_body"))
    assert "[SHIP_SEEDS_IMG] if kind in SHIP_KINDS" in body                               # the mounted seed file is a required preflight path
    assert "rep['ship_seeds'] = ship_seed_report(SHIP_SEEDS_IMG)" in body
    assert "(kind not in SHIP_KINDS or rep['ship_seeds']['ok'])" in body                  # a bad seed file fails the preflight
    assert "len(items) == {" in body and ".get(kind, 100)" in body                         # items ok == 100 for the ship kinds
    assert all(k not in body for k in (*KINDS, RERUN))                                    # no ship kind special-cased off the SHIP_KINDS branches


@pytest.mark.parametrize("kind", ["ship300_1", RERUN])
def test_ship_kind_runs_both_arms_in_one_load_with_shared_seeds(tmp_path, monkeypatch, kind):
    """The real run_multi on the kind's arm list: ckpt50 the first PEFT adapter, a2_s40 loaded second, one load, same sampling seed per chunk;
    each kind writes only its own out dir."""
    root = tmp_path / "a2"; S._write_fake_adapter(str(root / "checkpoint-40"), 3.0); S._write_fake_adapter(str(tmp_path / "ckpt50"), 1.0)
    monkeypatch.setattr(E, "GRPOA2", str(root)); monkeypatch.setattr(E, "CKPT50", str(tmp_path / "ckpt50"))
    arms = E.kind_arms(kind)
    assert E.arms_report(arms)[1] is True
    items = [{"id": f"it{i}", "prompt": f"p{i} " + "x" * (40 + 4 * i)} for i in range(8)]
    events, st = [], {}

    def loader(first_dir):
        st["loads"] = st.get("loads", 0) + 1; st["first"] = first_dir; m = S._FakePeft(first_dir, events, {}); st["gen"] = S._FakeGenerate(m, events)
        return st["gen"], (lambda s, add_special_tokens=False: {"input_ids": list(range(len(s) // 4))})
    r = S.run_multi(time.time(), 600, 588, S._Vol(), items, arms, str(tmp_path / "out"), kind, max_b=4, loader=loader, log=lambda *a, **k: None)
    assert r.get("done") is True and "error" not in r and st["loads"] == 1 and st["first"] == str(tmp_path / "ckpt50")
    assert [e for e in events if e[0] == "load"] == [("load", "a2_s40")]
    calls = st["gen"].calls
    assert [c["state"] for c in calls] == [S.FIRST_ADAPTER_NAME, "a2_s40"] * 2
    assert [c["seed"] for c in calls] == [S.SEED_BASE, S.SEED_BASE, S.SEED_BASE + 1, S.SEED_BASE + 1]
    assert all(c["sp"]["max_new_tokens"] == 2048 and c["sp"]["temperature"] == 1.0 and c["sp"]["top_p"] == 1.0
               and c["sp"]["chat_template_kwargs"] == {"reasoning_effort": 0.1} for c in calls)
    assert json.loads((tmp_path / "out" / kind / "result.json").read_text())["done"] is True
    assert [d.name for d in (tmp_path / "out").iterdir()] == [kind]


def test_rerun_results_dir_differs():
    assert E.OUT_ROOT == "/mnt/halo/pivot/fs_eval"
    assert f"{E.OUT_ROOT}/{RERUN}/" == "/mnt/halo/pivot/fs_eval/ship300_1r/" != f"{E.OUT_ROOT}/ship300_1/"
    body = ast.unparse(next(n for n in ast.walk(ast.parse((HERE / "modal_fs_eval.py").read_text())) if isinstance(n, ast.FunctionDef) and n.name == "gpu_body"))
    assert "out_root=OUT_ROOT, kind=kind" in body                                          # run_multi writes out_root/kind

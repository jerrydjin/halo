"""CPU tests for the arm-A2 sampler kind `a2sample` (grpo_r2/modal_r2_sample.py + grpo_r2/r2_sample_stage.py). No GPU, no model, no network
beyond 127.0.0.1. Kind `sample` must stay as it was (max_tokens 2048, r2_seeds.json, no fit check, no checkpoint writer)."""
import ast, json, socket, sys, time
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent; R2 = HERE.parent / "grpo_r2"
sys.path[:0] = [str(R2)]
import r2_sample_stage as R  # noqa: E402
import pivot_sample as ps  # noqa: E402

TOKDIR = str(HERE.parent / "tok")


class _FakeRenderer:
    def __init__(self, tokdir): pass
    def ids(self, messages): return [ord(c) % 997 for c in str(messages)][:64]


@pytest.fixture(autouse=True)
def renderer(monkeypatch):
    try:
        import transformers  # noqa: F401
        real = Path(TOKDIR, "tokenizer.json").is_file()
    except ImportError:
        real = False
    if not real: monkeypatch.setattr(ps, "Renderer", _FakeRenderer)


@pytest.fixture
def M(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)                 # never build the Modal image in-process
    monkeypatch.delitem(sys.modules, "modal_r2_sample", raising=False)
    import modal_r2_sample as M
    return M


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class _Vol:
    def __init__(self): self.n = 0
    def commit(self): self.n += 1


def _decorator_kwargs(fn_name):
    tree = ast.parse((R2 / "modal_r2_sample.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            call = next(d for d in n.decorator_list if isinstance(d, ast.Call) and ast.unparse(d.func) == "app.function")
            return {k.arg: k.value for k in call.keywords if k.arg}
    raise AssertionError(fn_name)


# ---- kind table ------------------------------------------------------------------------------------------------------------------------------
def test_kind_table(M):
    a2 = M.KINDS["a2sample"]
    assert (a2["timeout"], a2["deadline"], a2["gpu"], a2["k"], a2["max_tokens"], a2["max_model_len"]) == (2200, 2188, "H200", 4, 4096, 8192)
    assert a2["seeds"] == M.SEEDS_A2_C == "/code/a2_seeds.json" and a2["checkpoint_every_s"] <= 120
    assert M.KINDS["sample"] == {"timeout": 2700, "deadline": 2688, "gpu": "H200", "k": 4}             # kind sample unchanged
    assert R.SAMPLE_MAX_TOKENS == 2048 and R.SAMPLING_PARAMS["max_tokens"] == 2048
    kw = _decorator_kwargs("remote_a2sample")
    assert isinstance(kw["timeout"], ast.Constant) and kw["timeout"].value == 2200 and kw["gpu"].value == "H200"
    assert M.RESULT_FILE["a2sample"] == "result.json" and M.sample_run_kwargs("sample") == {}
    assert M.sample_run_kwargs("a2sample") == {"kind": "a2sample", "max_tokens": 4096, "max_model_len": 8192, "checkpoint_every_s": a2["checkpoint_every_s"]}
    src = (R2 / "modal_r2_sample.py").read_text()
    assert '"a2sample": remote_a2sample' in src and src.count('"kind must be smoke|sample|a2sample|a2sample2"') == 2
    # worst case at H200 $0.001414/s: (2200 + 100) x 0.001414 = $3.25 = the prereg's sample cap
    assert round((a2["timeout"] + 100) * 0.001414, 2) <= 3.25


def test_vllm_context_is_8192_and_fits():
    assert R.vllm_max_model_len() == 8192 and R.vllm_max_model_len(R.vllm_merged_cmd("/m")) == 8192 and R.vllm_max_model_len(R.vllm_lora_cmd()) == 8192
    ok = R.fit_report([600, 1800, 1200], 4096, 8192)
    assert ok["ok"] and ok["max_prompt_tokens"] == 1800 and ok["headroom"] == 8192 - 1800 - 4096
    assert R.fit_report([4097], 4096, 8192)["ok"] is False and R.fit_report([4096], 4096, 8192)["ok"] is True and R.fit_report([], 4096, 8192)["ok"] is False


# ---- max_tokens reaches every request body ---------------------------------------------------------------------------------------------------
def test_twin_a2_sends_4096_on_every_request(tmp_path):
    r = R.stage_twin_sample(TOKDIR, free_port(), n_items=6, k=2, out_dir=str(tmp_path), max_tokens=4096, kind="a2sample", max_model_len=8192,
                            checkpoint_every_s=60)
    assert r["ok"] and r["sampling_params_sent"], r
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["kind"] == "a2sample" and res["sampling_params"]["max_tokens"] == 4096 and res["context_fit"]["ok"]
    recs = [json.loads(l) for l in (tmp_path / "samples.jsonl").read_text().splitlines()]
    trunc = [x for x in recs if x["finish_reason"] == "length"]
    assert trunc and all(x["n_tokens"] == 4096 for x in trunc)                                         # cut at 4096, not at 2048


def test_twin_default_still_sends_2048(tmp_path):
    srv = R.fake_server(port := free_port())
    try:
        R.run_sample(time.time(), 600, 588, None, R.twin_items(3), 2, str(tmp_path), concurrency=2, start_server=R._twin_start,
                     base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, p0_s=30)
        assert {b["max_tokens"] for b in srv.bodies} == {2048}
    finally:
        srv.shutdown()


def test_client_cap(monkeypatch):
    seen = []
    monkeypatch.setattr(ps.Client, "complete", lambda self, ids, seed, max_tokens, temperature, top_p: seen.append((max_tokens, temperature, top_p)))
    R.SampleClient("http://x", model="m", max_tokens=4096).complete([1], 0)
    R.SampleClient("http://x", model="m").complete([1], 0)
    R.SampleClient("http://x", model="m", max_tokens=4096).complete([1], 0, max_tokens=7)
    assert seen == [(4096, 1.0, 1.0), (2048, 1.0, 1.0), (7, 1.0, 1.0)]


def test_context_overflow_stops_before_the_server(tmp_path):
    started = []
    r = R.run_sample(time.time(), 600, 588, None, R.twin_items(2), 2, str(tmp_path), start_server=lambda p: started.append(p),
                     tokdir=TOKDIR, exit_fn=lambda c: None, max_tokens=4096, max_model_len=4100, kind="a2sample")
    assert r["verdict"] == "STOP_context_overflow" and not started and not r["context_fit"]["ok"]
    assert json.loads((tmp_path / "result.json").read_text())["verdict"] == "STOP_context_overflow"


# ---- partial results: per-record flush, periodic commit, result.json while running and at the deadline -----------------------------------------
def test_checkpoint_writer_running_and_commit():
    vol, got = _Vol(), []
    w = R.CheckpointWriter(vol, 1.0, time.time() + 600, got.append).start()
    time.sleep(3.5); w.stop()
    assert got and set(got) == {"RUNNING"} and vol.n == len(got) == len(w.writes)


def test_checkpoint_writer_deadline_partial():
    vol, got = _Vol(), []
    w = R.CheckpointWriter(vol, 600, time.time() + R.DEADLINE_WRITE_LEAD_S + 1.5, got.append).start()
    time.sleep(3.5); w.stop()
    assert got == ["DEADLINE_PARTIAL"] and vol.n == 1


def test_run_sample_writes_partial_results_while_sampling(tmp_path):
    port = free_port(); srv = R.fake_server(port, merged=True, delay=lambda b: 0.8); vol = _Vol(); seen = []
    stock = R._write_json
    def spy(path, obj):
        if Path(path).name == "result.json": seen.append((obj["verdict"], obj.get("records")))
        stock(path, obj)
    try:
        R._write_json = spy
        r = R.run_sample(time.time(), 600, 588, vol, R.twin_items(4), 1, str(tmp_path), concurrency=1, start_server=R._twin_start,
                         base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, p0_s=30, merged_path="/twin/merged",
                         kind="a2sample", max_tokens=4096, max_model_len=8192, checkpoint_every_s=1)
    finally:
        R._write_json = stock; srv.shutdown()
    assert r["verdict"] == "DONE" and r["requests"] == 4 and r["checkpoint_writes"] >= 1
    running = [n for v, n in seen if v == "RUNNING"]
    assert running and all(0 <= n <= 4 for n in running) and seen[-1][0] == "DONE"
    assert vol.n >= r["checkpoint_writes"]


def test_read_records_skips_a_partial_line(tmp_path):
    p = tmp_path / "s.jsonl"; p.write_text('{"a": 1}\n{"b": 2}\n{"c": ')
    assert R.read_records(p) == [{"a": 1}, {"b": 2}]


# ---- seeds path and out dir ------------------------------------------------------------------------------------------------------------------
def test_body_uses_a2_seeds_and_out_dir(tmp_path, monkeypatch, M):
    calls = {}
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(M, "merged_dir_report", lambda path, sha: {"ok": True, "state": "done"})
    monkeypatch.setattr(M, "PATHS", []); monkeypatch.setattr(M, "volume", _Vol(), raising=False)
    monkeypatch.setattr(R, "read_seeds", lambda p: calls.setdefault("seeds", p) and [{"seed": 340000, "stratum": "L3-full"}])
    monkeypatch.setattr(R, "build_seed_items", lambda s: [{"id": "x"}])
    def fake_run(launch, t, dl, vol, items, k, out, **kw):
        calls.update(t=t, dl=dl, k=k, out=out, kw=kw); return {"verdict": "DONE"}
    monkeypatch.setattr(R, "run_sample", fake_run)
    M._body("a2sample", time.time())
    assert calls["seeds"] == "/code/a2_seeds.json" and calls["out"] == "/mnt/halo/pivot/r2_a2sample"
    assert (calls["t"], calls["dl"], calls["k"]) == (2200, 2188, 4) and calls["kw"]["max_tokens"] == 4096 and calls["kw"]["max_model_len"] == 8192
    assert calls["kw"]["kind"] == "a2sample" and calls["kw"]["checkpoint_every_s"] == M.CHECKPOINT_EVERY_S and calls["kw"]["merged_path"] == M.MERGED_C
    calls.clear(); M._body("sample", time.time())
    assert calls["seeds"] == "/code/r2_seeds.json" and calls["out"] == "/mnt/halo/pivot/r2_sample" and "max_tokens" not in calls["kw"]
    assert M.SEEDS_A2_LOCAL == HERE / "out" / "a2_seeds.json"


def test_preflight_covers_a2sample(monkeypatch, M):
    import convert_adapter as CA, pivot_modal_lib as L
    monkeypatch.setattr(M, "PATHS", [])
    monkeypatch.setattr(L, "preflight_report", lambda mods, extra_paths=(): {"ok": True})
    monkeypatch.setattr(L, "vllm_cli_has_flags", lambda flags: {"ok": True})
    monkeypatch.setattr(M, "lora_support_report", lambda: {"supported": True}); monkeypatch.setattr(M, "adapter_report", lambda: {"ok": True})
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(CA, "vllm_name_check", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(M, "merged_dir_report", lambda path, sha: {"ok": True, "state": "done"})
    paths, twin = [], {}
    monkeypatch.setattr(R, "read_seeds", lambda p: paths.append(p) or [{"seed": 340000 + i, "stratum": "L3-full"} for i in range(3)])
    monkeypatch.setattr(R, "build_seed_items", lambda s: [{"id": f"i{x['seed']}", "prompt": "p" * (x["seed"] - 339990)} for x in s])
    monkeypatch.setattr(R, "stage_twin_sample", lambda tokdir, port, merged, **kw: twin.update(kw) or {"ok": True})
    monkeypatch.setattr(ps, "Renderer", _FakeRenderer)
    rep = M._preflight_body("a2sample", 2188)
    assert rep["ok"] and rep["args"]["match"] and set(paths) == {"/code/a2_seeds.json"} and rep["seeds"]["n_items"] == 3
    assert rep["context_fit"]["ok"] and rep["context_fit"]["max_tokens"] == 4096 and rep["context_fit"]["max_model_len"] == 8192
    assert twin["max_tokens"] == 4096 and twin["kind"] == "a2sample"
    assert M._preflight_body("a2sample", 2688)["ok"] is False                                         # a wrong launcher deadline fails
    monkeypatch.setattr(R, "fit_report", lambda *a: {"ok": False})
    assert M._preflight_body("a2sample", 2188)["ok"] is False                                         # a prompt that would not fit fails
    paths.clear(); twin.clear()
    assert M._preflight_body("sample", 2688)["ok"] and set(paths) == {"/code/r2_seeds.json"} and twin == {} and "context_fit" not in M._preflight_body("sample", 2688)


# ---- kind a2sample2 (PREREG_GRPO_A2.md amendment 2): a2sample on the next 600 pool items, into its own volume dir ---------------------------------
def test_a2sample2_kind_table(M):
    a2, b = M.KINDS["a2sample"], M.KINDS["a2sample2"]
    assert {k: v for k, v in b.items() if k != "seeds"} == {k: v for k, v in a2.items() if k != "seeds"}
    assert (b["timeout"], b["deadline"], b["gpu"], b["k"], b["max_tokens"], b["max_model_len"]) == (2200, 2188, "H200", 4, 4096, 8192)
    assert b["checkpoint_every_s"] == M.CHECKPOINT_EVERY_S and M.RESULT_FILE["a2sample2"] == "result.json" and "a2sample2" in M.SAMPLE_KINDS
    assert M.sample_run_kwargs("a2sample2") == {"kind": "a2sample2", "max_tokens": 4096, "max_model_len": 8192, "checkpoint_every_s": M.CHECKPOINT_EVERY_S}
    kw = _decorator_kwargs("remote_a2sample2")
    assert isinstance(kw["timeout"], ast.Constant) and kw["timeout"].value == 2200 and kw["gpu"].value == "H200"
    assert '"a2sample2": remote_a2sample2' in (R2 / "modal_r2_sample.py").read_text()
    assert a2["seeds"] == "/code/a2_seeds.json"                                                     # kind a2sample unchanged


def test_a2sample2_seeds_path(M):
    assert M.seeds_path("a2sample2") == M.SEEDS_A2S2_C == "/code/a2_seeds2.json" != M.seeds_path("a2sample")
    assert M.SEEDS_A2S2_LOCAL == HERE / "out" / "a2_seeds2.json"


def test_a2sample2_out_dir_distinct(M):
    assert M.out_dir("a2sample2") == "/mnt/halo/pivot/r2_a2sample2" and M.out_dir("a2sample") == "/mnt/halo/pivot/r2_a2sample"
    assert len({M.out_dir(k) for k in M.KINDS}) == len(M.KINDS)


def test_body_a2sample2_seeds_out_and_max_tokens(monkeypatch, M):
    calls = {}
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(M, "merged_dir_report", lambda path, sha: {"ok": True, "state": "done"})
    monkeypatch.setattr(M, "PATHS", []); monkeypatch.setattr(M, "volume", _Vol(), raising=False)
    monkeypatch.setattr(R, "read_seeds", lambda p: calls.setdefault("seeds", p) and [{"seed": 341000, "stratum": "L3-full"}])
    monkeypatch.setattr(R, "build_seed_items", lambda s: [{"id": "x"}])
    def fake_run(launch, t, dl, vol, items, k, out, **kw):
        calls.update(t=t, dl=dl, k=k, out=out, kw=kw); return {"verdict": "DONE"}
    monkeypatch.setattr(R, "run_sample", fake_run)
    M._body("a2sample2", time.time())
    assert calls["seeds"] == "/code/a2_seeds2.json" and calls["out"] == "/mnt/halo/pivot/r2_a2sample2" != "/mnt/halo/pivot/r2_a2sample"
    assert (calls["t"], calls["dl"], calls["k"]) == (2200, 2188, 4) and calls["kw"]["max_tokens"] == 4096 and calls["kw"]["max_model_len"] == 8192
    assert calls["kw"]["kind"] == "a2sample2" and calls["kw"]["checkpoint_every_s"] == M.CHECKPOINT_EVERY_S


def test_preflight_covers_a2sample2(monkeypatch, M):
    import convert_adapter as CA, pivot_modal_lib as L
    monkeypatch.setattr(M, "PATHS", [])
    monkeypatch.setattr(L, "preflight_report", lambda mods, extra_paths=(): {"ok": True})
    monkeypatch.setattr(L, "vllm_cli_has_flags", lambda flags: {"ok": True})
    monkeypatch.setattr(M, "lora_support_report", lambda: {"supported": True}); monkeypatch.setattr(M, "adapter_report", lambda: {"ok": True})
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(CA, "vllm_name_check", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(M, "merged_dir_report", lambda path, sha: {"ok": True, "state": "done"})
    paths, twin = [], {}
    monkeypatch.setattr(R, "read_seeds", lambda p: paths.append(p) or [{"seed": 341000 + i, "stratum": "L3-full"} for i in range(3)])
    monkeypatch.setattr(R, "build_seed_items", lambda s: [{"id": f"i{x['seed']}", "prompt": "p" * (x["seed"] - 340990)} for x in s])
    monkeypatch.setattr(R, "stage_twin_sample", lambda tokdir, port, merged, **kw: twin.update(kw) or {"ok": True})
    monkeypatch.setattr(ps, "Renderer", _FakeRenderer)
    rep = M._preflight_body("a2sample2", 2188)
    assert rep["ok"] and rep["args"]["match"] and set(paths) == {"/code/a2_seeds2.json"} and rep["seeds"]["path"] == "/code/a2_seeds2.json"
    assert rep["context_fit"]["ok"] and rep["context_fit"]["max_tokens"] == 4096 and rep["context_fit"]["max_model_len"] == 8192
    assert twin["max_tokens"] == 4096 and twin["kind"] == "a2sample2"
    assert M._preflight_body("a2sample2", 2688)["ok"] is False                                        # a wrong launcher deadline fails
    monkeypatch.setattr(R, "read_seeds", lambda p: (_ for _ in ()).throw(FileNotFoundError(p)))
    assert M._preflight_body("a2sample2", 2188)["ok"] is False                                        # a missing a2_seeds2.json fails

"""CPU tests for the round-2 sampler (r2_sample_stage.py, modal_r2_sample.py), the HF/peft scorer (hf_score_stage.py, modal_r2_hfscore.py) and
compare_lp.py. No GPU, no model, no network beyond 127.0.0.1; the torch-backed tests skip where torch is absent."""
import ast, hashlib, json, socket, subprocess, sys, time
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import r2_sample_stage as R
import compare_lp as C
import hf_score_stage as H
import pivot_modal_lib as L
import pivot_sample as ps

S1_KEYS = {"id", "stratum", "seed", "j", "req_seed", "prompt_tokens", "text", "n_tokens", "finish_reason", "finished"}
TOKDIR = str(HERE.parent / "tok")


class _FakeRenderer:
    """Stands in for pivot_sample.Renderer where transformers or the tokenizer.json is absent; the twins never decode prompts."""
    def __init__(self, tokdir): pass
    def ids(self, messages): return [ord(c) % 997 for c in str(messages)][:64]


def _real_renderer_available():
    try:
        import transformers  # noqa: F401
    except ImportError:
        return False
    return Path(TOKDIR, "tokenizer.json").is_file()


@pytest.fixture(autouse=True)
def renderer(monkeypatch):
    if not _real_renderer_available(): monkeypatch.setattr(ps, "Renderer", _FakeRenderer)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


# ---- twins -------------------------------------------------------------------------------------------------------------------------------
def test_twin_smoke_passes(tmp_path):
    r = R.stage_twin_smoke(TOKDIR, free_port(), out_dir=str(tmp_path))
    assert r["ok"], r
    assert r["checks"] == {"adapter_differs": True, "first_tokens_sane": True, "end_of_thinking_handled": True, "hf_consistent": True,
                           "lora_logprobs_differ": True}
    saved = json.loads((tmp_path / "smoke_result.json").read_text())
    sc = saved["score"]
    assert len(sc["vllm_base_lp"]) == len(sc["vllm_lora_lp"]) == len(R.TWIN_SCORE["cont_ids"]) == sc["n_cont"]
    assert saved["checks"]["lora_logprobs_differ"]["mean_abs_diff"] == pytest.approx(0.02)
    assert saved["checks"]["lora_logprobs_differ"]["n_gt_eps"] == sc["n_cont"]
    assert saved["per_prompt"]["twin-1"]["sample"]["finish_reason"] == "length"            # the truncated variant ran
    assert saved["per_prompt"]["twin-0"]["sample"]["answer_has_claim"] is True


def test_twin_sample_passes(tmp_path):
    r = R.stage_twin_sample(TOKDIR, free_port(), n_items=6, k=2, out_dir=str(tmp_path))
    assert r["ok"], r
    assert r["requests"] == 12 and r["complete_items"] == 6
    assert r["finish_reason_counts"] == {"stop": 6, "length": 6}
    assert r["sampling_params_sent"] is True


# ---- smoke check logic on crafted responses ------------------------------------------------------------------------------------------------
def _greedy(text, top1=("<|message_model|>", -0.1)):
    return {"text": text, "n_tokens": 48, "finish_reason": "length", "finished": False, "top_logprobs": [list(top1), ["x", -3.0]],
            "first_tokens": ["<|message_model|>", "<|content_thinking|>", "a", "b"]}


def _sample(text, fr):
    return R.sample_features({"text": text, "n_tokens": 500, "finish_reason": fr, "finished": fr == "stop"})


GOOD = "<|message_model|><|content_thinking|>t<|end_message|><|message_model|><|content_text|>CLAIM x<|end_message|>"
REF = {"p0": {"finished": True, "n_tokens": 450}, "p1": {"finished": True, "n_tokens": 450}, "p2": {"finished": True, "n_tokens": 450}}


def _score(base, lora, n=4):
    return {"id": "s", "n_prompt": 10, "n_cont": n, "vllm_base_lp": [base] * n, "vllm_lora_lp": [lora] * n}


GOOD_SCORE = _score(-1.0, -1.1)


def _per(base_text, lora_text, sample_text, lora_top1=("<|message_model|>", -0.1)):
    return {f"p{i}": {"greedy": {"base": _greedy(base_text), "lora": _greedy(lora_text, lora_top1)}, "sample": _sample(sample_text, "stop")} for i in range(3)}


def test_checks_pass_on_good_responses():
    c = R.smoke_checks(_per("base", "lora", GOOD), REF, GOOD_SCORE)
    assert c["ok"], c
    assert R.smoke_checks(_per("base", "lora", GOOD), REF)["ok"] is False                    # no score sequence: the LoRA check cannot pass


def test_adapter_differs_false_when_identical():
    c = R.smoke_checks(_per("same", "same", GOOD), REF, GOOD_SCORE)
    assert c["adapter_differs"]["pass"] is False and c["ok"] is False
    # a top-1 log-prob shift above 1e-3 alone counts as a difference; below it does not
    assert R.smoke_checks(_per("same", "same", GOOD, ("<|message_model|>", -0.102)), REF)["adapter_differs"]["pass"] is True
    assert R.smoke_checks(_per("same", "same", GOOD, ("<|message_model|>", -0.1005)), REF)["adapter_differs"]["pass"] is False


def test_end_of_thinking_false_when_finished_sample_lacks_triple():
    per = _per("base", "lora", GOOD)
    per["p1"]["sample"] = _sample("<|message_model|><|content_thinking|>t<|content_text|>CLAIM<|end_message|>", "stop")
    c = R.smoke_checks(per, REF, GOOD_SCORE)
    assert c["end_of_thinking_handled"]["pass"] is False and c["ok"] is False
    # a truncated sample without the triple does not count against it
    per["p1"]["sample"] = _sample("<|message_model|><|content_thinking|>t t t", "length")
    assert R.smoke_checks(per, {k: v for k, v in REF.items() if k != "p1"})["end_of_thinking_handled"]["pass"] is True


def test_first_tokens_and_hf_consistency():
    per = _per("base", "lora", GOOD)
    per["p2"]["greedy"]["base"]["first_tokens"] = ["<|message_model|>", "<|content_text|>"]
    assert R.smoke_checks(per, REF)["first_tokens_sane"]["pass"] is False
    per = _per("base", "lora", GOOD)
    far = {"p0": {"finished": False, "n_tokens": 2048}, "p1": {"finished": True, "n_tokens": 450}, "p2": {"finished": True, "n_tokens": 450}}
    assert R.smoke_checks(per, far)["hf_consistent"]["pass"] is True                       # 2 of 3 agree
    far["p1"] = {"finished": False, "n_tokens": 2048}
    c = R.smoke_checks(per, far)["hf_consistent"]
    assert c["pass"] is False and c["agree"] == 1
    assert R.smoke_checks(per, {})["hf_consistent"]["pass"] is False                       # no reference is a failure, not a pass


# ---- run_sample schema, deadline path, server-not-ready path --------------------------------------------------------------------------------
def test_run_sample_records_have_s1_schema(tmp_path):
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_sample(time.time(), 600, 588, None, R.twin_items(4), 4, str(tmp_path), concurrency=4, start_server=R._twin_start,
                         base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, p0_s=30)
    finally:
        srv.shutdown()
    assert r["verdict"] == "DONE" and r["requests"] == 16
    recs = [json.loads(l) for l in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert len(recs) == 16 and all(set(x) == S1_KEYS for x in recs)
    assert set(R.S1_RECORD_KEYS) == S1_KEYS
    assert all(x["req_seed"] == 10 * x["seed"] + x["j"] for x in recs)
    res = json.loads((tmp_path / "result.json").read_text())
    for key in ("n_items", "k", "requests", "errors", "finished", "mean_n_tokens", "throughput", "deadline_hit", "server_ready_since_launch",
                "per_stratum", "complete_items"):
        assert key in res, key
    # the fake server truncates request seeds with seed % 5 == 1, i.e. j == 1 of every item: 3 of 4 finish
    assert res["complete_items"] == 4 and res["finished"] == 12 and res["schema_ok"] and res["deadline_hit"] is False
    assert res["finish_reason_counts"] == {"stop": 12, "length": 4}


def test_run_sample_deadline_already_passed(tmp_path):
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_sample(time.time() - 10_000, 600, 588, None, R.twin_items(4), 4, str(tmp_path), concurrency=4, start_server=R._twin_start,
                         base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None)
    finally:
        srv.shutdown()
    assert r["requests"] == 0 and r["deadline_hit"] is True
    assert (tmp_path / "samples.jsonl").read_text() == ""
    assert json.loads((tmp_path / "result.json").read_text())["verdict"] == "DEADLINE_HIT"


def test_run_sample_keeps_previous_samples(tmp_path):
    (tmp_path / "samples.jsonl").write_text('{"old": 1}\n')
    class Dead:
        def poll(self): return 1
    r = R.run_sample(time.time(), 600, 588, None, R.twin_items(2), 2, str(tmp_path), start_server=lambda p: (Dead(), open(p, "w")),
                     base_url="http://127.0.0.1:1", exit_fn=lambda c: None, p0_s=5)
    assert r["verdict"] == "STOP_server_not_ready" and r["requests"] == 0
    assert [p.name for p in tmp_path.glob("samples.prev-*.jsonl")] and (tmp_path / "result.json").is_file()


def test_run_smoke_deadline_skips_every_request(tmp_path):
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_smoke(time.time() - 10_000, 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start,
                        base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None)
    finally:
        srv.shutdown()
    assert r["requests"] == 0 and len(r["skipped"]) == 9 and r["ok"] is False
    assert json.loads((tmp_path / "smoke_result.json").read_text())["verdict"] == "DEADLINE_SKIPPED"


# ---- complete() ---------------------------------------------------------------------------------------------------------------------------
def test_complete_never_raises_and_reads_logprobs():
    assert R.complete("http://127.0.0.1:1", R.LORA_NAME, [1, 2], 0, 8, 0.0, timeout=2)["finish_reason"] == "error"
    port = free_port(); srv = R.fake_server(port)
    try:
        url = f"http://127.0.0.1:{port}"
        bad = R.complete(url, "no-such-model", [1, 2], 0, 8, 0.0)
        assert bad["finish_reason"] == "error" and "404" in bad["error"]
        g = R.complete(url, R.LORA_NAME, [1, 2], 0, 48, 0.0, logprobs=5)
        assert g["first_tokens"][:2] == ["<|message_model|>", "<|content_thinking|>"] and len(g["first_tokens"]) == 4
        assert len(g["top_logprobs"]) == 5 and g["top_logprobs"][0] == ["<|message_model|>", -0.05]
        assert "top_logprobs" not in R.complete(url, R.BASE_NAME, [1], 0, 8, 0.0)
        cut = R.complete(url, R.LORA_NAME, [1], 1001, 2048, 1.0)
        assert cut["finish_reason"] == "length" and cut["n_tokens"] == 2048 and cut["finished"] is False
    finally:
        srv.shutdown()


# ---- vLLM command, seeds file -------------------------------------------------------------------------------------------------------------
def test_vllm_lora_cmd_flags():
    before = list(L.VLLM_CMD)
    cmd = R.vllm_lora_cmd()
    assert cmd[:len(before)] == before and L.VLLM_CMD == before
    assert cmd[len(before):] == ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1", "--lora-modules",
                                 "ckpt50=/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"]
    eager = R.vllm_lora_cmd(lora_path="/x", enforce_eager=True)
    assert eager[-1] == "--enforce-eager" and "ckpt50=/x" in eager and L.VLLM_CMD == before


def test_read_seeds_checks_sha(tmp_path):
    items = [{"seed": 300001, "stratum": "L3-full"}, {"seed": 300002, "stratum": "L1-full"}]
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"items": items, "sha256": hashlib.sha256(json.dumps(items).encode()).hexdigest()}))
    assert R.read_seeds(p) == items
    p.write_text(json.dumps({"items": items, "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        R.read_seeds(p)


# ---- Modal file -----------------------------------------------------------------------------------------------------------------------------
def _decorator_kwargs(fn_name):
    tree = ast.parse((HERE / "modal_r2_sample.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            call = next(d for d in n.decorator_list if isinstance(d, ast.Call) and ast.unparse(d.func) == "app.function")
            return {k.arg: k.value for k in call.keywords if k.arg}
    raise AssertionError(fn_name)


def _import_modal_file_without_modal():
    code = ("import sys; sys.modules['modal'] = None; sys.path.insert(0, %r); import modal_r2_sample as M; "
            "print(M.HAS_MODAL, M.app is None, M.KINDS['sample']['timeout'] == M.SAMPLE_T)" % str(HERE))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)


def test_decorator_timeouts_are_literals_equal_to_kinds(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)                                        # never build the Modal image in-process
    monkeypatch.delitem(sys.modules, "modal_r2_sample", raising=False)
    import modal_r2_sample as M
    for fn, kind in (("remote_smoke", "smoke"), ("remote_sample", "sample")):
        kw = _decorator_kwargs(fn)
        assert isinstance(kw["timeout"], ast.Constant), f"{fn}: decorator timeout must be a literal"
        assert kw["timeout"].value == M.KINDS[kind]["timeout"], fn
        assert kw["gpu"].value == M.KINDS[kind]["gpu"], fn
        assert M.KINDS[kind]["deadline"] == M.KINDS[kind]["timeout"] - 12
    pf = _decorator_kwargs("preflight")
    assert (pf["timeout"].value, pf["cpu"].value, pf["memory"].value) == (420, 2.0, 8192) and "gpu" not in pf
    assert M.KINDS["sample"]["k"] == M.SAMPLE_K
    assert M.KINDS["smoke"] == {"timeout": 330, "deadline": 318, "gpu": "A100-80GB"}      # A100-80GB: (330 + 100) s x $0.000694/s < $0.30


def test_module_imports_without_modal():
    out = _import_modal_file_without_modal()
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["False", "True", "True"]


def test_modal_functions_are_module_scope():
    tree = ast.parse((HERE / "modal_r2_sample.py").read_text())
    guard = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "HAS_MODAL")
    names = {n.name for n in guard.body if isinstance(n, ast.FunctionDef)}
    assert names == {"remote_smoke", "remote_sample", "remote_a2sample", "remote_a2sample2", "preflight", "preflight_main", "main"}


# ---- Fix 1: sampling parameters ------------------------------------------------------------------------------------------------------------
def test_fake_server_receives_round2_sampling_params_on_every_request(tmp_path):
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_sample(time.time(), 600, 588, None, R.twin_items(5), 3, str(tmp_path), concurrency=4, start_server=R._twin_start,
                         base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, p0_s=30)
    finally:
        srv.shutdown()
    assert r["verdict"] == "DONE" and r["requests"] == 15 and len(srv.bodies) == 15
    assert all((b["temperature"], b["top_p"], b["max_tokens"]) == (1.0, 1.0, 2048) for b in srv.bodies), [b["temperature"] for b in srv.bodies]
    assert ps.TEMP != 1.0                                                                  # the parent default the subclass overrides
    want = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 2048, "reasoning_effort": 0.1}
    assert r["sampling_params"] == want and json.loads((tmp_path / "result.json").read_text())["sampling_params"] == want


# ---- Fix 2: report-only LoRA gate ----------------------------------------------------------------------------------------------------------
def test_lora_gate_fails_only_on_explicit_false(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.delitem(sys.modules, "modal_r2_sample", raising=False)
    import modal_r2_sample as M
    assert M.lora_gate({"supported": None, "static_error": "x"}) is True
    assert M.lora_gate({"supported": True}) is True
    assert M.lora_gate({"supported": False}) is False
    src = (HERE / "modal_r2_sample.py").read_text()
    assert 'get("supported") is True' not in src and "lora_gate(rep[\"lora_supported\"])" in src


def test_hf_ref_report_requires_score():
    import modal_r2_sample as M
    ref = json.loads((HERE / "out" / "hf_ref.json").read_text())
    rep = M.hf_ref_report(ref); n = len(ref["score"]["cont_ids"])
    assert rep["ok"] is True and rep["n_score_cont_ids"] == n >= M.MIN_SCORE_CONT
    assert M.hf_ref_report({k: v for k, v in ref.items() if k != "score"})["ok"] is False


def _ref_with(score_extra, n_cont=1024):
    ref = json.loads((HERE / "out" / "hf_ref.json").read_text())
    sc = {"id": "x", "prompt_ids": [1] * 1784, "cont_ids": [2] * n_cont, **score_extra}
    return {**ref, "score": sc}


@pytest.mark.parametrize("n_cont", [128, 1024, 4000])
def test_hf_ref_report_accepts_any_length_from_128(n_cont):
    import modal_r2_sample as M
    rep = M.hf_ref_report(_ref_with({}, n_cont))
    assert rep["ok"] is True and rep["n_score_cont_ids"] == n_cont and rep["merged_reference"]["source"] is None
    assert M.hf_ref_report(_ref_with({}, 127))["ok"] is False


def test_hf_ref_report_merged_reference():
    import modal_r2_sample as M
    hf = M.hf_ref_report(_ref_with({"hf_base_lp": [-1.0] * 1024, "vllm_base_lp_128": [-1.0] * 128}))
    assert hf["ok"] and hf["merged_reference"] == {"source": "hf_base_lp", "n": 1024, "skip_reason": None}
    old = M.hf_ref_report(_ref_with({"vllm_base_lp_128": [-1.0] * 128}))                     # 128-token base vs a 1024 cont: skipped, still ok
    assert old["ok"] and old["merged_reference"]["source"] is None and "1024-token" in old["merged_reference"]["skip_reason"]
    same = M.hf_ref_report(_ref_with({"vllm_base_lp_128": [-1.0] * 128}, 128))
    assert same["ok"] and same["merged_reference"]["source"] == "vllm_base_lp_128"
    assert M.hf_ref_report(_ref_with({"hf_base_lp": [-1.0] * 128}))["ok"] is False          # an HF base of the wrong length is malformed


def test_real_hf_ref_merged_reference():
    ref = json.loads((HERE / "out" / "hf_ref.json").read_text())["score"]
    mr = R.merged_reference(ref)
    if "hf_base_lp" in ref:
        assert mr["ref_base_source"] == "hf_base_lp" and len(mr["ref_base_lp"]) == len(ref["cont_ids"])
    elif len(ref.get("vllm_base_lp_128") or []) != len(ref["cont_ids"]):
        assert mr["ref_base_lp"] is None and mr["ref_skip_reason"]


# ---- Fix 3: per-token log-probs in the smoke ------------------------------------------------------------------------------------------------
def test_score_logprobs_reads_the_actual_token():
    port = free_port(); srv = R.fake_server(port)
    try:
        url = f"http://127.0.0.1:{port}"; p, c = [3, 4, 5], [7, 9, 11, 13]
        b = R.score_logprobs(url, R.BASE_NAME, p, c); lo = R.score_logprobs(url, R.LORA_NAME, p, c)
        body = srv.bodies[-1]
    finally:
        srv.shutdown()
    want = [-0.5 - 0.1 * (i % 7) for i in range(3, 7)]                                    # positions 3..6; odd ones also carry a -0.05 top-1 decoy
    assert b["lp"] == pytest.approx(want) and lo["lp"] == pytest.approx([w - 0.02 for w in want])
    assert body["prompt"] == p + c and body["max_tokens"] == 1 and body["temperature"] == 0.0 and body["prompt_logprobs"] == 0


def test_entry_logprob_parses_defensively():
    assert R._entry_logprob({"7": {"logprob": -1.5, "rank": 1}}, 7) == -1.5
    assert R._entry_logprob({7: -2.0}, 7) == -2.0
    assert R._entry_logprob({"7": -0.25}, 7) == -0.25
    assert R._entry_logprob({"8": -0.25}, 7) is None and R._entry_logprob(None, 7) is None
    assert R._entry_logprob({"7": {"logprob": None}}, 7) is None


def test_score_logprobs_fails_with_reason():
    assert "request failed" in R.score_logprobs("http://127.0.0.1:1", R.BASE_NAME, [1], [2], timeout=2)["error"]

    class NoPL(R.http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            o = json.dumps({"choices": [{"text": "x", "finish_reason": "length"}], "usage": {"completion_tokens": 1}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(o))); self.end_headers(); self.wfile.write(o)
    port = free_port(); srv = R.socketserver.TCPServer(("127.0.0.1", port), NoPL)
    R.threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = R.score_logprobs(f"http://127.0.0.1:{port}", R.BASE_NAME, [1, 2], [3])
    finally:
        srv.shutdown(); srv.server_close()
    assert r["lp"] is None and "prompt_logprobs missing" in r["error"]


def test_lora_logprobs_check_cases():
    assert R.lora_logprobs_check(None)["pass"] is False
    ign = R.lora_logprobs_check(_score(-1.0, -1.0))
    assert ign["pass"] is False and "not applied" in ign["reason"] and ign["mean_abs_diff"] == 0.0
    assert R.lora_logprobs_check(_score(-1.0, -1.0005))["pass"] is False                   # below 1e-3
    ok = R.lora_logprobs_check({**_score(-1.0, -1.0), "vllm_lora_lp": [-1.0, -1.0, -1.0, -1.1]})
    assert ok["pass"] is True and ok["max_abs_diff"] == pytest.approx(0.1) and ok["n_gt_eps"] == 1 and ok["mean_abs_diff"] == pytest.approx(0.025)
    err = R.lora_logprobs_check({**_score(-1.0, -1.1), "vllm_lora_lp": None, "lora_error": "prompt_logprobs missing from the response"})
    assert err["pass"] is False and "prompt_logprobs missing" in err["reason"]
    assert R.lora_logprobs_check({**_score(-1.0, -1.1), "n_cont": 128})["pass"] is False    # wrong length


def test_smoke_scores_first_and_detects_ignored_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "fake_prompt_logprobs", lambda model, seq: [None] + [{str(t): {"logprob": -0.7}} for t in seq[1:]])   # adapter ignored
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_smoke(time.time(), 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start,
                        base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, score=R.TWIN_SCORE)
        bodies = list(srv.bodies)
    finally:
        srv.shutdown()
    assert [(b["model"], "prompt_logprobs" in b) for b in bodies[:2]] == [(R.BASE_NAME, True), (R.LORA_NAME, True)]
    assert not any("prompt_logprobs" in b for b in bodies[2:]) and r["requests"] == 11
    chk = r["checks"]["lora_logprobs_differ"]
    assert chk["pass"] is False and chk["mean_abs_diff"] == 0.0 and r["ok"] is False
    assert r["checks"]["adapter_differs"]["pass"] is True                                   # the greedy texts differ in the fake: only the log-prob check catches it


def test_run_smoke_deadline_skips_scoring_too(tmp_path):
    port = free_port(); srv = R.fake_server(port)
    try:
        r = R.run_smoke(time.time() - 10_000, 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start,
                        base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, score=R.TWIN_SCORE)
    finally:
        srv.shutdown()
    assert r["requests"] == 0 and r["skipped"][:2] == ["score/base", "score/lora"] and len(r["skipped"]) == 11
    assert r["checks"]["lora_logprobs_differ"]["pass"] is False


# ---- compare_lp ---------------------------------------------------------------------------------------------------------------------------
def _lp(n, base, shift_lora, vb=0.0, vl=0.0, vlora_from_base=False):
    """HF base/lora and vLLM base/lora arrays: per-position base values, the adapter's shift, and vLLM noise offsets."""
    hb = [base + 0.01 * (i % 5) for i in range(n)]; hl = [x + shift_lora * (1 if i % 2 else -1) for i, x in enumerate(hb)]
    vbase = [x + vb for x in hb]; vlora = list(vbase) if vlora_from_base else [x + vl for x in hl]
    return {"vllm_base_lp": vbase, "vllm_lora_lp": vlora}, {"hf_base_lp": hb, "hf_lora_lp": hl}


def test_compare_lora_applied():
    v, h = _lp(128, -1.0, 0.3, vb=0.01, vl=-0.02)
    r = C.compare(v, h)
    assert r["verdict"] == "LORA_APPLIED", r
    assert r["hf_lora_vs_hf_base"]["mean_abs_diff"] == pytest.approx(0.3) and r["n"] == 128
    assert C.compare({"score": v, "ok": True}, h)["verdict"] == "LORA_APPLIED"              # a whole smoke_result.json is accepted


def test_compare_lora_ignored():
    v, h = _lp(128, -1.0, 0.3, vb=0.01, vlora_from_base=True)
    r = C.compare(v, h)
    assert r["verdict"] == "LORA_IGNORED" and r["vllm_lora_vs_vllm_base"]["mean_abs_diff"] == 0.0


def test_compare_inconclusive():
    v, h = _lp(128, -1.0, 0.3, vb=0.2, vl=0.2)                                             # vLLM base drifts from HF by 0.2 > 0.25 x 0.3
    assert C.compare(v, h)["verdict"] == "INCONCLUSIVE"
    v, h = _lp(128, -1.0, 0.005, vlora_from_base=True)                                     # HF effect too small to call it ignored
    assert C.compare(v, h)["verdict"] == "INCONCLUSIVE"
    v, h = _lp(128, -1.0, 0.3)
    assert C.compare({**v, "vllm_lora_lp": None}, h)["verdict"] == "INCONCLUSIVE"
    assert "length mismatch" in C.compare({**v, "vllm_lora_lp": v["vllm_lora_lp"][:-1]}, h)["reason"]


def test_compare_cli(tmp_path):
    v, h = _lp(16, -1.0, 0.3)
    (tmp_path / "s.json").write_text(json.dumps({"ok": True, "score": v})); (tmp_path / "h.json").write_text(json.dumps(h))
    out = subprocess.run([sys.executable, str(HERE / "compare_lp.py"), str(tmp_path / "s.json"), str(tmp_path / "h.json")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["verdict"] == "LORA_APPLIED"


# ---- hf_score_stage -------------------------------------------------------------------------------------------------------------------------
def test_hf_score_twin():
    pytest.importorskip("torch")
    r = H.hf_score_twin()
    assert r["ok"], r


def test_score_tokens_alignment():
    pytest.importorskip("torch")
    events = []
    with __import__("tempfile").TemporaryDirectory() as td:
        H.S._write_fake_adapter(td, 1.0); m = H.build_fake_peft(td, events, {})
        p, c = [1, 2, 3], [4, 5, 6, 7]
        assert H.score_tokens(m, p, c) == pytest.approx(H.reference_logprobs(p, c, True), abs=1e-5)
        with m.disable_adapter(): assert H.score_tokens(m, p, c) == pytest.approx(H.reference_logprobs(p, c, False), abs=1e-5)


def _np_score(model, prompt_ids, cont_ids):
    """numpy stand-in for score_tokens on the fake model where torch is absent: bookkeeping tests only."""
    model.events.append(("forward", "base" if model.disabled else model.active))
    return H.reference_logprobs(prompt_ids, cont_ids, not model.disabled)


class _NpPeft(H.S._FakePeft):
    device = "cpu"


def _np_run(tmp_path, kind, live_scale=None, launch=None, loader=None, monkeypatch=None):
    ad = tmp_path / "ckpt50"
    if not ad.exists(): H.S._write_fake_adapter(str(ad), 1.0)
    events, vol = [], H.S._Vol()
    ld = loader or (lambda d: (H._Gen(_NpPeft(d, events, live_scale or {})), None))
    sc = {"id": "t", "prompt_ids": [1, 2, 3], "cont_ids": [4, 5, 6, 7, 8]}
    r = H.run_hf_score(launch or time.time(), 170, 158, vol, sc, str(tmp_path / kind), loader=ld, adapter_dir=str(ad), exit_fn=lambda c: None)
    return r, events, vol


def test_run_hf_score_bookkeeping_without_torch(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "score_tokens", _np_score)
    r, ev, vol = _np_run(tmp_path, "good")
    assert r["done"] is True and r["hf_lora_lp"] == H.reference_logprobs([1, 2, 3], [4, 5, 6, 7, 8], True)
    assert r["hf_base_lp"] == H.reference_logprobs([1, 2, 3], [4, 5, 6, 7, 8], False)
    assert [e for e in ev if e[0] in ("forward", "disable", "enable")] == [("forward", "default"), ("disable",), ("forward", "base"), ("enable",)]
    fp = r["fingerprint"]; assert fp["file_lora_B_tensors"] == fp["live_lora_B_tensors"] == 2
    saved = json.loads((tmp_path / "good" / "hf_score.json").read_text())
    assert set(saved) >= {"hf_base_lp", "hf_lora_lp", "fingerprint", "since_launch_s"} and vol.n >= 3

    rm, evm, _ = _np_run(tmp_path, "mismatch", live_scale={"default": 1.01})
    assert "live lora_B fingerprint" in rm["error"] and rm["hf_lora_lp"] is None and not any(e[0] == "forward" for e in evm)
    rd, evd, _ = _np_run(tmp_path, "late", launch=time.time() - 10_000)
    assert rd["skipped"] == ["lora", "base"] and rd["done"] is False and not any(e[0] == "forward" for e in evd)


def test_run_hf_score_records_scoring_error(tmp_path, monkeypatch):
    def boom(model, p, c):
        if model.disabled: raise RuntimeError("cuda oom")
        return [0.0] * len(c)
    monkeypatch.setattr(H, "score_tokens", boom)
    r, _, _ = _np_run(tmp_path, "err")
    assert r["hf_lora_lp"] == [0.0] * 5 and r["hf_base_lp"] is None and "cuda oom" in r["base_error"] and r["done"] is False


# ---- modal_r2_hfscore ----------------------------------------------------------------------------------------------------------------------
def test_hfscore_modal_file(monkeypatch):
    tree = ast.parse((HERE / "modal_r2_hfscore.py").read_text())
    guard = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "HAS_MODAL")
    fns = {n.name: n for n in guard.body if isinstance(n, ast.FunctionDef)}
    assert set(fns) == {"remote_hfscore", "preflight", "preflight_main", "main"}
    kw = {k.arg: k.value for d in fns["remote_hfscore"].decorator_list if isinstance(d, ast.Call) for k in d.keywords if k.arg}
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.delitem(sys.modules, "modal_r2_hfscore", raising=False)
    import modal_r2_hfscore as MH
    assert MH.app is None and MH.HAS_MODAL is False
    assert isinstance(kw["timeout"], ast.Constant) and kw["timeout"].value == MH.KINDS["hfscore"]["timeout"] == 170 and kw["gpu"].value == "H100"
    assert MH.KINDS["hfscore"]["deadline"] == 158 and MH.IMAGE_REF == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    src = (HERE / "modal_r2_hfscore.py").read_text()
    assert '"[pivot] spawned r2 hfscore call_id' in src.replace("f\"", "\"") and ".spawn(" in src and "pivot-r2-hfscore" in src


# ---- merged serving (CLOUD_SPEC_MERGE) ------------------------------------------------------------------------------------------------------
def test_vllm_merged_cmd_flags():
    before = list(L.VLLM_CMD)
    cmd = R.vllm_merged_cmd("/mnt/halo/pivot/r2_merged/ckpt50", 8123)
    assert L.VLLM_CMD == before and R.MERGED_NAME == R.LORA_NAME == "ckpt50"
    assert cmd == ["vllm", "serve", "/mnt/halo/pivot/r2_merged/ckpt50", "--host", "127.0.0.1", "--port", "8123", "--max-model-len", "8192",
                   "--max-num-seqs", "128", "--gpu-memory-utilization", "0.90", "--served-model-name", "ckpt50", "--enforce-eager"]
    for f in ("--enable-lora", "--lora-modules", "--max-lora-rank", "--max-loras", "--revision"):
        assert f not in cmd
    assert "--enforce-eager" not in R.vllm_merged_cmd("/m", enforce_eager=False)
    assert R.vllm_merged_cmd("/m")[R.vllm_merged_cmd("/m").index("--port") + 1] == str(L.VLLM_PORT)


def test_twin_smoke_merged_passes(tmp_path):
    r = R.stage_twin_smoke(TOKDIR, free_port(), out_dir=str(tmp_path), merged=True)
    assert r["ok"], r
    assert r["checks"] == {"first_tokens_sane": True, "end_of_thinking_handled": True, "hf_consistent": True, "merged_lp_differs": True}
    saved = json.loads((tmp_path / "smoke_result.json").read_text())
    assert saved["mode"] == "merged" and saved["requests"] == 7 and not saved["skipped"]
    sc = saved["score"]
    assert len(sc["vllm_merged_lp"]) == sc["n_cont"] == len(sc["ref_base_lp"]) and "vllm_lora_lp" not in sc and sc["ref_base_source"] == "hf_base_lp"
    assert saved["checks"]["merged_lp_differs"]["mean_abs_diff"] == pytest.approx(0.02)
    assert set(saved["per_prompt"]["twin-0"]["greedy"]) == {"merged"}
    tp = saved["throughput"]
    assert set(tp) >= {"n_started", "n_finished", "completion_tokens", "wall_s", "tok_per_s", "finish_reasons"} and tp["n_finished"] == 8
    assert "throughput" not in saved["checks"]


def test_twin_sample_merged_passes(tmp_path):
    r = R.stage_twin_sample(TOKDIR, free_port(), n_items=6, k=2, out_dir=str(tmp_path), merged=True)
    assert r["ok"], r
    res = json.loads((tmp_path / "result.json").read_text())
    assert res["mode"] == "merged" and res["merged_path"] == "/twin/merged" and res["model"] == "ckpt50" and "lora_path" not in res


def test_merged_fake_server_serves_ckpt50_only():
    port = free_port(); srv = R.fake_server(port, merged=True)
    try:
        url = f"http://127.0.0.1:{port}"
        with R.urllib.request.urlopen(url + "/v1/models", timeout=5) as r: ids = [m["id"] for m in json.loads(r.read())["data"]]
        assert ids == ["ckpt50"]
        assert "404" in R.complete(url, R.BASE_NAME, [1, 2], 0, 8, 0.0)["error"]
        assert R.complete(url, R.MERGED_NAME, [1, 2], 0, 8, 0.0)["finish_reason"] == "length"
    finally:
        srv.shutdown()


def test_merged_smoke_sends_ckpt50_only_in_order(tmp_path):
    port = free_port(); srv = R.fake_server(port, merged=True)
    try:
        r = R.run_smoke(time.time(), 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start, base_url=f"http://127.0.0.1:{port}",
                        tokdir=TOKDIR, exit_fn=lambda c: None, score=R.TWIN_SCORE_MERGED, merged_path="/m")
        bodies = list(srv.bodies)
    finally:
        srv.shutdown()
    assert all(b["model"] == "ckpt50" for b in bodies)
    kinds = ["score" if "prompt_logprobs" in b else ("greedy" if b["temperature"] == 0.0 else "sample") for b in bodies]
    assert kinds == ["score"] + ["greedy"] * 3 + ["sample"] * 3 + ["sample"] * 8       # scoring, short probes, samples, the throughput probe
    tp_bodies = bodies[7:]
    assert sorted(b["seed"] for b in tp_bodies) == list(range(5000, 5008))
    assert all((b["temperature"], b["top_p"], b["max_tokens"]) == (1.0, 1.0, 2048) for b in tp_bodies)
    prompts = {b["seed"]: b["prompt"] for b in tp_bodies}; greedy_prompts = [b["prompt"] for b in bodies[1:4]]
    assert all(prompts[5000 + i] == greedy_prompts[i % 3] for i in range(8))          # the 3 smoke prompts, cycled
    assert r["ok"] is False and r["checks"]["hf_consistent"]["pass"] is False           # no HF reference given


@pytest.mark.parametrize("n_cont", [16, 1024])
def test_twin_smoke_any_length(tmp_path, n_cont):
    for merged in (False, True):
        r = R.stage_twin_smoke(TOKDIR, free_port(), out_dir=str(tmp_path / str(merged)), merged=merged, n_cont=n_cont)
        assert r["ok"], r
        sc = json.loads((tmp_path / str(merged) / "smoke_result.json").read_text())["score"]
        assert sc["n_cont"] == n_cont and len(sc["vllm_merged_lp" if merged else "vllm_lora_lp"]) == n_cont


def test_merged_reference_choice():
    sc = {"cont_ids": [1] * 4}
    assert R.merged_reference({**sc, "hf_base_lp": [-1.0] * 4, "vllm_base_lp_128": [-2.0] * 4})["ref_base_source"] == "hf_base_lp"
    assert R.merged_reference({**sc, "vllm_base_lp_128": [-2.0] * 4})["ref_base_source"] == "vllm_base_lp_128"
    assert R.merged_reference({**sc, "vllm_base_lp": [-2.0] * 4})["ref_base_source"] == "vllm_base_lp"
    short = R.merged_reference({**sc, "vllm_base_lp_128": [-2.0] * 3})
    assert short["ref_base_lp"] is None and "do not cover the 4-token" in short["ref_skip_reason"]
    assert "neither hf_base_lp" in R.merged_reference(sc)["ref_skip_reason"]


def test_merged_lp_check_cases():
    sc = {"n_cont": 4, "vllm_merged_lp": [-1.1] * 4, "ref_base_lp": [-1.0] * 4, "ref_base_source": "hf_base_lp"}
    assert R.merged_lp_check(sc)["pass"] is True and R.merged_lp_check(sc)["mean_abs_diff"] == pytest.approx(0.1)
    assert R.merged_lp_check(sc)["ref_base_source"] == "hf_base_lp"
    skip = R.merged_lp_check({**sc, "ref_base_lp": None, "ref_base_source": None, "ref_skip_reason": "no usable base"})
    assert skip == {"pass": True, "skipped": True, "reason": "no usable base"}                # a skip is not a failure
    assert R.merged_lp_check({**sc, "ref_base_lp": [-1.0] * 3})["pass"] is False            # an HF base of the wrong length fails
    same = R.merged_lp_check({**sc, "vllm_merged_lp": [-1.0005] * 4})
    assert same["pass"] is False and "act like the base" in same["reason"]
    assert "no reference" in R.merged_lp_check({**sc, "ref_base_lp": None})["reason"]
    assert "not run" in R.merged_lp_check({**sc, "vllm_merged_lp": None})["reason"]
    assert "scoring failed" in R.merged_lp_check({**sc, "vllm_merged_lp": None, "merged_error": "boom"})["reason"]
    assert R.merged_lp_check({**sc, "n_cont": 128})["pass"] is False and R.merged_lp_check(None)["pass"] is False


def test_request_timeout():
    assert R.request_timeout(1000, 0) == 600.0
    assert R.request_timeout(100, 0) == 95.0
    assert R.request_timeout(100, 3) == 65.0                                              # 3 later requests keep 10 s each
    assert R.request_timeout(12, 5) == 1.0
    assert R.score_timeout(1000, 6) == 600.0 and R.score_timeout(300, 6) == 235.0             # far from the deadline: request_timeout's value
    assert R.score_timeout(109, 6) == 104.0 and R.score_timeout(150, 6) == 120.0              # floor 120 s, capped by left - 5
    assert R.score_timeout(5, 0) == 1.0


def test_merged_smoke_slow_request_does_not_starve_the_rest(tmp_path, monkeypatch):
    t = [time.time()]; calls = []
    monkeypatch.setattr(R, "_clock", lambda: t[0])

    def fake_complete(url, model, ids, seed, max_tokens, temperature, top_p=1.0, logprobs=None, timeout=600):
        left = deadline - t[0]; calls.append((seed, temperature, timeout, left))
        if temperature > 0 and seed == 1000:                                              # the first sample hangs until its timeout
            t[0] += timeout; return {"text": "", "n_tokens": 0, "finish_reason": "error", "finished": False, "error": "timed out"}
        t[0] += 1.0
        return {"text": R.MSG_MODEL + R.CONTENT_THINKING + "x" + R.END_OF_THINKING + "CLAIM" + R.EOS_MARK, "n_tokens": 30,
                "finish_reason": "stop", "finished": True, "first_tokens": [R.MSG_MODEL, R.CONTENT_THINKING, "x", "y"], "top_logprobs": [["a", -0.1]]}

    def fake_score(url, model, p, c, timeout=600):
        calls.append(("score", None, timeout, deadline - t[0])); t[0] += 1.0; return {"lp": [-1.0] * len(c)}
    monkeypatch.setattr(R, "complete", fake_complete); monkeypatch.setattr(R, "score_logprobs", fake_score)
    launch = t[0]; deadline = launch + 80                                                   # dl 92 -> deadline_end = launch + 80
    port = free_port(); srv = R.fake_server(port, merged=True)                              # answers /v1/models; the requests are faked above
    try:
        r = R.run_smoke(launch, 10_000, 92, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start, base_url=f"http://127.0.0.1:{port}",
                        tokdir=TOKDIR, exit_fn=lambda c: None, score=R.TWIN_SCORE_MERGED, merged_path="/m")
    finally:
        srv.shutdown()
    assert len(calls) == 7 and r["requests"] == 7 and r["skipped"] == [] and r["verdict"] == "DONE"
    assert calls[0][0] == "score" and calls[0][2] == pytest.approx(min(calls[0][3] - 5, 120.0))   # scoring keeps its generous floor
    for j, (_, _, to, left) in enumerate(calls[1:], 1):
        assert to <= min(600.0, left - 5 - 10 * (6 - j)) + 1e-9 and to <= left
    hang = next(c for c in calls if c[0] == 1000)
    assert hang[2] == pytest.approx(hang[3] - 5 - 20)                                       # two samples still to go after it
    assert r["throughput"]["skipped"].endswith("< 45 s")                                     # too little time left for the probe


def test_merged_smoke_deadline_skips_everything(tmp_path):
    port = free_port(); srv = R.fake_server(port, merged=True)
    try:
        r = R.run_smoke(time.time() - 10_000, 170, 158, None, R.TWIN_PROMPTS, {}, str(tmp_path), start_server=R._twin_start,
                        base_url=f"http://127.0.0.1:{port}", tokdir=TOKDIR, exit_fn=lambda c: None, score=R.TWIN_SCORE_MERGED, merged_path="/m")
    finally:
        srv.shutdown()
    assert r["requests"] == 0 and r["skipped"][0] == "score/merged" and len(r["skipped"]) == 7 and "skipped" in r["throughput"]
    assert r["verdict"] == "DEADLINE_SKIPPED" and r["checks"]["merged_lp_differs"]["pass"] is False


def test_throughput_probe_counts_a_slow_request_as_unfinished():
    port = free_port(); srv = R.fake_server(port, merged=True, delay=lambda b: 4.0 if b.get("seed") == 5003 else 0)
    try:
        t0 = time.time()
        tp = R.throughput_probe(f"http://127.0.0.1:{port}", [[1, 2, 3], [4, 5]], budget_s=1.0)
        wall = time.time() - t0
    finally:
        srv.shutdown()
    assert wall < 3.5 and tp["n_started"] == 8 and tp["n_finished"] == 7
    assert tp["finish_reasons"].get("error", 0) + tp["finish_reasons"].get("running", 0) == 1
    assert tp["completion_tokens"] > 0 and tp["tok_per_s"] == pytest.approx(tp["completion_tokens"] / tp["wall_s"], rel=0.05)


# ---- modal_r2_sample merged contract ------------------------------------------------------------------------------------------------------
def _modal_sample(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.delitem(sys.modules, "modal_r2_sample", raising=False)
    import modal_r2_sample as M
    return M


def _marker(d, sha, **kw):
    import merge_adapter as MA
    d.mkdir(parents=True, exist_ok=True); (d / "config.json").write_text("{}"); (d / MA.SHARD).write_bytes(b"x")
    (d / MA.MARKER).write_text(json.dumps({"adapter_sha256": sha, "n_targets": 120, "scale": 2.0, "shard": MA.SHARD, "verified": {"ok": True},
                                           "stats": {"aggregate": {"frac_changed": 0.3}}, **kw}))


def test_merged_mode_constants(monkeypatch):
    M = _modal_sample(monkeypatch)
    assert M.MERGED_C == "/mnt/halo/pivot/r2_merged/ckpt50" and M.MERGED_MODE is True
    assert M.KINDS["smoke"] == {"timeout": 330, "deadline": 318, "gpu": "A100-80GB"}
    src = (HERE / "modal_r2_sample.py").read_text()
    assert "R.vllm_merged_cmd(MERGED_C" in src and "merged=MERGED_MODE" in src and '"STOP_merged_missing"' in src


def test_merged_dir_report_states(tmp_path, monkeypatch):
    M = _modal_sample(monkeypatch)
    pend = M.merged_dir_report(str(tmp_path / "none"), "a" * 64)
    assert pend["state"] == "pending" and pend["ok"] is False and M.merged_gate(pend) is True
    _marker(tmp_path / "done", "a" * 64)
    done = M.merged_dir_report(str(tmp_path / "done"), "a" * 64)
    assert done["state"] == "done" and done["ok"] is True and M.merged_gate(done) and done["frac_changed"] == 0.3
    mis = M.merged_dir_report(str(tmp_path / "done"), "b" * 64)
    assert mis["state"] == "mismatch" and not mis["ok"] and M.merged_gate(mis) is False
    _marker(tmp_path / "unver", "a" * 64, verified={"ok": False})
    assert M.merged_dir_report(str(tmp_path / "unver"), "a" * 64)["state"] == "error"
    assert M.merged_dir_report(str(tmp_path / "done"), None)["ok"] is False                 # no adapter sha to match: never served
    (tmp_path / "bad").mkdir(); (tmp_path / "bad" / "MERGE_DONE.json").write_text("{")
    assert M.merged_dir_report(str(tmp_path / "bad"), "a" * 64)["state"] == "error"


class _Vol:
    def __init__(self): self.n = 0
    def commit(self): self.n += 1


@pytest.mark.parametrize("kind", ["smoke", "sample"])
def test_body_stops_without_a_matching_merge(tmp_path, monkeypatch, kind):
    M = _modal_sample(monkeypatch)
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(M, "OUT_ROOT", str(tmp_path / "out")); monkeypatch.setattr(M, "PATHS", [])
    monkeypatch.setattr(M, "volume", _Vol(), raising=False)
    monkeypatch.setattr(R, "run_smoke", lambda *a, **k: pytest.fail("vLLM must not start")); monkeypatch.setattr(R, "run_sample", R.run_smoke)
    for d, sha in ((tmp_path / "absent", None), (tmp_path / "other", "b" * 64)):
        if sha: _marker(d, sha)
        monkeypatch.setattr(M, "MERGED_C", str(d))
        res = M._body(kind, time.time())
        assert res["verdict"] == "STOP_merged_missing" and res["merged"]["state"] == ("mismatch" if sha else "pending")
        assert json.loads((tmp_path / "out" / f"r2_{kind}" / M.RESULT_FILE[kind]).read_text())["verdict"] == "STOP_merged_missing"


def test_body_runs_merged_when_the_merge_matches(tmp_path, monkeypatch):
    M = _modal_sample(monkeypatch)
    _marker(tmp_path / "m", "a" * 64)
    monkeypatch.setattr(M, "convert_adapter_report", lambda: {"ok": True, "sha256": "a" * 64})
    monkeypatch.setattr(M, "MERGED_C", str(tmp_path / "m")); monkeypatch.setattr(M, "OUT_ROOT", str(tmp_path / "out")); monkeypatch.setattr(M, "PATHS", [])
    monkeypatch.setattr(M, "HF_REF_C", str(HERE / "out" / "hf_ref.json")); monkeypatch.setattr(M, "volume", _Vol(), raising=False)
    seen = {}
    monkeypatch.setattr(R, "run_smoke", lambda *a, **k: seen.update(k) or {"verdict": "DONE", "mode": "merged"})
    res = M._body("smoke", time.time())
    ref = json.loads((HERE / "out" / "hf_ref.json").read_text())["score"]
    assert res["verdict"] == "DONE" and seen["merged_path"] == str(tmp_path / "m") and seen["score"]["cont_ids"] == ref["cont_ids"]
    monkeypatch.setattr(M, "MERGED_MODE", False)
    M._body("smoke", time.time())
    assert seen["merged_path"] is None


# ---- compare_merged ------------------------------------------------------------------------------------------------------------------------
def _effects(n=128, k=1.0, noise=0.0, seed=1):
    import random
    rng = random.Random(seed)
    hb = [-1.0 - 0.3 * rng.random() for _ in range(n)]; eh = [rng.gauss(0, 0.3) for _ in range(n)]
    hl = [b + e for b, e in zip(hb, eh)]; vb = [b + rng.gauss(0, 0.01) for b in hb]
    m = [v + k * e + rng.gauss(0, noise) for v, e in zip(vb, eh)]
    return m, vb, hb, hl


def test_compare_merged_match():
    m, vb, hb, hl = _effects()
    r = C.compare_merged(m, vb, hb, hl)
    assert r["verdict"] == "MERGED_MATCH" and r["slope"] == pytest.approx(1.0) and r["ci95"][0] <= 1.0 <= r["ci95"][1]
    assert r["corr"] == pytest.approx(1.0) and r["sign_agreement"]["frac"] == 1.0 and r["n_boot"] == 4000
    assert r["mean_abs_merged_vs_hf_lora"] < r["mean_abs_merged_vs_hf_base"]
    exact = C.compare_merged(hl, hb, hb, hl)                                                # bit-exact: slope 1, CI [1, 1]
    assert exact["verdict"] == "MERGED_MATCH" and exact["ci95"] == [1.0, 1.0] and exact["mean_abs_merged_vs_hf_lora"] == 0.0


def test_compare_merged_partial_at_047():
    m, vb, hb, hl = _effects(k=0.47, noise=0.02)
    r = C.compare_merged(m, vb, hb, hl)
    assert r["verdict"] == "MERGED_PARTIAL" and r["slope"] == pytest.approx(0.47, abs=0.03) and r["ci95"][1] < 1.0


def test_compare_merged_noise_is_inconclusive():
    m, vb, hb, hl = _effects(k=0.0, noise=2.0)
    r = C.compare_merged(m, vb, hb, hl)
    assert r["verdict"] == "INCONCLUSIVE" and r["ci95"][0] < 0.75 < 1.0 < r["ci95"][1] and abs(r["corr"]) < 0.3
    assert C.compare_merged(None, vb, hb, hl)["verdict"] == "INCONCLUSIVE"
    assert "length mismatch" in C.compare_merged(m[:-1], vb, hb, hl)["reason"]
    assert "zero" in C.compare_merged(m, vb, hb, hb)["reason"]
    assert C.compare_merged(m, vb, hb, hl, seed=3)["ci95"] != r["ci95"] and C.compare_merged(m, vb, hb, hl)["ci95"] == r["ci95"]   # seeded


def test_compare_merged_match_needs_lora_closer_than_base():
    m, vb, hb, hl = _effects()
    vb_off = [b - (l - b) for b, l in zip(hb, hl)]; off = [v + (l - b) for v, b, l in zip(vb_off, hb, hl)]   # effect intact, but merged == HF base
    r = C.compare_merged(off, vb_off, hb, hl)
    assert r["slope"] == pytest.approx(1.0) and r["mean_abs_merged_vs_hf_lora"] > r["mean_abs_merged_vs_hf_base"] and r["verdict"] == "INCONCLUSIVE"


def test_compare_merged_cli(tmp_path):
    m, vb, hb, hl = _effects()
    (tmp_path / "s.json").write_text(json.dumps({"score": {"vllm_merged_lp": m}})); (tmp_path / "h.json").write_text(json.dumps({"hf_base_lp": hb, "hf_lora_lp": hl}))
    (tmp_path / "r.json").write_text(json.dumps({"score": {"vllm_base_lp": vb}}))
    out = subprocess.run([sys.executable, str(HERE / "compare_lp.py"), "--merged", str(tmp_path / "s.json"), str(tmp_path / "h.json"), str(tmp_path / "r.json")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["verdict"] == "MERGED_MATCH"


def test_compare_merged_real_renamed_lora_numbers_are_partial():
    smoke_p, hf_p, ref_p = HERE / "out" / "smoke" / "smoke_result.json", HERE / "out" / "hfscore" / "hf_score_128tok.json", HERE / "out" / "hf_ref.json"
    if not (smoke_p.is_file() and hf_p.is_file() and ref_p.is_file()): pytest.skip("real smoke / HF score files absent")
    smoke, hf, ref = (json.loads(p.read_text()) for p in (smoke_p, hf_p, ref_p))
    lora = (smoke.get("score") or {}).get("vllm_lora_lp")
    if not isinstance(lora, list) or not lora: pytest.skip("out/smoke/smoke_result.json holds no vllm_lora_lp (the renamed-LoRA smoke's arrays are not in the repo)")
    base = ref["score"].get("vllm_base_lp_128", ref["score"].get("vllm_base_lp"))
    r = C.compare_merged(lora, base, hf["hf_base_lp"], hf["hf_lora_lp"])
    assert r["verdict"] == "MERGED_PARTIAL" and r["slope"] == pytest.approx(0.47, abs=0.01), r
    assert r["ci95"] == pytest.approx([0.18, 0.75], abs=0.03)


# ---- 1024-token continuation through the HF scorer -----------------------------------------------------------------------------------------
def test_hfscore_score_report_any_length(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.delitem(sys.modules, "modal_r2_hfscore", raising=False)
    import modal_r2_hfscore as MH
    sc = json.loads((HERE / "out" / "hf_ref.json").read_text())["score"]
    rep = MH.score_report(sc)
    assert rep["ok"] is True and rep["n_cont_ids"] == len(sc["cont_ids"]) >= MH.MIN_SCORE_CONT
    assert rep["n_tokens"] == len(sc["prompt_ids"]) + len(sc["cont_ids"])
    assert MH.score_report({"prompt_ids": [1] * 1784, "cont_ids": [2] * 1024})["ok"] is True
    assert MH.score_report({"prompt_ids": [1] * 1784, "cont_ids": [2] * 127})["ok"] is False
    assert MH.score_report({"prompt_ids": [], "cont_ids": [2] * 1024})["ok"] is False
    assert MH.KINDS["hfscore"] == {"timeout": 170, "deadline": 158}                        # pinned literals unchanged
    assert "n_cont_ids\"] == 128" not in (HERE / "modal_r2_hfscore.py").read_text()


def test_run_hf_score_1024_cont_without_torch(tmp_path, monkeypatch):
    calls = []

    def one_forward(model, p, c):
        calls.append((len(p), len(c))); return _np_score(model, p, c)
    monkeypatch.setattr(H, "score_tokens", one_forward)
    ad = tmp_path / "ckpt50"; H.S._write_fake_adapter(str(ad), 1.0)
    sc = {"id": "t", "prompt_ids": [i % H.VOCAB for i in range(1784)], "cont_ids": [(7 * i) % H.VOCAB for i in range(1024)]}
    def ld(d): return H._Gen(_NpPeft(d, [], {})), None
    r = H.run_hf_score(time.time(), 170, 158, H.S._Vol(), sc, str(tmp_path / "o"), loader=ld, adapter_dir=str(ad), exit_fn=lambda c: None)
    assert r["done"] is True and r["n_prompt"] == 1784 and r["n_cont"] == 1024 and len(r["hf_lora_lp"]) == len(r["hf_base_lp"]) == 1024
    assert calls == [(1784, 1024), (1784, 1024)]                                             # one call per arm over the whole sequence


def test_score_tokens_1024_cont_one_forward():
    pytest.importorskip("torch")
    events = []
    with __import__("tempfile").TemporaryDirectory() as td:
        H.S._write_fake_adapter(td, 1.0); m = H.build_fake_peft(td, events, {})
        p, c = [i % H.VOCAB for i in range(1784)], [(7 * i) % H.VOCAB for i in range(1024)]
        assert H.score_tokens(m, p, c) == pytest.approx(H.reference_logprobs(p, c, True), abs=1e-4)
        assert [e for e in events if e[0] == "forward"] == [("forward", "default")]


def test_score_tokens_source_has_no_logits_to_keep():
    src = ast.get_source_segment((HERE / "hf_score_stage.py").read_text(),
                                 next(n for n in ast.parse((HERE / "hf_score_stage.py").read_text()).body if getattr(n, "name", "") == "score_tokens"))
    assert "logits_to_keep" not in src and src.count("model(") == 1


# ---- compare_strength ----------------------------------------------------------------------------------------------------------------------
def _strength(k, n=1024, effect=0.055, sd=0.12, seed=4, hf_effect=True):
    import random
    rng = random.Random(seed)
    hb = [-1.0 - 0.5 * rng.random() for _ in range(n)]
    hl = [b + (effect if hf_effect else 0.0) + rng.gauss(0, sd) for b in hb]
    v = [b + k * effect + rng.gauss(0, sd) for b in hb]
    return v, hb, hl


@pytest.mark.parametrize("k,verdict", [(1.0, "STRENGTH_MATCH"), (0.5, "STRENGTH_PARTIAL"), (1.5, "STRENGTH_EXCESS")])
def test_compare_strength_synthetic(k, verdict):
    v, hb, hl = _strength(k)
    r = C.compare_strength(v, hb, hl)
    assert r["verdict"] == verdict, r
    assert r["n"] == 1024 and r["n_boot"] == 4000 and r["block"] == 64 and r["ci95"][0] < r["r"] < r["ci95"][1]
    assert r["r"] == pytest.approx(sum(x - y for x, y in zip(v, hb, strict=True)) / sum(x - y for x, y in zip(hl, hb, strict=True)))
    assert r["mean_effect_hf"] == pytest.approx(0.055, abs=0.012) and r["mean_effect_vllm"] == pytest.approx(0.055 * k, abs=0.012)
    assert set(r) >= {"n", "r", "ci95", "mean_effect_hf", "mean_effect_vllm", "mean_abs_vllm_vs_hf_lora", "mean_abs_vllm_vs_hf_base", "verdict"}


@pytest.mark.parametrize("k,verdict", [(1.0, "STRENGTH_MATCH"), (0.5, "STRENGTH_PARTIAL"), (1.5, "STRENGTH_EXCESS")])
def test_compare_strength_synthetic_over_seeds(k, verdict):
    hits = sum(C.compare_strength(*_strength(k, seed=s), n_boot=1000)["verdict"] == verdict for s in range(20))
    assert hits >= 16, hits                                                                 # the CI covers ~95%; the 0.8-1.2 band trims a little


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_compare_strength_pure_noise_is_inconclusive(seed):
    v, hb, hl = _strength(0.0, seed=seed, hf_effect=False)
    assert C.compare_strength(v, hb, hl)["verdict"] == "INCONCLUSIVE"


def test_compare_strength_edges():
    v, hb, hl = _strength(1.0)
    assert C.compare_strength(None, hb, hl)["verdict"] == "INCONCLUSIVE"
    assert "length mismatch" in C.compare_strength(v[:-1], hb, hl)["reason"]
    assert "<= 0" in C.compare_strength(v, hb, hb)["reason"]                                 # zero HF effect
    assert "<= 0" in C.compare_strength(v, hl, hb)["reason"]                                 # negative HF effect
    r = C.compare_strength(v, hb, hl)
    assert C.compare_strength(v, hb, hl)["ci95"] == r["ci95"] and C.compare_strength(v, hb, hl, seed=5)["ci95"] != r["ci95"]   # seeded
    exact = C.compare_strength(hl, hb, hl)
    assert exact["r"] == pytest.approx(1.0) and exact["verdict"] == "STRENGTH_MATCH" and exact["mean_abs_vllm_vs_hf_lora"] == 0.0


def test_compare_strength_block_bootstrap_is_wider_on_correlated_noise():
    import random
    rng = random.Random(3); n = 1024
    hb = [-1.0] * n; hl = [b + 0.055 + rng.gauss(0, 0.05) for b in hb]
    drift, v = 0.0, []
    for b in hb:                                                                            # slowly wandering vLLM offset: serially correlated
        drift = 0.98 * drift + rng.gauss(0, 0.03); v.append(b + 0.055 + drift)
    def w(r): return r["ci95"][1] - r["ci95"][0]
    assert w(C.compare_strength(v, hb, hl, block=64)) > 1.5 * w(C.compare_strength(v, hb, hl, block=1))


def test_compare_strength_cli(tmp_path):
    v, hb, hl = _strength(1.0)
    (tmp_path / "s.json").write_text(json.dumps({"score": {"vllm_merged_lp": v}})); (tmp_path / "h.json").write_text(json.dumps({"hf_base_lp": hb, "hf_lora_lp": hl}))
    out = subprocess.run([sys.executable, str(HERE / "compare_lp.py"), "--strength", str(tmp_path / "s.json"), str(tmp_path / "h.json")],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["verdict"] == "STRENGTH_MATCH"


def test_compare_strength_real_128_token_files_run():
    smoke_p, hf_p = HERE / "out" / "smoke" / "smoke_result_merged.json", HERE / "out" / "hfscore" / "hf_score_128tok.json"
    if not (smoke_p.is_file() and hf_p.is_file()): pytest.skip("real merged smoke / HF score files absent")
    r = C.compare_strength_files(json.loads(smoke_p.read_text()), json.loads(hf_p.read_text()))
    assert r["verdict"] in ("INCONCLUSIVE", "STRENGTH_PARTIAL"), r
    assert set(r) >= {"n", "r", "ci95", "mean_effect_hf", "mean_effect_vllm", "mean_abs_vllm_vs_hf_lora", "mean_abs_vllm_vs_hf_base", "verdict"}
    assert r["n"] == 128

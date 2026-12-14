"""CPU tests of arm C Part 2 (CLOUD_SPEC_ARM_C.md): render equality with eval_interp's HF path on a 3-turn transcript (tokenizer only), the
sampling literals sent to vLLM, trunk / branch / levdev through the REAL bodies against r2's fake completions server, the spend and merged-dir
guards, and the modal file's literal timeouts. No GPU, no model, no network beyond 127.0.0.1; no modal import."""
import ast
import json
import os
import socket
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE)]
import rollout_stage as RS            # noqa: E402
import r2_sample_stage as R           # noqa: E402
import eval_interp as EV              # noqa: E402
from iprotocol import first_prompt, results_msg   # noqa: E402
from toy import make_target           # noqa: E402

TEMPLATE = REPO / "round2" / "pivot" / "tok" / "chat_template.jinja"
TOKCFG = REPO / "round2" / "pivot" / "tok" / "tokenizer_config.json"
MODAL_FILE = HERE / "modal_armc_rollout.py"


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def tiny_tokenizer():
    """A byte-level tokenizer with Mini's special tokens and Mini's chat template (round2/pivot/tok): the real render code path, no download."""
    transformers = pytest.importorskip("transformers")
    tk = pytest.importorskip("tokenizers")
    cfg = json.loads(TOKCFG.read_text())
    alphabet = tk.pre_tokenizers.ByteLevel.alphabet()
    vocab = {c: i for i, c in enumerate(sorted(alphabet))}
    t = tk.Tokenizer(tk.models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = tk.decoders.ByteLevel()
    specials = [v["content"] for v in cfg["added_tokens_decoder"].values()]
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token=cfg["eos_token"], pad_token=cfg["pad_token"])
    tok.add_special_tokens({"additional_special_tokens": specials})
    tok.chat_template = TEMPLATE.read_text()
    return tok


def real_tokdir():
    """The Mini tokenizer when it is on disk: $ARMC_TOKDIR, the staging tok, or the HF cache snapshot at eval_interp's revision."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    for p in (os.environ.get("ARMC_TOKDIR"), REPO / "round2" / "pivot" / "tok",
              hub / ("models--" + EV.MODEL_ID.replace("/", "--")) / "snapshots" / EV.MODEL_REV):
        if p and Path(p, "tokenizer.json").is_file():
            return Path(p)
    return None


def three_turn_msgs():
    t = make_target(620001)[0]
    return [{"role": "user", "content": first_prompt(t, 24, 4)},
            {"role": "assistant", "content": 'CALL run {"inputs": "all"}\nCALL read_activations {"layer": "L1", "inputs": "all"}'},
            {"role": "user", "content": results_msg([("run", {"inputs": "all"}, "y0 0.1 y1 0.2 y2 0.3")], 1, 24, 3)},
            {"role": "assistant", "content": 'CALL ablate {"component": "L1.3", "inputs": "all"}'},
            {"role": "user", "content": results_msg([("ablate", {"component": "L1.3"}, "y1 0.4 -> 0.0")], 2, 24, 2)}]


class _HFStandIn:
    """eval_interp.HFBackend as its constructor leaves it for rendering (tok, processor None, kw), built without a model."""
    def __init__(self, tok, effort):
        self.tok, self.processor, self.kw = tok, None, {"reasoning_effort": effort}


def _hf_ids(tok, msgs_list, effort=0.1):
    be = _HFStandIn(tok, effort)
    return RS.hf_batch_ids(tok, [EV.HFBackend.render(be, m) for m in msgs_list])


def _check_render(tok):
    msgs = three_turn_msgs(); rend = RS.EvalRenderer(tok)
    short = msgs[:1]
    want = _hf_ids(tok, [msgs, short])                      # one left-padded batch, as HFBackend._generate tokenizes
    assert rend.ids(msgs) == want[0] and rend.ids(short) == want[1]
    text = rend.text(msgs)
    assert "Thinking effort level: 0.1<|end_message|>" in text and text.endswith("<|end_message|>") and text.count("<|message_user|>") == 3
    assert tok.decode(rend.ids(msgs)) == text                 # ids are the text, byte for byte
    assert RS.EvalRenderer(tok, effort=0.9).ids(msgs) != rend.ids(msgs)   # effort reaches the template


def test_render_equals_eval_interp_tiny_tokenizer():
    _check_render(tiny_tokenizer())


def test_render_equals_eval_interp_real_tokenizer():
    d = real_tokdir()
    if d is None:
        pytest.skip("Mini tokenizer.json not on disk (set ARMC_TOKDIR)")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    _check_render(AutoTokenizer.from_pretrained(str(d)))
    assert RS.EvalRenderer.from_dir(d).ids(three_turn_msgs()) == _hf_ids(AutoTokenizer.from_pretrained(str(d)), [three_turn_msgs()])[0]


def test_literals():
    assert (RS.TEMPERATURE, RS.TOP_P, RS.MAX_TOKENS, RS.EFFORT, RS.K_BRANCH) == (1.0, 1.0, 2048, 0.1, 4)
    assert RS.OFFICIAL == (4, 24) and RS.C0_EASY == (6, 36)
    assert RS.MODES["rollout"]["t_fn"] == 1300 and RS.MODES["rollout"]["cap_usd"] == 1.98
    assert RS.MODES["levdev"]["t_fn"] == 900 and RS.MODES["levdev"]["cap_usd"] == 1.42
    for m in RS.MODES:
        assert RS.worst_case_usd(m) <= RS.MODES[m]["cap_usd"] and RS.MODES[m]["gpu"] == "H200"
    assert abs(RS.GUARD_USD - 0.36) < 1e-12 and RS.RATE == 0.001414
    assert round(RS.guard_trip_s("rollout"), 1) == round(1.62 / 0.001414, 1) and round(RS.guard_trip_s("levdev"), 1) == round(1.06 / 0.001414, 1)
    assert RS.PI1_MERGED == "/mnt/halo/pivot/r2_merged/ckpt50" and RS.PI1_MERGE_SHA.startswith("493f037c")
    assert str(RS.out_dir(2, "branch")) == "/mnt/halo/fullswing/armc/s2/branch"


def test_vllm_cmd_is_r2_merged_cmd_with_longer_context():
    base = R.vllm_merged_cmd("/m", enforce_eager=False); cmd = RS.vllm_cmd("/m")
    i = cmd.index("--max-model-len")
    assert cmd[i + 1] == str(RS.MAX_MODEL_LEN) and cmd[:i + 1] == base[:i + 1] and cmd[i + 2:] == base[i + 2:]
    assert "--enable-lora" not in cmd and cmd[cmd.index("--served-model-name") + 1] == R.MERGED_NAME
    assert R.vllm_merged_cmd("/m", enforce_eager=False) == base      # r2's builder is not mutated


def test_protocol_and_merged_guards():
    assert RS.require_protocol(1, 6, 36) == (6, 36) and RS.require_protocol(3, 4, 24) == (4, 24)
    with pytest.raises(ValueError):
        RS.require_protocol(2, 6, 36)
    with pytest.raises(ValueError):
        RS.require_protocol(1, 4, 12)
    assert RS.require_merged(RS.PI1_MERGED + "/", RS.PI1_MERGE_SHA) == (RS.PI1_MERGED, RS.PI1_MERGE_SHA)
    with pytest.raises(ValueError):
        RS.require_merged(RS.PI1_MERGED, "a" * 64)                    # pi_1 is pinned to ckpt-50's sha
    with pytest.raises(ValueError):
        RS.require_merged("/mnt/halo/elsewhere", RS.PI1_MERGE_SHA)
    with pytest.raises(ValueError):
        RS.require_merged(f"{RS.OUT_ROOT}/merged_s1", "short")
    assert RS.require_merged(f"{RS.OUT_ROOT}/merged_s1", "b" * 64)[0] == f"{RS.OUT_ROOT}/merged_s1"


def test_merged_report_refuses_other_adapter(tmp_path):
    import merge_adapter as MA
    rep = RS.merged_report(str(tmp_path), "a" * 64)
    assert rep["state"] == "pending" and not rep["ok"]
    (tmp_path / MA.MARKER).write_text(json.dumps({"adapter_sha256": "c" * 64, "verified": {"ok": True}, "n_targets": MA.N_TARGETS}))
    assert RS.merged_report(str(tmp_path), "a" * 64)["state"] == "mismatch"
    assert "modal" not in sys.modules or sys.modules["modal"] is not None


def test_hf_text_appends_eos_only_on_stop():
    assert RS.hf_text({"text": "abc", "finish_reason": "stop"}) == ("abc" + R.EOS_MARK, True)
    assert RS.hf_text({"text": "abc" + R.EOS_MARK, "finish_reason": "stop"}) == ("abc" + R.EOS_MARK, False)
    assert RS.hf_text({"text": "abc", "finish_reason": "length"}) == ("abc", False)


def test_rollout_twin_trunk_branch(tmp_path):
    port = free_port(); tok = tiny_tokenizer()
    r = RS.stage_twin(port, RS.EvalRenderer(tok), str(tmp_path))
    assert r["ok"], r
    tr = json.loads((RS.out_dir(1, "trunk", tmp_path) / "records.json").read_text())
    br = json.loads((RS.out_dir(1, "branch", tmp_path) / "records.json").read_text())
    res = json.loads((RS.out_dir(1, "branch", tmp_path) / "result.json").read_text())
    assert [t["seed"] for t in tr] == [620001, 620004] and all(len(t["turns"]) == 5 for t in tr)   # 4 tool rounds + the final round
    assert len(br) == 2 * 5 * 4 and res["summary"]["prefix_ok"] == len(br) and res["k"] == 4
    # the sampled turn r of 4 siblings differs from the replayed turns (fresh request seeds), and the replay is the trunk's text
    sib = [b for b in br if b["armc"]["trunk_seed"] == 620001 and b["armc"]["state_round"] == 2]
    assert len(sib) == 4 and len({b["armc"]["tag"] for b in sib}) == 4
    assert all(b["turns"][1]["text"] == tr[0]["turns"][1]["text"] for b in sib)
    assert len({b["turns"][2]["text"] for b in sib}) > 1
    assert res["gen"]["replayed_turns"] == sum(b["armc"]["state_round"] for b in br)
    assert res["est_spend_usd"] < RS.MODES["rollout"]["cap_usd"] and res["verdict"] == "DONE"


def test_levdev_twin(tmp_path):
    r = RS.stage_twin(free_port(), RS.EvalRenderer(tiny_tokenizer()), str(tmp_path), mode="levdev")
    assert r["ok"], r
    res = json.loads((RS.out_dir(1, "levdev", tmp_path) / "result.json").read_text())
    assert list(res["phases"]) == ["cur", "new"] and res["phases"]["cur"]["phase_deadline_s"] < res["phases"]["new"]["phase_deadline_s"]


def test_gen_sends_rendered_ids_and_marks_errors(tmp_path):
    srv = R.fake_server(free_port(), merged=True); tok = tiny_tokenizer(); rend = RS.EvalRenderer(tok)
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        gen = RS.VllmGen(url, rend)
        t = {**make_target(620001)[0], RS.TAG: "x"}
        msgs = three_turn_msgs()
        out = gen([msgs], 2048, [(t, None, 0)])
        assert srv.bodies[-1]["prompt"] == rend.ids(msgs) and out[0][1] > 0
        bad = RS.VllmGen(url, rend, model="nope")                    # 404 -> error event, empty turn, never raises
        assert bad([msgs], 2048, [({**t, RS.TAG: "y"}, None, 0)]) == [("", 0, False)] and bad.events["y"][0]["event"] == "error"
        late = RS.VllmGen(url, rend, deadline=0.0)                     # past the guard: no request
        n = len(srv.bodies)
        assert late([msgs], 2048, [({**t, RS.TAG: "z"}, None, 0)]) == [("", 0, False)] and len(srv.bodies) == n
        tight = RS.VllmGen(url, rend, max_model_len=len(rend.ids(msgs)) + 7)
        tight([msgs], 2048, [({**t, RS.TAG: "w"}, None, 0)])
        assert srv.bodies[-1]["max_tokens"] == 7 and tight.stats["context_capped"] == 1
    finally:
        srv.shutdown()


def test_stop_merged_missing_writes_result_and_sends_nothing(tmp_path):
    res = RS.rollout_body(1, [620001], RS.PI1_MERGED, RS.PI1_MERGE_SHA, 0.0, out_root=str(tmp_path), renderer=object(),
                          merged_check=lambda p, s: {"ok": False, "state": "pending"})
    assert res["trunk"]["verdict"] == "STOP_merged_missing"
    for s in ("trunk", "branch"):
        assert json.loads((RS.out_dir(1, s, tmp_path) / "result.json").read_text())["verdict"] == "STOP_merged_missing"


# ---- the modal file (parsed, never imported: modal is not installed on CPU) -----------------------------------------------------------------
def _functions():
    tree = ast.parse(MODAL_FILE.read_text()); out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "function":
                    out[node.name] = {k.arg: ast.literal_eval(k.value) for k in d.keywords if k.arg in ("timeout", "gpu", "cpu")}
    return out


def test_modal_function_timeouts_are_literals():
    f = _functions()
    assert f["rollout"] == {"timeout": 1300, "gpu": "H200"} and f["levdev"] == {"timeout": 900, "gpu": "H200"}
    assert "gpu" not in f["preflight"] and f["preflight"]["cpu"] == 2.0
    src = MODAL_FILE.read_text()
    assert ".spawn(" in src and ".remote(launch" not in src and "retries=0" in src


def test_modal_image_matches_r2_sampler():
    tree = ast.parse(MODAL_FILE.read_text())
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Name) and t.id in ("VLLM_IMAGE", "SYMLINK_PY", "TOKDIR")}
    r2 = {t.id: ast.literal_eval(n.value) for n in ast.parse((REPO / "round2/pivot/grpo_r2/modal_r2_sample.py").read_text()).body
          if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id in ("VLLM_IMAGE", "SYMLINK_PY", "TOKDIR")}
    assert consts == r2

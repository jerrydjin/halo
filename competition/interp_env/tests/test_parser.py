"""Strict tool-input parser (round 1), tool-call budget rules, CALL / CLAIM parsing and Mini response splitting."""
import pytest

from toy import make_target
from tools import parse_inputs, one_input, comps, InterpEnv
from iprotocol import parse_claim, first_prompt, results_msg
from protocol import parse_calls, split_resp


# ---- parse_inputs -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ok", [None, "all", "ALL"])
def test_all_inputs(ok):
    X, label = parse_inputs(ok)
    assert X.shape == (256, 8) and label == "all 256"


def test_list_inputs_ok():
    X, label = parse_inputs(["10010011", "00000001"])
    assert label is None and X.tolist() == [[1, 0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1]]
    assert parse_inputs(["00000000"] * 16)[0].shape == (16, 8)           # exactly the maximum


@pytest.mark.parametrize("bad,msg", [
    ("10010011", "got one string"),                  # round 0 split comma strings silently; round 1 refuses
    ("10010011,00000001", "got one string"),
    ("some", "got one string"),
    ([], "empty list"),
    (["00000000"] * 17, "at most 16"),
    (["1001001"], "8-bit"),                          # 7 bits
    (["100100111"], "8-bit"),                        # 9 bits
    (["1001001a"], "8-bit"),
    ([10010011], "8-bit"),                           # int, unquoted
    ([[1, 0, 0, 1, 0, 0, 1, 1]], "8-bit"),
    (["10010011", None], "8-bit"),
    ({"a": 1}, "got dict"),
    (5, "got int"),
    (3.5, "got float"),
])
def test_bad_inputs_raise_short_errors(bad, msg):
    with pytest.raises(ValueError) as e:
        parse_inputs(bad)
    assert msg in str(e.value)


@pytest.mark.parametrize("bad", [5, "1001", "1001001a", None, ["10010011"], "1"])
def test_one_input_strict(bad):
    with pytest.raises(ValueError):
        one_input(bad, "src")
    assert one_input("10010011", "src").shape == (1, 8)


def test_components_parsing():
    assert comps("L1.3") == ["L1.3"] and comps("L1.3,L2.5") == ["L1.3", "L2.5"] and comps(["L1.0", "L2.7"]) == ["L1.0", "L2.7"]
    for bad in ["L3.1", "L1.8", "L1 3", "L1", "x", "L1.-1", "L1.10"]:
        with pytest.raises(ValueError):
            comps(bad)


# ---- InterpEnv: rejects, budget -----------------------------------------------------------------------------------------
@pytest.fixture
def env():
    return InterpEnv(make_target(20000)[0], limit=3)


def test_rejected_calls_are_free_and_explained(env):
    for tool, args, frag in [("run", {"inputs": "10010011"}, "got one string"), ("run", {"input": ["10010011"]}, "bad arguments"),
                             ("nope", {}, "unknown tool"), ("ablate", {"component": "L9.9"}, "bad component"),
                             ("patch", {"component": "L1.0", "src": "1", "dst": "10010011"}, "src must be"),
                             ("read_activations", {"layer": "L3", "inputs": "all"}, "layer must be L1 or L2")]:
        out = env.call(tool, args)
        assert out.startswith("ERROR") and frag in out and "Not counted" in out, (tool, out)
    assert env.used == 0 and len(env.ledger) == 6 and all(e["ok"] is False for e in env.ledger)


def test_call_limit_is_enforced_after_valid_calls(env):
    for _ in range(3):
        assert not env.call("run", {"inputs": "all"}).startswith("ERROR")
    assert env.used == 3
    assert env.call("run", {"inputs": "all"}) == "ERROR: tool-call limit reached" and env.used == 3


def test_all_five_tools_work_and_are_deterministic():
    t = make_target(20003)[0]; outs = []
    for _ in range(2):
        e = InterpEnv(t, limit=24)
        outs.append([e.call("run", {"inputs": ["10010011"]}), e.call("read_activations", {"layer": "L1", "inputs": "all"}),
                     e.call("ablate", {"component": "L1.0,L2.1", "inputs": ["10010011", "11111111"]}),
                     e.call("patch", {"component": "L2.5", "src": "11111111", "dst": "00000000"}),
                     e.call("steer", {"component": "L1.3", "value": 2, "inputs": "all"})])
    assert outs[0] == outs[1] and all(not o.startswith("ERROR") for o in outs[0])


def test_ablation_tool_reports_the_scorers_effect():
    t, gt = make_target(20004); k = int(gt["output"][1]); from scorer import actual_effect
    out = InterpEnv(t).call("ablate", {"component": ",".join(gt["components"]), "inputs": "all"})
    drop = float(out.split(f"y{k} ")[1].split("(")[1].split(")")[0])
    assert abs(drop - actual_effect(t, gt["components"], k)) < 0.06      # one-decimal rounding of before/after


# ---- CALL lines, CLAIM block, Mini formats ------------------------------------------------------------------------------
def test_parse_calls_forms():
    ans = ('CALL run {"inputs": "all"}\n- CALL ablate {"component": "L1.3", "inputs": "all"}\n`CALL steer {"component": "L1.3", "value": 2}`\n'
           'CALL run {not json}\nCALL run [1,2]\nsome prose CALL run {"inputs": "all"}')
    calls = parse_calls(ans)
    # `CALL run [1,2]` has no {...} object and `some prose CALL ...` does not start its line: neither is a call
    assert [c[0] for c in calls] == ["run", "ablate", "steer", "run"]
    assert calls[0][1] == {"inputs": "all"} and "__unparsed__" in calls[3][1]
    assert parse_calls('CALL run {"inputs": "all"} trailing words') == []      # text after the object: not a call


GOOD_CLAIM = "CLAIM\noutput: y1\ncomponents: L1.3, L2.5\nfunction: f2 AND NOT f6\nablation_effect: 1.8"


def test_parse_claim_good():
    c = parse_claim("blah\n" + GOOD_CLAIM)
    assert c["components_list"] == ["L1.3", "L2.5"] and c["function"] == "f2 AND NOT f6" and c["effect"] == 1.8 and c["output"] == "y1"
    assert parse_claim("**CLAIM**\n- output: y1\n- components: `L2.5` and `L1.3`\n- function: f2 OR f1\n- ablation effect: -0.5")["effect"] == -0.5
    assert parse_claim("# CLAIM:\noutput: y0\ncomponents: L1.0\nfunction: f0 OR f1\nablation_effect: about 2")["effect"] == 2.0


def test_parse_claim_uses_last_block_and_rejects_incomplete():
    first = GOOD_CLAIM.replace("L1.3, L2.5", "L1.0, L2.0"); second = GOOD_CLAIM
    assert parse_claim(first + "\nmore text\n" + second)["components_list"] == ["L1.3", "L2.5"]
    assert parse_claim("no claim here") is None
    assert parse_claim("CLAIM\noutput: y1\ncomponents: L1.3, L2.5") is None                        # no function
    assert parse_claim("CLAIM\noutput: y1\nfunction: f1 OR f2") is None                            # no components
    assert parse_claim("the CLAIM is below\ncomponents: L1.3\nfunction: f1 OR f2") is None         # CLAIM not on its own line
    assert parse_claim(GOOD_CLAIM.replace("ablation_effect: 1.8", "ablation_effect: none"))["effect"] is None
    assert parse_claim(GOOD_CLAIM.replace("L1.3, L2.5", "L1.9, L3.5, L2.5"))["components_list"] == ["L2.5"]   # out-of-range names are ignored


def test_split_resp_three_mini_formats_and_thinking_only():
    th = "<|message_model|><|content_thinking|>I think.<|end_message|>"
    tag = th + "<|message_model|><|content_text|>ANSWER<|end_message|>"
    unt = th + "<|message_model|>ANSWER<|end_message|><|content_model_end_sampling|>"
    nat = th + '<|message_model|>CALL run<|content_invoke_tool_json|>{"name": "run", "args": {"inputs": "all"}}<|end_message|>'
    assert split_resp(tag) == ("I think.", "ANSWER", True)
    assert split_resp(unt) == ("I think.", "ANSWER", True)
    t, a, left = split_resp(nat)
    assert (t, left) == ("I think.", True) and parse_calls(a) == [("run", {"inputs": "all"})]
    t, a, left = split_resp("<|message_model|><|content_thinking|>still thinking, cut off")
    assert (a, left) == ("", False) and "still thinking" in t                                         # never left thinking
    assert split_resp("plain mock text") == ("", "plain mock text", True)


def test_prompt_and_results_message_shape():
    t = make_target(20000)[0]; p = first_prompt(t, 24, 4)
    assert "output " + t["target_output"] in p and "24 calls in total, 4 messages" in p and p.rstrip().endswith("first batch of tool calls.")
    m = results_msg([("run", {"inputs": "all"}, "mean over all 256 inputs: y0=0.1")], 1, 24, 2)
    assert "Results (1 of 24 calls used)" in m and "2 more message(s)" in m
    assert "Give your final answer now" in results_msg([], 24, 24, 0) and "no tool calls were found" in results_msg([], 24, 24, 0)

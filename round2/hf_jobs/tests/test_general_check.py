"""general_check.py: scorers on canned strings, BFCL schema normalisation, selection determinism, statistics, the batched
two-arm loop with a stub model (seeds, arm order, records, resume) and the CLI dry run on fixture data."""
import contextlib
import importlib.util
import json
import subprocess
import sys

import general_check as g
import pytest
from conftest import FIXTURE_DATA, HF_JOBS

HAS_PARQUET = any(importlib.util.find_spec(m) for m in ("pyarrow", "pandas")) and importlib.util.find_spec("pyarrow") is not None
HAS_IFEVAL = g.ifeval_utils is not None
SMALL_N = {"ifeval": 4, "gsm8k": 4, "mmlu": 6, "tooluse": 4}


def available_tasks():
    return [t for t in g.TASKS if (t not in ("gsm8k", "mmlu") or HAS_PARQUET) and (t != "ifeval" or HAS_IFEVAL)]


def A(s):
    return g._answer(s)


# ------------------------------------------------------------------ scorers

def test_final_text_and_answer_text():
    t = "<|content_thinking|>Answer: B<|end_message|><|message_model|><|content_text|>So **C**.\nAnswer: C<|end_message|>"
    assert g.final_text(t) == "So **C**.\nAnswer: C" and g.answer_text(t) == g.final_text(t)
    assert g.final_text("<|content_thinking|>never finished") == ""
    assert g.answer_text("<|content_thinking|>Answer: D") == "Answer: D"


@pytest.mark.parametrize("gold, text, want", [
    ("18", A("Final answer: 18"), True),
    ("18", A("Final answer: $18.00"), True),
    ("1234", A("Final answer: 1,234"), True),
    ("-3", A("Final answer: -3"), True),
    ("0.5", A("Final answer: .5"), True),
    ("18", A("Final answer: 18\nFinal answer: 19"), False),       # the last marker counts
    ("7", A("first 3 then 7"), True),                              # fallback: last number
    ("18", "<|content_thinking|>Final answer: 17<|end_message|><|message_model|><|content_text|>Final answer: 18", True),
    ("18", A("no number"), False),
])
def test_gsm8k(gold, text, want):
    assert g.score_gsm8k(gold, text)["correct"] is want


def test_gsm8k_gold():
    assert g.gsm8k_gold("2+3=5\n#### 1,234") == "1234"


@pytest.mark.parametrize("gold, text, want", [
    ("C", A("Answer: C"), True), ("C", A("answer: (c)"), True), ("C", A("Answer: A\nAnswer: C"), True),
    ("C", A("Answer: C\nAnswer: B"), False), ("C", A("C"), False), ("C", "<|content_thinking|>Answer: C", True),
])
def test_mmlu(gold, text, want):
    assert g.score_mmlu(gold, text)["correct"] is want


def tool_gold():
    fn = {"name": "geo.area", "parameters": {"type": "dict", "properties": {
        "base": {"type": "integer"}, "h": {"type": "float"}, "unit": {"type": "string"}, "tags": {"type": "array"},
        "opts": {"type": "dict"}, "flag": {"type": "boolean"}}}}
    gt = {"geo.area": {"base": [10], "h": [5.0], "unit": ["square meters", ""], "tags": ["", ["a", "b"]], "opts": ["", {"m": [True], "k": ["", 2]}],
                       "flag": ["", False]}}
    return {"ground_truth": [gt], "functions": [fn]}


@pytest.mark.parametrize("args, want", [
    ({"base": 10, "h": 5}, True),                                   # int for float, optional omitted
    ({"base": 10.0, "h": 5.0, "unit": "Square-Meters "}, True),     # case, punctuation, whitespace
    ({"base": 10, "h": 5, "tags": ["A", "b"]}, True),
    ({"base": 10, "h": 5, "tags": ["b", "a"]}, False),              # list order matters
    ({"base": 10, "h": 5, "opts": {"m": True}}, True),
    ({"base": 10, "h": 5, "opts": {"m": True, "k": 2}}, True),
    ({"base": 10, "h": 5, "opts": {"k": 2}}, False),                # required nested key missing
    ({"base": 10, "h": 5, "opts": {"m": True, "z": 1}}, False),     # unknown nested key
    ({"base": 10, "h": 5, "flag": 0}, False),                       # bool is not a number
    ({"base": "10", "h": 5}, False),                                # string is not an int
    ({"base": 10}, False),                                          # required parameter missing
    ({"base": 10, "h": 5, "color": "red"}, False),                  # not in the schema
    ({"base": 11, "h": 5}, False),
])
def test_tooluse_args(args, want):
    text = g._tool_text("geo.area", args)
    assert g.score_tooluse(tool_gold(), text)["correct"] is want


def test_tooluse_call_parsing():
    gold = tool_gold()
    assert g.score_tooluse(gold, g._tool_text("geo_area", {"base": 10, "h": 5}))["correct"]          # "." == "_"
    assert not g.score_tooluse(gold, g._tool_text("other", {"base": 10, "h": 5}))["correct"]
    assert not g.score_tooluse(gold, A("I would call geo.area"))["correct"]
    broken = f"<|message_model|>geo.area{g.TOOL_MARK}{{not json}}<|end_message|>"
    assert g.score_tooluse(gold, broken + g._tool_text("geo.area", {"base": 10, "h": 5}))["correct"]   # first decodable call
    first_wrong = g._tool_text("geo.area", {"base": 1, "h": 5}) + g._tool_text("geo.area", {"base": 10, "h": 5})
    assert not g.score_tooluse(gold, first_wrong)["correct"]                                          # only the first call counts
    assert g.parse_tool_call(f"{g.TOOL_MARK} {{\"name\": \"f\", \"args\": {{\"a\": 1}}}}") == ("f", {"a": 1})


def test_bfcl_schema_normalisation():
    raw = {"type": "dict", "description": "d", "properties": {
        "a": {"type": "float", "description": "x"}, "b": {"type": "tuple", "items": {"type": "integer"}},
        "c": {"type": "any"}, "d": {"type": "dict", "properties": {"e": {"type": "array", "items": {"type": "float"}}}}}, "required": ["a"]}
    assert g.normalize_schema(raw) == {"type": "object", "description": "d", "properties": {
        "a": {"type": "number", "description": "x"}, "b": {"type": "array", "items": {"type": "integer"}},
        "c": {"type": "string"}, "d": {"type": "object", "properties": {"e": {"type": "array", "items": {"type": "number"}}}}}, "required": ["a"]}
    tools = g.bfcl_tools([{"name": "f", "description": "fd", "parameters": raw}])
    assert tools[0]["type"] == "function" and tools[0]["function"]["name"] == "f" and tools[0]["function"]["parameters"]["type"] == "object"


@pytest.mark.skipif(not HAS_IFEVAL, reason="IFEval checkers need langdetect, immutabledict, nltk")
def test_ifeval_scorer_levels():
    gold = {"key": 1, "prompt": "p", "instruction_id_list": ["punctuation:no_comma", "detectable_format:title"], "kwargs": [{}, {}]}
    both = g.score_ifeval(gold, A("<<My Title>>\nNo commas at all."))
    assert both["correct"] and both["inst_strict"] == [True, True]
    one = g.score_ifeval(gold, A("<<My Title>>\nOne, comma."))
    assert not one["correct"] and one["inst_strict"] == [False, True]
    loose = g.score_ifeval({"key": 2, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}, A("Sure, here.\nNo commas"))
    assert not loose["correct"] and loose["prompt_loose"]                    # loose drops the first line
    assert not g.score_ifeval(gold, "<|content_thinking|><<My Title>> no commas")["correct"]   # no content_text part: empty response


def test_builtin_canned_checks_pass():
    fails = g.check_scorers()
    if not HAS_IFEVAL:
        fails = [f for f in fails if "IFEval checkers unavailable" not in f]
    assert fails == []
    assert g.check_stats() == []


# ------------------------------------------------------------------ selection

def fixture_fetch(task, data_dir):
    return g.hub_fetch(task, FIXTURE_DATA, downloader=lambda *a, **k: pytest.fail("fixture data must not download"))


def test_selection_is_deterministic_and_sorted(tmp_path):
    tasks = [t for t in g.TASKS if t not in ("gsm8k", "mmlu") or HAS_PARQUET]
    ns = {t: SMALL_N[t] for t in tasks}
    items1, doc1 = g.load_selection(tasks, ns, 20261209, FIXTURE_DATA, fixture_fetch)
    items2, doc2 = g.load_selection(tasks, ns, 20261209, FIXTURE_DATA, fixture_fetch)
    assert doc1 == doc2 and [i["key"] for i in items1] == [i["key"] for i in items2]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert g.write_items(tmp_path / "a", doc1) == g.write_items(tmp_path / "b", doc2)
    assert (tmp_path / "a" / "items.json").read_bytes() == (tmp_path / "b" / "items.json").read_bytes()
    for t in tasks:
        d = doc1["tasks"][t]
        assert d["n"] == ns[t] and len(set(d["ids"])) == ns[t]
        if t != "tooluse":
            assert [int(x) if t != "ifeval" else x for x in d["ids"]] == sorted(int(x) if t != "ifeval" else x for x in d["ids"])
    tl = doc1["tasks"]["tooluse"]["ids"]
    assert sum(x.startswith("simple_") for x in tl) == sum(x.startswith("multiple_") for x in tl) == 2
    _, doc3 = g.load_selection(tasks, ns, 20261210, FIXTURE_DATA, fixture_fetch)
    assert doc3 != doc1                                                 # the seed matters


def test_selection_rule_is_the_specified_rng():
    items = [{"id": str(i), "task": "gsm8k"} for i in range(100)]
    import random
    import zlib
    want = sorted(random.Random(20261209 + zlib.crc32(b"gsm8k")).sample(range(100), 10))
    assert [int(it["id"]) for it in g.select("gsm8k", items, 10, 20261209)] == want
    with pytest.raises(ValueError):
        g.select("gsm8k", items, 101, 1)


# ------------------------------------------------------------------ statistics

def test_mcnemar_known_values():
    assert g.mcnemar_exact(0, 0) == 1.0 and g.mcnemar_exact(5, 5) == 1.0
    assert g.mcnemar_exact(0, 10) == 2 / 1024
    assert round(g.mcnemar_exact(7, 18), 6) == 0.043285          # the screen's paired-success McNemar
    assert g.mcnemar_exact(2, 8) == 0.109375


def rows(pairs):
    return [{"adapter": {"correct": bool(a), "finished": True}, "base": {"correct": bool(b), "finished": True}} for a, b in pairs]


def test_bootstrap_is_seed_stable_and_brackets_the_diff():
    a = [1, 0, 1, 1, 0, 1, 0, 1] * 6
    b = [1, 1, 0, 0, 0, 1, 0, 0] * 6
    ci1, ci2 = g.paired_bootstrap_ci(a, b), g.paired_bootstrap_ci(a, b)
    assert ci1 == ci2 and ci1[0] < 25.0 < ci1[1]
    assert g.paired_bootstrap_ci([1] * 10, [1] * 10) == [0.0, 0.0]


def test_flags_at_the_preregistered_thresholds():
    ten_down = g.task_stats(rows([(0, 1)] * 5 + [(1, 1)] * 45))           # -10.0 pp exactly
    assert ten_down["diff_pp"] == -10.0 and ten_down["flagged"] and ten_down["clear_drop"] == (ten_down["ci95_pp"][1] < 0)
    small = g.task_stats(rows([(0, 1)] * 4 + [(1, 1)] * 46))
    assert small["diff_pp"] == -8.0 and not small["flagged"] and not small["clear_drop"]
    noisy = g.task_stats(rows([(0, 1)] * 10 + [(1, 0)] * 5 + [(1, 1)] * 35))
    assert noisy["flagged"] and noisy["ci95_pp"][1] >= 0 and not noisy["clear_drop"]
    m = g.macro_stats({"x": rows([(0, 1)] * 1 + [(1, 1)] * 9), "y": rows([(1, 1)] * 10)})
    assert m["diff_pp"] == -5.0 and m["flagged"]
    m2 = g.macro_stats({"x": rows([(1, 1)] * 10), "y": rows([(1, 1)] * 10)})
    assert m2["diff_pp"] == 0.0 and not m2["flagged"] and m2["ci95_pp"] == [0.0, 0.0]


def test_task_stats_finish_rates():
    r = [{"adapter": {"correct": True, "finished": True}, "base": {"correct": False, "finished": False}},
         {"adapter": {"correct": False, "finished": True}, "base": {"correct": True, "finished": True}}]
    s = g.task_stats(r)
    assert s["adapter"]["finish_rate"] == 1.0 and s["base"]["finish_rate"] == 0.5
    assert s["adapter"]["correct_when_finished"] == [1, 2] and s["base"]["correct_when_finished"] == [1, 1]
    assert (s["adapter_only"], s["base_only"]) == (1, 1)


# ------------------------------------------------------------------ the two-arm loop with a stub model

class StubModel:
    def __init__(self):
        self.disabled = False

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False


class StubGenerate:
    def __init__(self):
        self.model, self.processor = StubModel(), None


def stub_tok(text, add_special_tokens=False):
    return {"input_ids": text.split()}


class StubGen:
    """Adapter answers every item correctly; base answers nothing. Records (arm, seed, texts) per call."""

    def __init__(self, by_text):
        self.calls, self.by_text = [], by_text

    def __call__(self, model, tok, texts, seed, sp):
        arm = "base" if model.disabled else "adapter"
        self.calls.append((arm, seed, tuple(texts), sp["max_new_tokens"]))
        out = []
        for t in texts:
            it = self.by_text[t]
            if arm == "base":
                out.append(("<|content_thinking|>hmm", 8, False))
                continue
            gold = it["gold"]
            if it["task"] == "gsm8k":
                out.append((A(f"Final answer: {gold}"), 5, True))
            elif it["task"] == "mmlu":
                out.append((A(f"Answer: {gold}"), 5, True))
            elif it["task"] == "ifeval":
                out.append((A("A plain reply with no commas"), 5, True))
            else:
                (name, params), = gold["ground_truth"][0].items()
                out.append((g._tool_text(name, {k: v[0] for k, v in params.items() if v[0] != ""}), 5, True))
        return out


def cli(out, *extra):
    tasks = available_tasks()
    n = ",".join(f"{t}={SMALL_N[t]}" for t in tasks)
    return ["--adapter", "unused", "--out", str(out), "--tasks", ",".join(tasks), "--n", n, "--batch", "4", "--max-new-tokens", "8",
            "--data-dir", str(FIXTURE_DATA), "--fixture-data", "--tiny-model", "tiny", "--tiny-adapter", "tinyad", *extra]


def run_stub(out, gen, *extra):
    logs = []
    rc = g.main(cli(out, *extra), loader=lambda args, sp: (StubGenerate(), stub_tok), gen_fn=gen, fetcher=fixture_fetch, log=logs.append)
    return rc, logs


def by_text_for(out_args):
    args = g.parse_args(out_args)
    items, _ = g.load_selection(args.tasks, args.n, args.select_seed, args.data_dir, fixture_fetch)
    return {g.render(stub_tok, it, args.effort): it for it in items}, items


def test_two_arm_loop_seeds_order_records_and_summary(tmp_path):
    out = tmp_path / "out"
    by_text, items = by_text_for(cli(out))
    gen = StubGen(by_text)
    rc, logs = run_stub(out, gen)
    assert rc == 0 and logs[-1] == "GENERAL_CHECK_DONE"
    n_batches = -(-len(items) // 4)
    assert [(c[0], c[1]) for c in gen.calls] == [(arm, 7000 + b) for b in range(n_batches) for arm in ("adapter", "base")]
    for b in range(n_batches):
        assert gen.calls[2 * b][2] == gen.calls[2 * b + 1][2]                      # same rows for both arms
    lens = [len(t.split()) for c in gen.calls[::2] for t in c[2]]
    assert lens == sorted(lens)                                                    # ordered by rendered length
    assert all(c[3] == 8 for c in gen.calls)
    recs = {arm: [json.loads(x) for x in (out / f"records_{arm}.jsonl").read_text().splitlines()] for arm in ("adapter", "base")}
    assert all(len(v) == len(items) for v in recs.values())
    assert {r["key"] for r in recs["adapter"]} == {it["key"] for it in items}
    assert all(r["seed"] == 7000 + r["batch"] for v in recs.values() for r in v)
    s = json.loads((out / "summary.json").read_text())
    for t in available_tasks():
        ts = s["tasks"][t]
        assert ts["adapter"]["accuracy"] == 1.0 and ts["base"]["accuracy"] == 0.0 and ts["diff_pp"] == 100.0, t
        assert ts["base"]["finish_rate"] == 0.0 and ts["n_missing"] == 0
    assert s["macro"]["diff_pp"] == 100.0 and s["flags"] == {"flagged_tasks": [], "clear_drop_tasks": [], "macro_flagged": False}
    assert s["items_sha256"] == (out / "items_sha256.txt").read_text().split()[0]
    assert json.loads((out / "plan.json").read_text())["seeds"] == [7000 + b for b in range(n_batches)]


def test_reversed_arms_flag_a_clear_drop(tmp_path):
    out = tmp_path / "out"
    by_text, _ = by_text_for(cli(out))
    inner = StubGen(by_text)

    def swapped(model, tok, texts, seed, sp):
        model.disabled = not model.disabled
        try:
            return inner(model, tok, texts, seed, sp)
        finally:
            model.disabled = not model.disabled

    run_stub(out, swapped)
    s = json.loads((out / "summary.json").read_text())
    assert set(s["flags"]["clear_drop_tasks"]) == set(available_tasks()) and s["macro"]["flagged"]


def test_resume_reruns_only_missing_batch_arms(tmp_path):
    out = tmp_path / "out"
    by_text, items = by_text_for(cli(out))
    run_stub(out, StubGen(by_text))
    first = (out / "summary.json").read_text()

    def never(*a):
        raise AssertionError("resume must not regenerate a recorded batch")

    rc, logs = run_stub(out, never, "--resume")
    assert rc == 0 and json.loads((out / "summary.json").read_text())["tasks"] == json.loads(first)["tasks"]
    lines = (out / "records_base.jsonl").read_text().splitlines()
    last_batch = json.loads(lines[-1])["batch"]
    kept = [x for x in lines if json.loads(x)["batch"] != last_batch]
    (out / "records_base.jsonl").write_text("\n".join(kept) + "\n" + '{"key": "cut-by-a-kill')        # a torn last line
    gen = StubGen(by_text)
    run_stub(out, gen, "--resume")
    assert [(c[0], c[1]) for c in gen.calls] == [("base", 7000 + last_batch)]
    assert json.loads((out / "summary.json").read_text())["tasks"] == json.loads(first)["tasks"]


def test_partial_records_count_as_missing_not_wrong(tmp_path):
    by_text, items = by_text_for(cli(tmp_path / "x"))
    gen = StubGen(by_text)
    recs = {arm: {} for arm in g.ARMS}
    for it in items[:-1]:
        text = next(t for t, i in by_text.items() if i["key"] == it["key"])
        for arm, model_disabled in (("adapter", False), ("base", True)):
            m = StubModel()
            m.disabled = model_disabled
            t, n, f = gen(m, None, [text], 0, {"max_new_tokens": 8})[0]
            recs[arm][it["key"]] = {"text": t, "n_tokens": n, "finished": f}
    s, _ = g.summarize(items, recs)
    last = items[-1]["task"]
    assert s["tasks"][last]["n_missing"] == 1 and s["tasks"][last]["n"] == s["tasks"][last]["n_planned"] - 1


@pytest.mark.skipif(g.torch is None, reason="torch not installed")
def test_gen_batch_matches_run_eval_contract():
    torch = g.torch

    class Tok:
        pad_token_id, eos_token_id = 0, 2

        def __call__(self, texts, return_tensors=None, padding=None, add_special_tokens=False):
            ids = [[5] * len(t) for t in texts]
            L = max(map(len, ids))
            return {"input_ids": torch.tensor([[0] * (L - len(r)) + r for r in ids]),
                    "attention_mask": torch.tensor([[0] * (L - len(r)) + [1] * len(r) for r in ids])}

        def decode(self, row, skip_special_tokens=False):
            return " ".join(str(int(x)) for x in row)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, temperature, top_p, pad_token_id):
            assert do_sample and pad_token_id == 0
            new = torch.tensor([[7, 2, 0], [7, 7, 7]])
            return torch.cat([input_ids, new], dim=1)

    out = g.gen_batch(Model(), Tok(), ["ab", "abcd"], 7000, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 3})
    assert out == [("7 2", 2, True), ("7 7 7", 3, False)]


@pytest.mark.skipif(not (HAS_PARQUET and HAS_IFEVAL), reason="needs pyarrow and the IFEval dependencies")
def test_cli_dry_run_on_fixtures(tmp_path):
    r = subprocess.run([sys.executable, str(HF_JOBS / "general_check.py"), "--adapter", "x", "--out", str(tmp_path), "--dry-run", "--data-dir",
                        str(FIXTURE_DATA), "--fixture-data", "--n", "ifeval=4,gsm8k=4,mmlu=6,tooluse=4"], capture_output=True, text=True, timeout=600,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)} | ({"NLTK_DATA": __import__("os").environ["NLTK_DATA"]} if "NLTK_DATA" in __import__("os").environ else {}))
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "GENERAL_DRYRUN_OK", r.stdout + r.stderr
    assert (tmp_path / "items.json").is_file() and (tmp_path / "items_sha256.txt").is_file()

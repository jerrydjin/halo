"""eval_interp.py end to end on CPU: scoring reproduces the round-1 numbers from the stored round-1 records, the harness runs with
scripted generators (no model), metrics.json has the documented shape, argument guards, dry-run, and (when a Mini tokenizer dir is
given in MINI_TOK_DIR) the real Transformers+PEFT code path on a tiny random model."""
import gzip, json, os
from pathlib import Path
import pytest

import eval_interp as E
import eval_metrics as M
from toy import make_target

FIX = Path(__file__).parent / "fixtures"
load = lambda arm: json.loads(gzip.open(FIX / f"r1_eval_{arm}_records.json.gz").read())


# ---- scoring reproduces round 1 -----------------------------------------------------------------------------------------
def test_round1_records_rescore_to_the_published_numbers():
    base, trained = M.repeat_summary(load("base")), M.repeat_summary(load("trained"))
    assert (base["solved"], base["n"]) == (1, 30) and (trained["solved"], trained["n"]) == (0, 30)
    assert base["buckets"] == {"wrong_circuit": 19, "distractor": 1, "truncated": 9, "success": 1}
    assert trained["buckets"] == {"truncated": 24, "distractor": 1, "malformed": 2, "wrong_circuit": 3}
    assert [r["seed"] for r in load("base")] == list(range(20000, 20030))
    arm = M.arm_summary([base]); assert arm["score"] == 0.0333 and arm["repeats"] == 1
    d = M.newcombe_diff(1, 30, 0, 30)
    assert round(100 * d["trained_minus_base"], 1) == -3.3 and [round(100 * x, 1) for x in d["newcombe95"]] == [-16.7, 8.3]   # r1_score.py output


def test_arm_summary_pools_repeats():
    a = M.arm_summary([{"n": 30, "solved": 3, "rate": 0.1, "buckets": {"success": 3, "truncated": 27}},
                       {"n": 30, "solved": 6, "rate": 0.2, "buckets": {"success": 6, "truncated": 24}}])
    assert a["score"] == 0.15 and (a["solved_total"], a["n_total"], a["repeats"]) == (9, 60, 2) and a["buckets_total"] == {"success": 9, "truncated": 51}
    assert a["rate_sd_across_repeats"] == round(0.1 / 2 ** 0.5, 4)


# ---- helpers ------------------------------------------------------------------------------------------------------------
def test_chunk_respects_batch_and_memory_budget():
    assert E.chunk([100] * 70) == [list(range(30)), list(range(30, 60)), list(range(60, 70))]
    ch = E.chunk([4000, 4000, 4000, 100, 100], budget=140e6)
    assert sorted(i for c in ch for i in c) == [0, 1, 2, 3, 4] and all(len(c) * 4000 ** 2 <= 140e6 for c in ch if 0 in c or 1 in c or 2 in c)
    assert E.chunk([]) == []


def test_sampling_seed_matches_round1_for_seed0_rep0():
    assert all(E.sampling_seed(0, 0, r, c) == 1000 * r + c for r in range(5) for c in range(3))
    assert len({E.sampling_seed(0, rep, 0, 0) for rep in range(3)}) == 3 and E.sampling_seed(1, 0, 2, 1) == E.sampling_seed(0, 1, 2, 1)


# ---- end to end with scripted generators ----------------------------------------------------------------------------------
def args(tmp_path, *extra):
    return E.normalise(E.build_parser().parse_args(["--backend", "stub", "--out", str(tmp_path / "out"), *extra]))


def test_stub_end_to_end_three_repeats(tmp_path, capsys):
    a = args(tmp_path, "--repeats", "3", "--seed", "0")
    m = E.run_eval(a, E.StubBackend(a), log=lambda *_: None)
    out = capsys.readouterr().out
    assert m["schema"] == "halo-interp-eval/1" and m["complete"] and m["passes_done"] == 6 and m["repeats"] == 3
    b, t = m["arms"]["base"], m["arms"]["trained"]
    assert b["score"] == 0.0 and b["buckets_total"] == {"truncated": 90}        # silent generator never leaves thinking
    assert t["score"] >= 0.9 and t["repeats"] == 3 and len(t["per_repeat"]) == 3 and t["n_targets_per_repeat"] == 30
    assert m["difference"]["trained_minus_base"] > 0.8
    assert f"SCORE base {b['score']:.4f}" in out and f"SCORE trained {t['score']:.4f}" in out and "METRICS_JSON" in out
    on_disk = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert on_disk == m
    for arm in ("base", "trained"):
        for rep in range(3):
            recs = json.loads((tmp_path / "out" / arm / f"repeat{rep}" / "records.json").read_text())
            assert [r["seed"] for r in recs] == list(range(20000, 20030))
            assert len(json.loads((tmp_path / "out" / arm / f"repeat{rep}" / "scored.json").read_text())) == 30


def test_repeats_are_reproducible_and_seed_changes_them(tmp_path):
    def go(sub, seed):
        a = E.normalise(E.build_parser().parse_args(["--backend", "stub", "--out", str(tmp_path / sub), "--repeats", "2", "--seed", str(seed), "--arms", "trained"]))
        return E.run_eval(a, E.StubBackend(a), log=lambda *_: None)
    strip = lambda m: [{k: v for k, v in p.items() if k != "seconds"} for p in m["arms"]["trained"]["per_repeat"]]
    m0, m0b, m5 = go("a", 0), go("b", 0), go("c", 5)
    assert strip(m0) == strip(m0b)                                          # same seed: identical results
    assert [p["sampling_seed"] for p in m0["arms"]["trained"]["per_repeat"]] == [0, 1]
    assert [p["sampling_seed"] for p in m5["arms"]["trained"]["per_repeat"]] == [5, 6]


def test_corrupted_generator_scores_zero_through_the_harness(tmp_path):
    """A generator that always claims the distractor must score 0 and land in the distractor bucket; the harness does not inflate."""
    from solver_r1 import SolverR1
    class Distractor:
        def gen_fn(self, arm, rep, deadline, state):
            inner = SolverR1(4, 24, rng_seed=0)
            def gen(msgs_list, cap, metas):
                outs = inner(msgs_list, cap, metas)
                res = []
                for (t, env, rnd), (text, n, fin) in zip(metas, outs):
                    if "CLAIM" in text:
                        d = make_target(t["seed"])[1]["distractor"]
                        text = text.replace("components:", "components: " + ", ".join(d) + " #", 1)
                        import re; text = re.sub(r"(components: [^\n]*)", lambda m: "components: " + ", ".join(d), text, count=1)
                    res.append((text, n, fin))
                return res
            return gen
    a = args(tmp_path, "--arms", "trained", "--repeats", "1")
    m = E.run_eval(a, Distractor(), log=lambda *_: None)
    t = m["arms"]["trained"]
    assert t["score"] == 0.0 and t["buckets_total"].get("distractor", 0) >= 25 and t["buckets_total"].get("success", 0) == 0


def test_deadline_skips_are_counted_not_hidden(tmp_path):
    class Late:
        def gen_fn(self, arm, rep, deadline, state):
            def gen(msgs_list, cap, metas):
                state["skipped_deadline"] += len(msgs_list)
                return [("", 0, False)] * len(msgs_list)
            return gen
    a = args(tmp_path, "--arms", "base", "--repeats", "1")
    m = E.run_eval(a, Late(), log=lambda *_: None)
    p = m["arms"]["base"]["per_repeat"][0]
    assert p["solved"] == 0 and p["buckets"] == {"truncated": 30} and p["skipped_deadline_turns"] == 150      # 30 targets x 5 rounds, counted per (target, round)


# ---- argument guards, dry-run ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [["--arms", "trained"], ["--arms", "oracle"], ["--repeats", "0"], ["--target-seed-start", "100000"],
                                  ["--target-seed-start", "20090", "--n-targets", "30"], ["--target-seed-start", "7700"]])
def test_bad_args_exit_with_message(argv):
    with pytest.raises(SystemExit):
        E.normalise(E.build_parser().parse_args(argv))


def test_output_inside_repo_is_refused():
    with pytest.raises(SystemExit) as e:
        E.normalise(E.build_parser().parse_args(["--out", str(E.REPO / "competition" / "out")]))
    assert "inside the repository" in str(e.value)


def test_base_only_by_default_without_adapter_and_both_with_it():
    assert E.normalise(E.build_parser().parse_args([])).arms_list == ["base"]
    assert E.normalise(E.build_parser().parse_args(["--adapter", "org/x"])).arms_list == ["base", "trained"]
    assert E.normalise(E.build_parser().parse_args(["--adapter", "none"])).adapter == ""



def test_seed_and_repeats_env_override_the_written_flags(tmp_path, monkeypatch):
    """The written eval_command has --repeats 3 --seed 0. If the judges pass SEED (and, if they loop seeds
    themselves, REPEATS=1), those values win without editing the command."""
    a = E.normalise(E.build_parser().parse_args(["--backend", "stub", "--out", str(tmp_path / "out"), "--repeats", "3", "--seed", "0"]))
    assert a.seed == 0 and a.repeats == 3
    monkeypatch.setenv("SEED", "7"); monkeypatch.setenv("REPEATS", "1")
    a = E.normalise(E.build_parser().parse_args(["--backend", "stub", "--out", str(tmp_path / "out"), "--repeats", "3", "--seed", "0"]))
    assert a.seed == 7 and a.repeats == 1


def test_dry_run_writes_nothing_and_checks_gold_claims(tmp_path, capsys):
    out = tmp_path / "never"
    rc = E.main(["--backend", "stub", "--dry-run", "--out", str(out)])
    j = json.loads(capsys.readouterr().out)
    assert rc == 0 and j["gold_claims_score_success"] == 30 and j["targets"] == 30 and not out.exists() and j["problems"] == []


def test_dry_run_flags_a_broken_adapter_dir(tmp_path, capsys):
    (tmp_path / "ad").mkdir()
    rc = E.main(["--dry-run", "--adapter", str(tmp_path / "ad"), "--out", str(tmp_path / "o")])
    assert rc == 1 and "adapter_config.json" in capsys.readouterr().out


# ---- real Transformers + PEFT path on a tiny random model (needs a Mini tokenizer dir; torch, transformers, peft) --------------------
MINI_TOK = os.environ.get("MINI_TOK_DIR")


@pytest.mark.skipif(not MINI_TOK, reason="set MINI_TOK_DIR to a Mini tokenizer dir (tokenizer files only) to run the HF-path smoke")
def test_hf_backend_with_tiny_random_model_and_adapter(tmp_path):
    torch = pytest.importorskip("torch"); pytest.importorskip("peft")
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(MINI_TOK, trust_remote_code=True)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=8192, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    torch.manual_seed(0); m = LlamaForCausalLM(cfg).to(torch.bfloat16)
    m.save_pretrained(tmp_path / "base"); tok.save_pretrained(tmp_path / "base")
    get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], init_lora_weights=False)).save_pretrained(tmp_path / "ad")
    a = E.normalise(E.build_parser().parse_args(["--loader", "causal", "--model", str(tmp_path / "base"), "--revision", "", "--adapter", str(tmp_path / "ad"),
                                                  "--n-targets", "3", "--repeats", "2", "--cap", "12", "--out", str(tmp_path / "out")]))
    be = E.HFBackend(a, log=lambda *_: None)
    msgs = [[{"role": "user", "content": "hello"}], [{"role": "user", "content": "a longer prompt about neurons"}]]
    # reasoning_effort reaches the chat template
    assert "Thinking effort level: 0.1" in be.render(msgs[0])
    state = {"oom": None, "skipped_deadline": 0}; meta = [({"seed": 1}, None, 0)] * 2
    g_base = be.gen_fn("base", 0, None, state); g_tr = be.gen_fn("trained", 0, None, state)
    ob1, ob2, ot = g_base(msgs, 12, meta), g_base(msgs, 12, meta), g_tr(msgs, 12, meta)
    assert ob1 == ob2                                                      # same seed, same arm: identical samples
    assert ob1 != ot                                                       # adapter on vs off changes the model
    # base arm == the bare model without any adapter
    with be.model.disable_adapter():
        bare = be._generate(msgs, E.sampling_seed(0, 0, 0, 0), 12, None)
    assert bare == g_base(msgs, 12, meta)
    # full harness through the real generate path (random model: everything truncates; this checks plumbing, not quality)
    mm = E.run_eval(a, be, log=lambda *_: None)
    assert mm["passes_done"] == 4 and mm["arms"]["base"]["buckets_total"] == {"truncated": 6}

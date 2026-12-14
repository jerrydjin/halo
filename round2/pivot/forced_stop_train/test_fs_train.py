"""Tests for the forced-stop training prep. Fast, CPU, no network. Tests that need torch / transformers / halo / the Mini tokenizer skip cleanly.
Run: python -m pytest -q round2/pivot/forced_stop_train/test_fs_train.py -s"""
from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_combined as BC  # noqa: E402
import build_groups as B  # noqa: E402
import fs_common as F  # noqa: E402
import fs_offline_grpo as W  # noqa: E402
import price as P  # noqa: E402

FX = HERE / "fixtures"
SPECIAL_NAMES = {F.MM: "<|message_model|>", F.CT: "<|content_thinking|>", F.END: "<|end_message|>", F.CTX: "<|content_text|>", F.EOS: "<|content_model_end_sampling|>"}
CHAR_BASE = 300000


class StubTokenizer:
    """Reversible stand-in for the Mini tokenizer: specials <-> their literal names, real ids < 199998 <-> '⟦id⟧', any other text run <-> 4-character
    chunks with ids >= CHAR_BASE from a per-instance vocabulary (so a ~110-character answer is ~30 tokens, like the real ~40)."""
    eos_token_id = F.EOS
    all_special_ids = list(range(F.SPECIAL_MIN, F.SPECIAL_MAX + 1))
    _rx = re.compile(r"<\|[a-z_0-9]+\|>|⟦\d+⟧|(?:(?!<\||⟦).)+", re.S)

    def __init__(self):
        self.name_to_id = {v: k for k, v in SPECIAL_NAMES.items()}; self.vocab = {}; self.inv = {}

    def _name(self, i):
        return SPECIAL_NAMES.get(i, f"<|sp_{i}|>")

    def _chunk_id(self, s):
        if s not in self.vocab:
            self.vocab[s] = CHAR_BASE + len(self.vocab); self.inv[self.vocab[s]] = s
        return self.vocab[s]

    def decode(self, ids, **_):
        out = []
        for i in ids:
            if F.SPECIAL_MIN <= i <= F.SPECIAL_MAX:
                out.append(self._name(i))
            elif i >= CHAR_BASE:
                out.append(self.inv[i])
            else:
                out.append(f"⟦{i}⟧")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False, **_):
        ids = []
        for m in self._rx.findall(text):
            if m.startswith("<|") and m.endswith("|>") and len(m) > 3:
                ids.append(self.name_to_id[m] if m in self.name_to_id else int(m[5:-2]) if m.startswith("<|sp_") else None)
                assert ids[-1] is not None, m
            elif m.startswith("⟦") and m.endswith("⟧"):
                ids.append(int(m[1:-1]))
            else:
                ids += [self._chunk_id(m[i:i + 4]) for i in range(0, len(m), 4)]
        return {"input_ids": ids}


def fixtures():
    D = json.load(open(FX / "pilot_data.json")); samples = F.read_jsonl(FX / "samples.jsonl")
    return copy.deepcopy(D["traces"]), samples


def synthetic_s1(traces, tok, extra=80, tail_ids=None):
    """S1 records whose body = pilot body_ids + `extra` regular tokens (the pilot body stops at the largest cut)."""
    recs = []
    for t in traces:
        body = list(t["body_ids"]) + (tail_ids or [1000 + (i % 500) for i in range(extra)])
        recs.append({"id": t["id"], "j": t["j"], "stratum": t["stratum"], "seed": t["seed"], "finish_reason": "length", "n_tokens": 2048,
                     "text": F.HEADER + tok.decode(body)})
    return recs


def fake_score(trace, prefix_text, sample):
    """Deterministic fake scorer from the fixture text: 'correct' iff the claimed function line contains AND and k is even, or k == 1 at cut 1800."""
    fn = next((l for l in sample["text"].splitlines() if l.startswith("function:")), "")
    return {"ok": ("AND" in fn and int(sample["k"]) % 2 == 0) or (int(sample["k"]) == 1 and int(sample["nominal"]) == 1800)}


def build(**kw):
    tok = StubTokenizer(); traces, samples = fixtures()
    s1 = kw.pop("s1", None) or synthetic_s1(traces, tok)
    return B.build_groups(traces, kw.pop("samples", samples), s1, tok, score_fn=kw.pop("score_fn", fake_score), **kw), tok


# ---------------------------------------------------------------- builder
def test_builder_schema_and_invariants():
    (rows, rep), tok = build()
    assert rows and rep["n_groups"] == len(rows)
    for i, r in enumerate(rows):
        assert set(r) == {"prompt", "completions", "rewards", "meta"}
        assert isinstance(r["prompt"], str) and all(isinstance(c, str) for c in r["completions"]) and len(r["completions"]) == len(r["rewards"])
        m = r["meta"]; assert m["group"] == i and m["source"] == "forced_stop"
        for k in ("tid", "id", "seed", "stratum", "nominal", "cut", "n_forced", "n_correct", "n_dropped_len", "prefix_tokens", "prompt_tokens", "natural_tail_tokens"):
            assert k in m, k
        p_ids = tok(r["prompt"])["input_ids"]
        assert p_ids[-(m["cut"] + 2):-m["cut"]] == F.HEADER_IDS and len(p_ids) == m["prompt_tokens"] <= 3712
        forced, nat = r["completions"][:-1], r["completions"][-1]
        assert len(forced) == m["n_forced"] and sum(1 for x in r["rewards"][:-1] if x == 1.0) == m["n_correct"] >= 1
        for c in forced:
            ids = tok(c)["input_ids"]; assert ids[:3] == F.END_TRIPLE and ids[-2:] == F.CLOSE_IDS and len(ids) <= 64
        nid = tok(nat)["input_ids"]
        assert len(nid) == 64 and not any(F.is_special(x) for x in nid) and not nat.startswith(F.END_TRIPLE_TEXT)
        assert r["rewards"][-1] == 0.0 and max(r["rewards"]) == 1.0
        F.check_seed(m["seed"])
    assert rep["totals"]["forced_finished"] == rep["totals"]["forced_sampled"] == 280
    assert rep["groups_all_forced_correct"] >= 0 and rep["max_prompt_length_ok"]
    print("\nBUILDER", json.dumps({k: rep[k] for k in ("n_groups", "n_rows", "rescue_rate_overall", "mean_n_correct", "groups_all_forced_correct")}))


def test_builder_filters_and_scored_file_path():
    traces, samples = fixtures()
    scored = {(s["tid"], int(s["nominal"]), int(s["k"])): {"ok": fake_score(None, "", s)["ok"]} for s in samples}
    tok = StubTokenizer()
    rows_a, _ = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, score_fn=fake_score)
    rows_b, _ = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, scored=scored)
    assert [r["rewards"] for r in rows_a] == [r["rewards"] for r in rows_b]
    rows, rep = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, score_fn=fake_score, cuts=[1800], tiers=["L3-full"])
    assert rows and all(r["meta"]["nominal"] == 1800 and r["meta"]["stratum"] == "L3-full" for r in rows)
    rows, _ = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, score_fn=fake_score, max_groups_per_trace=1)
    assert len({r["meta"]["tid"] for r in rows}) == len(rows)
    rows, rep = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, score_fn=fake_score, min_correct=3)
    assert all(r["meta"]["n_correct"] >= 3 for r in rows) and rep["totals"]["skip_degenerate_lt_min_correct"] > 0


def test_length_samples_dropped_and_counted():
    traces, samples = fixtures(); tok = StubTokenizer()
    for s in samples:
        if s["k"] == 3:
            s["finish_reason"] = "length"; s["finished"] = False; s["text"] = s["text"].replace("<|end_message|>", "")
    rows, rep = B.build_groups(traces, samples, synthetic_s1(traces, tok), tok, score_fn=fake_score)
    assert rep["totals"]["forced_dropped_length"] == 70
    assert all(r["meta"]["n_dropped_len"] == 1 and r["meta"]["n_forced"] == 3 for r in rows)


def test_tail_invariants_skip():
    traces, samples = fixtures(); tok = StubTokenizer()
    rows, rep = B.build_groups(traces, samples, synthetic_s1(traces, tok, extra=10), tok, score_fn=fake_score)
    assert rep["totals"]["skip_tail_short"] > 0          # largest cut: only 10 natural tokens left
    rows, rep = B.build_groups(traces, samples, synthetic_s1(traces, tok, tail_ids=[1000] * 5 + [F.END] + [1000] * 70), tok, score_fn=fake_score)
    assert rep["totals"].get("skip_tail_special", 0) == 0 and rep["totals"]["skip_tail_short"] > 0   # S1 body is cut at the first <|end_message|>
    s1 = synthetic_s1(traces, tok, tail_ids=[1000] * 5 + [F.EOS] + [1000] * 70)
    rows, rep = B.build_groups(traces, samples, s1, tok, score_fn=fake_score)
    assert rep["totals"]["skip_tail_special"] > 0 and all(F.EOS not in tok(r["completions"][-1])["input_ids"] for r in rows)


def test_s1_mismatch_and_bad_sample_fail_loud():
    traces, samples = fixtures(); tok = StubTokenizer()
    s1 = synthetic_s1(traces, tok); bad = copy.deepcopy(traces); bad[0]["body_ids"][5] += 1
    with pytest.raises(AssertionError, match="disagree"):
        B.build_groups(bad, samples, s1, tok, score_fn=fake_score)
    s2 = copy.deepcopy(samples); s2[0]["text"] = s2[0]["text"].replace("<|end_message|>", "")
    with pytest.raises(AssertionError, match="does not end"):
        B.build_groups(traces, s2, s1, tok, score_fn=fake_score)


# ---------------------------------------------------------------- leak guard
@pytest.mark.parametrize("seed,ok", [(300000, True), (399999, True), (299999, False), (20050, False), (7710, False), (400000, False), (400119, False), (400120, False)])
def test_seed_guard(seed, ok):
    if ok:
        F.check_seed(seed)
    else:
        with pytest.raises(AssertionError, match="LEAK GUARD"):
            F.check_seed(seed)


def test_leak_guard_builder_and_cli_exit():
    traces, samples = fixtures(); tok = StubTokenizer(); s1 = synthetic_s1(traces, tok)
    traces[3]["seed"] = 400005
    with pytest.raises(AssertionError, match="LEAK GUARD"):
        B.build_groups(traces, samples, s1, tok, score_fn=fake_score)
    d = Path(tempfile.mkdtemp())
    json.dump({"meta": {}, "traces": traces}, open(d / "pilot_data.json", "w")); F.write_jsonl(d / "samples.jsonl", samples); F.write_jsonl(d / "s1_records.jsonl", s1)
    assert B.main(["--pilot-dir", str(d), "--out", str(d / "o")]) == 3


# ---------------------------------------------------------------- advantages
def group(rewards):
    return {"completions": [F.END_TRIPLE_TEXT + "a" + F.CLOSE_TEXT] * (len(rewards) - 1) + ["natural tail"], "rewards": rewards}


@pytest.mark.parametrize("rewards", [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]])
def test_advantage_probe(rewards):
    z = B.advantage_probe(group(rewards), "z_norm")
    assert z["stop_token_mass"] > 0 and abs(z["stop_token_mass"] + z["natural_A"]) < 1e-9 and z["zero_sum"]
    q = B.advantage_probe(group(rewards), "quantile_norm")
    assert q["stop_token_mass"] > 0 and q["natural_A"] < 0 and q["end_logit_push"] > 0
    # quantile_norm is rank based and NOT zero-sum under ties: the spec's identity holds only for z_norm. Pin the actual group sums.
    want_sum = {(1, 0, 0, 0, 0): 0.2683, (1, 1, 0, 0, 0): 0.1100, (1, 1, 1, 1, 0): -0.2683}[tuple(rewards)]
    assert abs(q["group_sum"] - want_sum) < 1e-3
    for p in (z, q):
        assert abs(p["stop_token_mass_after_clamp_if_all_clamped"] - sum(a for a in p["advantages"][:-1] if a > 0)) < 1e-12
        assert p["stop_token_mass_after_clamp_if_all_clamped"] >= p["stop_token_mass"]
        print(f"\nPROBE {p['method']:13s} r={rewards} A={[round(a, 4) for a in p['advantages']]} stop_mass={p['stop_token_mass']:.4f} "
              f"natural_A={p['natural_A']:.4f} sum={p['group_sum']:.4f} end_push(pi=.01)={p['end_logit_push']:.4f} after_clamp={p['stop_token_mass_after_clamp_if_all_clamped']:.4f} impl={p['impl']}")


def test_local_twin_matches_halo():
    pytest.importorskip("torch"); pytest.importorskip("scipy")
    sys.path.insert(0, str(F.REPO))
    adv = pytest.importorskip("halo.trainers.grpo.objective.advantages")
    for r in ([1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [1.1, 1.05, 1.0, 0.0]):
        for m in ("z_norm", "quantile_norm"):
            assert max(abs(a - b) for a, b in zip(adv.compute_group_advantages(r, m, 0.0), F.local_group_advantages(r, m))) < 1e-9


# ---------------------------------------------------------------- wrapper (pure parts + Halo parts when importable)
def test_no_eos_close_and_passthrough():
    ids = [[1, 2, 3], [5, 6, 7, 8, 9], [F.END, F.EOS]]
    assert F.no_eos_close_completions(ids, None, frozenset([F.EOS]), 4) == [[1, 2, 3], [5, 6, 7, 8], [F.END, F.EOS]]
    assert F.no_eos_close_completions(ids, None, frozenset([F.EOS]), None) == ids
    assert F.no_eos_close_completions(ids, None, frozenset([F.EOS]), 0) == ids
    row = {"prompt": "<|message_user|>x", "completions": ["a", "b"], "rewards": [1.0, 0.0], "meta": {"k": 1}}
    assert F.passthrough_render_row(copy.deepcopy(row), tokenizer=None) == row and F.is_prerendered_row(row)
    with pytest.raises(AssertionError):
        F.passthrough_render_row({"prompt": "x", "completions": [[{"role": "assistant", "content": "a"}]]})


def test_argv_and_config_strip(tmp_path, monkeypatch):
    assert W.split_argv(["c.yaml", "--init-adapter", "/a", "--learning_rate=1e-5"]) == ("c.yaml", ["--learning_rate=1e-5"], "/a")
    assert W.split_argv(["c.yaml", "--init-adapter=/b"]) == ("c.yaml", [], "/b")
    clean, popped = W.strip_config(HERE / "configs" / "fs-reinforce-from-grpo50.yaml", tmp_path)
    assert popped == {"init_adapter": "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"} and "init_adapter" not in clean.read_text()
    monkeypatch.delenv("FS_INIT_ADAPTER", raising=False)
    assert W.resolve_init_adapter(None, popped) == popped["init_adapter"]
    monkeypatch.setenv("FS_INIT_ADAPTER", "/env"); assert W.resolve_init_adapter(None, popped) == "/env"; assert W.resolve_init_adapter("/argv", popped) == "/argv"
    _, p2 = W.strip_config(HERE / "configs" / "fs-reinforce-from-base.yaml", tmp_path); assert p2 == {}


def test_configs_match_spec():
    import yaml
    base = yaml.safe_load(open(F.PIVOT / "configs" / "grpo-pivot-mini-lora.yaml"))
    for f, mcl in (("fs-reinforce-from-base.yaml", 64), ("fs-reinforce-from-grpo50.yaml", 64), ("fs-combined-grpo-plus-forced.yaml", 2048), ("fs-combined-from-grpo50.yaml", 2048)):
        c = yaml.safe_load(open(HERE / "configs" / f))
        want = dict(policy_gradient_formulation="reinforce", loss_type="dapo", advantage_method="quantile_norm", min_log_prob=-3.0, kl_beta=0.0,
                    drop_degenerate_groups=True, max_prompt_length=3712, max_completion_length=mcl, learning_rate=1e-4, lr_scheduler_type="cosine",
                    warmup_steps=3, max_steps=50, per_device_train_batch_size=1, gradient_accumulation_steps=8, seed=42, save_steps=10)
        assert {k: c[k] for k in want} == want, f
        assert "reasoning_effort_field" not in c and "PLACEHOLDER" in c["dataset"][0]
        for k in ("lora_r", "lora_alpha", "lora_dropout", "lora_target_modules", "model_name_or_path", "use_chunked_grpo_logprobs"):
            assert c[k] == base[k], (f, k)
        arm = "combined50" if "from-grpo50" in f and "combined" in f else f.split("-")[-1].split(".")[0].replace("forced", "combined")
        assert c["output_dir"] == {"base": "checkpoints/interp-pivot-fs-base-lora", "grpo50": "checkpoints/interp-pivot-fs-grpo50-lora",
                                   "combined": "checkpoints/interp-pivot-fs-combined-lora", "combined50": "checkpoints/interp-pivot-fs-combined50-lora"}[arm]


def _halo():
    pytest.importorskip("torch"); pytest.importorskip("transformers"); pytest.importorskip("datasets")
    sys.path.insert(0, str(F.REPO))
    pytest.importorskip("halo.configs.grpo_offline")


def test_configs_parse_with_halo():
    _halo()
    for f in ("fs-reinforce-from-base.yaml", "fs-reinforce-from-grpo50.yaml", "fs-combined-grpo-plus-forced.yaml", "fs-combined-from-grpo50.yaml"):
        (sa, cfg, mc, pa), popped = W.parse_config(HERE / "configs" / f)
        assert cfg.policy_gradient_formulation == "reinforce" and cfg.max_prompt_length == 3712 and mc.lora_r == 16 and mc.lora_alpha == 32
        assert ("init_adapter" in popped) == ("grpo50" in f)


def test_install_patches_with_halo():
    _halo()
    import halo.data.pipeline.prompt_completion as PC
    S = W.load_offline_script(); flags = W.install_patches(S)
    try:
        assert flags == {"render_patched": True, "close_patched": True} and PC._close_completions is F.no_eos_close_completions
        row = {"prompt": "<|message_user|>x", "completions": ["a"], "rewards": [1.0]}
        assert S.render_offline_grpo_row(dict(row), tokenizer=None, tools_field=None, reasoning_effort_field=None) == row
    finally:
        PC._close_completions = PC._fs_stock_close


# ---------------------------------------------------------------- real tokenizer (skipped when absent)
def _real_tok():
    pytest.importorskip("transformers")
    try:
        return F.load_tokenizer()
    except FileNotFoundError:
        pytest.skip("Mini tokenizer.json not available (set PIVOT_TOKDIR)")


def test_builder_real_tokenizer_fixtures():
    tok = _real_tok(); F.assert_special_ids(tok)
    traces, samples = fixtures()
    rows, rep = B.build_groups(traces, samples, F.read_jsonl(FX / "s1_records.jsonl"), tok, score_fn=fake_score)
    assert rows and rep["max_prompt_length_ok"]
    for r in rows:
        assert F.enc(tok, r["prompt"])[-(r["meta"]["cut"] + 2):-r["meta"]["cut"]] == F.HEADER_IDS
        assert len(F.enc(tok, r["completions"][-1])) == 64


def test_combined_equivalence_real_rows():
    tok = _real_tok(); _halo()
    raw = F.read_jsonl(BC.GRPO_DATA)[:24]; metas = F.read_jsonl(BC.GRPO_META)[:24]
    pre = BC.prerender_grpo(raw, metas, BC.stock_renderer(tok))
    eq = BC.equivalence_check(raw, pre, tok, n=24)
    print("\nEQUIVALENCE", json.dumps(eq)); assert eq["ok"] and eq["groups"] >= 20


# ---------------------------------------------------------------- combined mix
def _rows(n, k, src):
    return [{"prompt": f"{src}{i}", "completions": ["c"] * k, "rewards": [1.0] + [0.0] * (k - 1), "meta": {"source": src}} for i in range(n)]


@pytest.mark.parametrize("frac", [0.25, 0.5, 0.75])
def test_mix_counts(frac):
    g, f = _rows(311, 4, "grpo"), _rows(1000, 5, "fs")
    rows, s = BC.mix(g, f, frac, seed=1)
    assert abs(s["forced_row_fraction_achieved"] - frac) < 0.01 and len(rows) == s["forced_groups"] + s["grpo_groups"]
    assert s["grpo_groups"] == 311 or s["grpo_subsampled"]
    print(f"\nMIX F={frac}", json.dumps(s))


def test_mix_insufficient_forced_and_cap():
    g, f = _rows(311, 4, "grpo"), _rows(60, 5, "fs")
    rows, s = BC.mix(g, f, 0.5, seed=0)
    assert s["forced_groups"] == 60 and s["grpo_subsampled"] and abs(s["forced_row_fraction_achieved"] - 0.5) < 0.02
    _, s = BC.mix(g, _rows(1000, 5, "fs"), 0.5, max_forced_groups=100)
    assert s["forced_groups"] == 100 and s["forced_groups_available"] == 1000
    t = BC.mix_table(g, _rows(1000, 5, "fs"))
    assert t["F=0.5"]["trained_rows_of_400"] == {"grpo": 200, "forced": 200} and t["F=0.5"]["forced_loss_token_share"] < 0.05
    assert [round(t[k]["forced_loss_token_share"], 3) for k in ("F=0.25", "F=0.5", "F=0.75")] == [0.008, 0.025, 0.07]
    m = BC.uniform_meta({"source": "grpo", "seed": 300001}); assert tuple(m) == BC.META_KEYS and m["forced_k"] == []


# ---------------------------------------------------------------- price
def test_price_reproduces_design_numbers():
    design = json.load(open(P.FS_OUT / "DESIGN_NUMBERS.json")); ps = design["pricing_sampling"]
    for key in ("full_all_tiers_snapped", "L3_full_only_snapped", "pilot_(all L3-full P2-true cuts + 300 random other L3-full cuts)"):
        got = P.sampling_expected(ps[key])["seconds"]; assert abs(got - ps[key]["expected"]["seconds"]) <= 1.0, (key, got)
        assert abs(P.usd(got) - ps[key]["expected"]["usd"]) < 0.003
    ref = json.load(open(P.FS_OUT / "SCREEN_SIZES.json"))["n=100"]["memory_rule_chunks(n*L^2<=140e6 -> max 43)"]
    sp = P.screen_price([(c, 1794) for c in P.chunk_sizes(100)])
    assert sp["chunks"] == ref["chunks"] == [34, 33, 33] and abs(sp["base_plus_adapter"]["expected_s"] - ref["expected_s"]) <= 2
    assert sp["base_pass_s"] in (1441, 1442) and sp["adapter_pass_s"] in (1532, 1533)


def test_price_training_and_reprice():
    design = json.load(open(P.FS_OUT / "DESIGN_NUMBERS.json"))
    m = P.grpo_measured(json.load(open(F.PIVOT / "grpo/run/result.json")), json.load(open(F.PIVOT / "grpo/run/grpo_metrics.json")))
    assert m["s_per_step"] == 9.6 and abs(m["fixed_s(load+tokenize+save, = wall - train_runtime)"] - 98.7) < 0.05
    t = P.train_price(50, m, 9.6)   # the measured GRPO rate
    assert abs(P.train_price(50, m)["expected_s"] - (98.7 + 35.58 + 49 * 12.5)) < 0.1   # default = FS rows ~3.65k tokens: 12.5 s/step
    assert t["rows"] == 400 and abs(t["expected_s"] - (98.7 + 35.58 + 49 * 9.6)) < 0.1 and t["timeout_s"] == P.ceil10(t["expected_s"] * 1.3)
    assert abs(t["cap_usd"] - (t["timeout_s"] + 100) * 0.001414) < 1e-4 and t["cap_usd"] < 10
    pilot_tokens = design["pricing_sampling"]["pilot_(all L3-full P2-true cuts + 300 random other L3-full cuts)"]["prompt_tokens_sum_per_request"]
    assert pilot_tokens == 1438319
    meas = P.pilot_measured({"sampling_wall_s": pilot_tokens / 15000.0, "samples_written": 1924, "server_ready_since_launch": 188.0}, design)
    assert meas["requests"] == 481 and abs(meas["measured_rate_tok_s"] - 15000.0) < 0.1
    rp = P.reprice_sampling(design, meas)
    full = design["pricing_sampling"]["full_all_tiers_snapped"]
    assert abs(rp["all_L3_tiers_3826_cuts"]["expected_s"] - (188 + full["prompt_tokens_sum_per_request"] / 15000.0)) < 0.1
    samples = F.read_jsonl(FX / "samples.jsonl")
    meas2 = P.pilot_measured({"sampling_wall_s": 100.0}, design, samples)
    assert meas2["requests"] == len({(s["tid"], s["nominal"]) for s in samples}) == 70


def test_price_cli_runs(tmp_path):
    out = tmp_path / "PRICE_TABLE.json"
    pr = tmp_path / "pilot_result.json"; pr.write_text(json.dumps({"sampling_wall_s": 300.0, "samples_written": 1924, "server_ready_since_launch": 150.0}))
    assert P.main(["--out", str(out), "--pilot-result", str(pr), "--pilot-samples", str(FX / "samples.jsonl")]) == 0
    p = json.load(open(out)); assert p["sampling_repriced"] and all(ln["cap_usd"] < 10 for ln in p["lines"] if not ln.get("plan"))


# ---------------------------------------------------------------- stage twin
def test_stage_twin(tmp_path):
    import fs_stage
    r = fs_stage.stage_twin(str(HERE / "configs" / "fs-reinforce-from-grpo50.yaml"), tmp_path, str(HERE / "fs_offline_grpo.py"))
    assert r["ok"], r


def test_modal_file_imports_without_modal():
    import modal_preflight_train as M
    assert M.FS_LAUNCH_APPROVED is True and set(M.ARMS) == {"base", "grpo50", "combined", "combined50", "fix50", "ansstop50", "grpo_r2", "grpo_a2"}
    m = M.mounted_files(); assert "/code/fs_offline_grpo.py" in m.values() and "/code/configs/fs-reinforce-from-grpo50.yaml" in m.values()
    with pytest.raises(AssertionError, match="frozen"):
        M.gpu_stage_body(0.0, "base", "x", 1)          # a wrong dataset sha/rows is refused before anything runs
    assert M.EXPECT["groups"][1] == 357 and M.EXPECT["combined"][1] == 560 and (M.T_FN + 100) * 0.001414 <= 1.53 and (M.T_FN_C + 100) * 0.001414 <= 1.40


def test_grpo_r2_arm_wiring():
    import modal_preflight_train as M
    assert M.dkey("grpo_r2") == "r2" and M.dkey("ansstop50") == "fix_b" and M.dkey("grpo50") == "groups"
    assert M.EXPECT["r2"] == ("be39c6c93b9ae2cf50fcf3397c2311b0d6812784e9f0a373a30d5e9bcf0615e1", 471)
    assert M.DATA_LOCAL["r2"] == HERE / "data" / "r2_groups.jsonl" and M.DATA_IMG["r2"] == "/workspace/fs_data/r2_groups.jsonl"
    assert "grpo_r2" in M.INIT_ARMS and M.ARMS["grpo_r2"] == "fs-grpo-r2-from-ckpt50.yaml"
    assert M.mounted_files()[str(HERE / "data" / "r2_groups.jsonl")] == "/workspace/fs_data/r2_groups.jsonl"
    with pytest.raises(AssertionError, match="frozen"):
        M.gpu_stage_body(0.0, "grpo_r2", M.EXPECT["groups"][0], 471)     # another dataset's sha is refused for this arm


def test_grpo_r2_dataset_matches_expect():
    import hashlib
    import modal_preflight_train as M
    p = M.DATA_LOCAL["r2"]; raw = p.read_bytes()
    assert (hashlib.sha256(raw).hexdigest(), raw.count(b"\n")) == M.EXPECT["r2"]
    rows = F.read_jsonl(p)
    assert len(rows) == 471 and all(isinstance(r["prompt"], str) and len(r["completions"]) == len(r["rewards"]) for r in rows)
    assert F.check_seeds(r["meta"]["seed"] for r in rows) == 471


def test_grpo_r2_config(tmp_path):
    import yaml
    import modal_preflight_train as M
    cfg_p = HERE / "configs" / M.ARMS["grpo_r2"]
    c = yaml.safe_load(cfg_p.read_text())
    assert c["init_adapter"] == M.GRPO50_ADAPTER and c["output_dir"] == "checkpoints/interp-pivot-fs-grpo_r2-lora"
    assert (c["policy_gradient_formulation"], c["max_prompt_length"]) == M.CFG_OBJECTIVE["grpo_r2"]
    clean, popped = W.strip_config(cfg_p, tmp_path)
    assert popped == {"init_adapter": M.GRPO50_ADAPTER} and "init_adapter" not in clean.read_text()
    try:
        _halo()
    except pytest.skip.Exception:
        return
    (sa, cfg, mc, pa), popped = W.parse_config(cfg_p)
    assert popped["init_adapter"] == M.GRPO50_ADAPTER and mc.lora_r == 16 and mc.lora_alpha == 32
    assert (cfg.policy_gradient_formulation, cfg.max_prompt_length) == M.CFG_OBJECTIVE["grpo_r2"]


def test_grpo_r2_tiny_runner_and_launch_deadline():
    import ast
    src = (HERE / "run_tiny_fs_grpo.py").read_text()
    assert src.count('"ansstop50", "grpo_r2")') == 3 and '"grpo_r2": "fs-grpo-r2-from-ckpt50.yaml"' in src   # 2 INIT tuples + argparse choices
    tree = ast.parse((HERE / "modal_preflight_train.py").read_text())
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    import modal_preflight_train as M
    want = next(n.value for n in ast.walk(main) if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "want" for t in n.targets))
    deadline = eval(compile(ast.Expression(want), "main.want", "eval"), {"DL": M.DL, "DL_C": M.DL_C, "key": M.dkey("grpo_r2")})
    assert deadline == 968 and (M.T_FN, M.DL) == (980, 968)


def test_screen_gate_one_sided_and_selftest():
    import screen_gate as SG
    assert SG.one_sided_exact(0, 5) == 1 / 32 and SG.one_sided_exact(3, 3) == 42 / 64 and SG.one_sided_exact(0, 0) == 1.0
    assert abs(SG.one_sided_exact(7, 18) - 0.021643) < 1e-5 and SG.CWF_THRESHOLD == 0.76
    if (F.PIVOT / "screen100/out/records.json").is_file() and Path("/workspace/halo-staging/ladder").is_dir():
        assert SG.main(["--selftest"]) == 0

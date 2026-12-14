"""l3_passes.py: the seed shift, its refusals, its dry run, and an end-to-end run of l3_eval.real_run with a fake model."""
import contextlib
import json
import subprocess
import sys
import types

import l3_eval
import l3_passes
import pytest
import vendor_path
from conftest import HF_JOBS

WRAPPER = [sys.executable, str(HF_JOBS / "l3_passes.py")]
SCREEN_RECORDS = json.loads(l3_eval.DEFAULT_RECORDS.read_text())


@pytest.mark.parametrize("first_pass", [0, 1, 2])
def test_shift_equals_l3_eval_seed_of_the_actual_pass(first_pass):
    patched = l3_passes.shifted_seed_fn(first_pass)
    for k in range(3):
        for c in range(3):
            assert patched(k, c) == l3_eval.sampling_seed(k + first_pass, c)
    assert [patched(0, c) for c in range(3)] == [100 + c + 1000 * first_pass for c in range(3)]
    l3_passes.check_shift(patched, first_pass)


def test_first_pass_0_is_the_judges_seeds():
    patched = l3_passes.shifted_seed_fn(0)
    judges = [[l3_eval.sampling_seed(k, c) for c in range(3)] for k in range(3)]       # what `l3_eval.py --seeds 3` uses
    assert [[patched(k, c) for c in range(3)] for k in range(3)] == judges == [[100, 101, 102], [1100, 1101, 1102], [2100, 2101, 2102]]


def test_prereg_seeds_for_passes_1_and_2():
    assert [l3_passes.shifted_seed_fn(1)(0, c) for c in range(3)] == [1100, 1101, 1102]
    assert [l3_passes.shifted_seed_fn(2)(0, c) for c in range(3)] == [2100, 2101, 2102]


def test_seed_shift_installs_and_always_restores():
    orig = l3_eval.sampling_seed
    with pytest.raises(RuntimeError, match="boom"):
        with l3_passes.seed_shift(2):
            assert l3_eval.sampling_seed(0, 1) == 2101
            raise RuntimeError("boom")
    assert l3_eval.sampling_seed is orig and l3_eval.sampling_seed(0, 1) == 101


def test_check_shift_catches_a_wrong_function():
    with pytest.raises(RuntimeError, match="seed shift broken"):
        l3_passes.check_shift(lambda k, c: 100 + c + 1000 * k, 1)


def test_negative_first_pass_refused():
    with pytest.raises(ValueError):
        l3_passes.shifted_seed_fn(-1)
    r = subprocess.run(WRAPPER + ["--adapter", "x", "--first-pass", "-1", "--dry-run"], capture_output=True, text=True)
    assert r.returncode != 0 and "--first-pass must be >= 0" in r.stderr


def test_placeholder_and_configless_adapter_refused(tmp_path):
    r = subprocess.run(WRAPPER + ["--adapter", l3_eval.PLACEHOLDER_ADAPTER, "--first-pass", "1", "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode != 0 and "placeholder" in r.stderr
    (tmp_path / "ad").mkdir()
    r = subprocess.run(WRAPPER + ["--adapter", str(tmp_path / "ad"), "--first-pass", "1", "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode != 0 and "no adapter_config.json" in r.stderr
    assert not (tmp_path / "WRAPPER_META.json").exists()        # refused before anything ran


def test_dry_run_prints_shifted_seeds_and_passes(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    r = subprocess.run(WRAPPER + ["--adapter", str(tmp_path), "--first-pass", "1", "--dry-run"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "local pass 0 -> actual pass 1: sampling seeds [1100, 1101, 1102]" in r.stdout
    assert "DRYRUN_OK" in r.stdout and r.stdout.strip().splitlines()[-1] == "WRAPPER_DRYRUN_OK"


class _FakeModel:
    def __init__(self):
        self.disabled = False

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False


class _FakeGenerate:
    """Returns the committed screen record of each (arm, item), so the scorer sees real outputs; logs every call's seed and arm."""

    def __init__(self, items):
        self.model = _FakeModel()
        self.by_prompt = {it["prompt"]: it["id"] for it in items}
        self.calls = []

    def render(self, prompt, kw):
        return prompt

    def __call__(self, prompts, seed, sp):
        arm = "base" if self.model.disabled else "adapter"
        self.calls.append((seed, arm, len(prompts)))
        out = []
        for p in prompts:
            r = SCREEN_RECORDS[arm][self.by_prompt[p]]
            out.append((r["text"], r["n_tokens"], r["finished"]))
        return out


def _fake_lengths(items):
    """Token lengths that reproduce the screen's chunk plan 34/34/32 with max lengths 1785/1788/1794."""
    lens = {}
    for i, it in enumerate(items):
        if i < 33:
            n = 1700 + i
        elif i == 33:
            n = 1785
        elif i < 67:
            n = 1786
        elif i == 67:
            n = 1788
        elif i < 99:
            n = 1789
        else:
            n = 1794
        lens[it["prompt"]] = n
    return lens


def test_wrapper_end_to_end_with_fake_generate(tmp_path, monkeypatch):
    mods = vendor_path.load()
    items = l3_eval.build_items(mods)
    assert len({it["prompt"] for it in items}) == 100
    gen = _FakeGenerate(items)
    lens = _fake_lengths(items)

    def tok(text, add_special_tokens=False):
        return {"input_ids": [0] * lens[text]}

    monkeypatch.setattr(mods["run_eval"], "load_generate", lambda base, adapter, sp, attn: (gen, tok))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=lambda *a, **k: "/fake/base"))
    monkeypatch.setenv("CODE_SHA", "abc1234")
    ad = tmp_path / "ad"
    ad.mkdir()
    (ad / "adapter_config.json").write_text("{}")
    out = tmp_path / "out"
    rc = l3_passes.main(["--adapter", str(ad), "--first-pass", "2", "--out", str(out)])
    assert rc == 0
    assert l3_eval.sampling_seed is l3_passes.ORIG_SAMPLING_SEED
    assert (out / "pass0" / "scored.json").is_file() and (out / "summary.json").is_file() and not (out / "pass1").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["per_pass"]) == 1
    assert summary["protocol"]["sampling_seeds"] == {"pass0": [2100, 2101, 2102]}
    scored = json.loads((out / "pass0" / "scored.json").read_text())
    assert l3_eval.arm_counts(scored) == l3_eval.SCREEN_EXPECT          # the screen's own outputs score 46/35 vs 29/24
    log = json.loads((out / "log.json").read_text())
    assert [(e["seed"], e["arm"]) for e in log["chunks"]] == [(2100, "adapter"), (2100, "base"), (2101, "adapter"), (2101, "base"),
                                                              (2102, "adapter"), (2102, "base")]
    assert [c[:2] for c in gen.calls] == [(e["seed"], e["arm"]) for e in log["chunks"]]
    meta = json.loads((out / "WRAPPER_META.json").read_text())
    assert meta["pass_map"] == [{"local_pass": 0, "actual_pass": 2, "local_dir": "pass0", "sampling_seeds": [2100, 2101, 2102]}]
    assert meta["code_sha"] == "abc1234" and meta["exit_code"] == 0
    assert meta["l3_eval_sha256"] == l3_passes.sha256(l3_eval.__file__) and meta["wrapper_sha256"] == l3_passes.sha256(l3_passes.__file__)

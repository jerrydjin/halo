"""CPU tests for the L3@2048 eval entrypoint. Run: python3 -m pytest competition/l3_eval/test_l3_eval.py (or run this file directly)."""
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import l3_eval  # noqa: E402
import vendor_path  # noqa: E402

MODS = vendor_path.load()
ITEMS = l3_eval.build_items(MODS)
CLI = [sys.executable, str(HERE / "l3_eval.py")]
RECORDS = json.loads(l3_eval.DEFAULT_RECORDS.read_text())


def _cli(*args):
    return subprocess.run(CLI + list(args), capture_output=True, text=True, timeout=600)


def test_dry_run_passes():
    r = _cli("--adapter", l3_eval.PLACEHOLDER_ADAPTER, "--seeds", "3", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().splitlines()[-1] == "DRYRUN_OK"
    assert "FAIL" not in r.stdout


def test_dry_run_fails_on_altered_records():
    rec = json.loads(json.dumps(RECORDS))
    rid = next(i for i, x in rec["base"].items() if x["finished"])
    rec["base"][rid]["finished"] = False
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "records.json"
        p.write_text(json.dumps(rec))
        r = _cli("--adapter", l3_eval.PLACEHOLDER_ADAPTER, "--dry-run", "--records", str(p))
    assert r.returncode == 1
    assert r.stdout.strip().splitlines()[-1] == "DRYRUN_FAIL"


def test_vendored_shas_equal_pins():
    rows = {name: sha for name, sha, _ in l3_eval.verify_vendor()}
    pins = json.loads((l3_eval.REPO / "competition/ckpt50/pins.json").read_text())["screen100"]
    for dep in pins["frozen_scorer_deps_not_in_this_git_repo"]:
        assert rows[Path(dep["path"]).name] == dep["sha256"], dep["path"]
    assert rows["pivot_stage_screen.py"] == pins["stage_sha256"]
    assert rows["pivot_stage_eval.py"] == pins["eval_stage_sha256"]
    assert rows["analyze_screen.py"] == pins["analyzer_sha256"]
    assert rows["screen_seeds.json"] == pins["seeds_file_sha256"]


def test_frozen_modules_come_from_the_repo():
    for name, m in MODS.items():
        assert not m.__file__.startswith(vendor_path.STAGING_PREFIX), name
    assert not any(str(p).startswith(vendor_path.STAGING_PREFIX) for p in sys.path)


def test_committed_records_score_46_35_vs_29_24():
    scored = l3_eval.score_records(MODS, ITEMS, RECORDS)
    assert l3_eval.arm_counts(scored) == {"adapter": {"finished": 46, "success": 35}, "base": {"finished": 29, "success": 24}}
    assert scored["paired_success"]["mcnemar_exact_p_two_sided"] == 0.043285


def test_pooled_counts_every_pass():
    one = l3_eval.score_records(MODS, ITEMS, RECORDS)
    s = l3_eval.pooled(MODS, ITEMS, [RECORDS, RECORDS])
    assert s["n"] == 200
    assert (s["arms"]["adapter"]["success"], s["arms"]["base"]["success"]) == (70, 48)
    for key in ("paired_finish", "paired_success"):
        for cell in ("both", "adapter_only_c", "base_only_b", "neither"):
            assert s[key][cell] == 2 * one[key][cell], (key, cell)


def test_seed_mapping():
    assert [l3_eval.sampling_seed(0, c) for c in range(3)] == [100, 101, 102]
    assert [l3_eval.sampling_seed(1, c) for c in range(3)] == [1100, 1101, 1102]
    assert [l3_eval.sampling_seed(2, c) for c in range(3)] == [2100, 2101, 2102]
    seeds = {l3_eval.sampling_seed(k, c) for k in range(3) for c in range(3)}
    assert len(seeds) == 9


def test_refuses_placeholder_adapter_in_real_mode():
    r = _cli("--adapter", l3_eval.PLACEHOLDER_ADAPTER)
    assert r.returncode != 0
    assert "placeholder" in r.stderr


def test_refuses_missing_adapter_in_real_mode():
    with tempfile.TemporaryDirectory() as td:
        empty = os.path.join(td, "adapter")
        os.makedirs(empty)
        r = _cli("--adapter", empty)
        assert r.returncode != 0 and "no adapter_config.json" in r.stderr
        r = _cli("--adapter", os.path.join(td, "does", "not", "exist"))
        assert r.returncode != 0 and "neither a local dir nor a Hub id" in r.stderr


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
    """Deterministic in (prompt, seed, arm); records every call."""

    def __init__(self):
        self.model = _FakeModel()
        self.calls = []

    def render(self, prompt, kw):
        return prompt

    def __call__(self, prompts, seed, sp):
        sp = {k: v for k, v in sp.items() if k != "max_time"}
        arm = "base" if self.model.disabled else "adapter"
        self.calls.append((tuple(prompts), seed, json.dumps(sp, sort_keys=True), arm))
        return [(f"{arm}:{seed}:{len(p)}", 100 + seed % 7, (seed + len(p)) % 2 == 0) for p in prompts]


def _tok(s, add_special_tokens=False):
    return {"input_ids": list(range(len(s) // 4))}


def test_pass0_matches_the_screen_harness():
    """Pass 0 of run_passes makes the same generate calls, in the same order and arms, and writes the same records as the vendored
    run_screen with the same fake model."""
    screen_gen, ours_gen = _FakeGenerate(), _FakeGenerate()

    class Vol:
        def commit(self):
            pass

    with tempfile.TemporaryDirectory() as td:
        ad = os.path.join(td, "ad")
        os.makedirs(ad)
        Path(ad, "adapter_config.json").write_text("{}")
        res = MODS["pivot_stage_screen"].run_screen(time.time(), 10**6, 10**6, Vol(), items=ITEMS, adapter=ad, out_root=td,
                                                     loader=lambda a: (screen_gen, _tok), log=lambda *a, **k: None)
        screen_rec = json.loads((Path(td) / "screen100" / "records.json").read_text())
    assert res["done"] and [p["n"] for p in res["plan"]] == l3_eval.PLAN_SIZES
    lens = [len(_tok(it["prompt"])["input_ids"]) for it in ITEMS]
    plan = l3_eval.chunk_plan(MODS, lens)
    passes = l3_eval.run_passes(ours_gen, ITEMS, plan, 1, MODS["pivot_stage_eval"].CAP, lambda *a: None)
    assert ours_gen.calls == screen_gen.calls
    ours = {arm: {i: {k: r[k] for k in ("id", "text", "n_tokens", "finished")} for i, r in passes[0][arm].items()} for arm in l3_eval.ARMS}
    assert ours == screen_rec


def test_later_passes_only_change_the_seed():
    gen = _FakeGenerate()
    lens = [len(it["prompt"]) // 4 for it in ITEMS]
    plan = l3_eval.chunk_plan(MODS, lens)
    l3_eval.run_passes(gen, ITEMS, plan, 3, 2048, lambda *a: None)
    assert len(gen.calls) == 3 * 3 * 2
    per_pass = [gen.calls[i * 6:(i + 1) * 6] for i in range(3)]
    for k, calls in enumerate(per_pass):
        assert [c[1] for c in calls] == [l3_eval.sampling_seed(k, c) for c in (0, 0, 1, 1, 2, 2)]
        assert [c[3] for c in calls] == ["adapter", "base"] * 3
        assert [(c[0], c[2]) for c in calls] == [(c[0], c[2]) for c in per_pass[0]]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as e:  # report every test, then fail the run
            failed += 1
            print("FAIL", name, type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

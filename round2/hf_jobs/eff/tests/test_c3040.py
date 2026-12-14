"""ckpt-40 evaluation: statistics, target-job guards, adapter pins in the entries, launcher presets, ship decision (CPU, no model)."""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EFF = HERE.parent; HFJ = EFF.parent; REPO = EFF.parents[2]
sys.path[:0] = [str(EFF), str(HFJ), str(HFJ / "ckpt3040"), str(REPO / "round2/pivot"), str(REPO / "round2/pivot/grpo_r2"), str(REPO / "round2/pivot/modal")]
import eff_c3040_stats as S  # noqa: E402
import eff_launch as L  # noqa: E402


def rows(oks, toks):
    return [{"id": f"i{k}", "ok": bool(o), "n_tokens": t} for k, (o, t) in enumerate(zip(oks, toks))]


def test_mcnemar_exact_known_values():
    assert S.mcnemar_exact(8, 2) == 0.109375 and S.mcnemar_exact(0, 0) == 1.0 and S.mcnemar_exact(5, 5) == 1.0


def test_paired_counts_and_rule():
    a = rows([1, 1, 1, 0, 0, 0, 1, 0], [100] * 8); b = rows([1, 0, 0, 0, 0, 0, 1, 1], [200] * 8)
    p = S.paired(a, b, n_boot=200)
    assert p["table"] == {"both": 2, "cand_only": 2, "ref_only": 1, "neither": 3} and p["success_diff_pp"] == 12.5
    assert p["tokens_per_solved_ratio"] == round((800 / 4) / (1600 / 3), 4) and p["mean_tokens_ratio"] == 0.5 and p["not_significantly_worse"] is True


def test_not_significantly_worse_is_false_only_when_worse_and_significant():
    n = 40; ref = rows([1] * n, [100] * n); worse = rows([1] * 28 + [0] * 12, [100] * n)
    assert S.paired(worse, ref, 50)["not_significantly_worse"] is False
    slight = rows([1] * 37 + [0] * 3, [100] * n)
    assert S.paired(slight, ref, 50)["not_significantly_worse"] is True
    assert S.paired(ref, worse, 50)["not_significantly_worse"] is True


def test_analyze_pairs_and_base_optional():
    arms = {"ckpt50": rows([1, 0, 1, 0], [100] * 4), "ckpt40": rows([1, 1, 1, 0], [90] * 4)}
    r = S.analyze(arms, n_boot=100)
    assert list(r["pairs"]) == ["ckpt40_vs_ckpt50"] and r["target_rule"]["target_ok"] is True
    arms["base"] = rows([0, 0, 1, 0], [120] * 4)
    assert set(S.analyze(arms, n_boot=100)["pairs"]) == {"ckpt40_vs_ckpt50", "ckpt50_vs_base", "ckpt40_vs_base"}


def test_target_job_refuses_used_seed_blocks_and_bad_arms(tmp_path):
    import eff_target_job as J
    assert J.main(["--out", str(tmp_path), "--seeds", "420000-420299", "--timeout-s", "100"]) == 3
    assert J.main(["--out", str(tmp_path), "--seeds", "430010-430040", "--timeout-s", "100"]) == 3
    assert J.main(["--out", str(tmp_path), "--arms", "ckpt40,ckpt50", "--timeout-s", "100"]) == 2
    assert J.main(["--out", str(tmp_path), "--arms", "ckpt50,base", "--timeout-s", "100"]) == 2
    assert J.parse_seeds("440000-440299")[0] == 440000 and len(J.parse_seeds("440000-440299")) == 300 and not set(J.parse_seeds(J.DEFAULT_SEEDS)) & J.FORBIDDEN


def sh(cmd, env):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env)


def test_adapter_pins_accept_the_right_files_and_refuse_wrong_ones(tmp_path):
    root = tmp_path / "bucket"; sel = EFF / "adapter_select.sh"; env = {"EFF_BUCKET_ROOT": str(root), "PATH": "/usr/bin:/bin"}
    for name in ("ckpt50", "ckpt40"):
        d = root / "adapter" / name; d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("x"); (d / "adapter_model.safetensors").write_text("y")
    r = sh(f"source {sel}; eff_verify_adapter ckpt40", env)
    assert r.returncode != 0
    r = sh(f"source {sel}; eff_verify_adapter ckpt30", env)
    assert r.returncode != 0
    r = sh(f"source {sel}; eff_adapter_vars ckpt40; echo $ADAPTER $ADAPTER_MODEL_SHA", env)
    assert r.stdout.split() == [f"{root}/adapter/ckpt40", "cbba8c93e0d4c3d3d0c1592d1bef361057f6fa033432487a5e9e5320d52a19ea"]


def test_entries_use_the_selector():
    ge = (HFJ / "job_entry.sh").read_text(); ee = (EFF / "eff_job_entry.sh").read_text()
    assert "EFF_ADAPTER" in ge and "11c18727" not in ge
    assert "eff_verify_adapter ckpt50" in ee and "eff_verify_adapter ckpt40" in ee and "eff_target_job.py" in ee


def test_launcher_presets():
    for p in ("c40-general-a", "c40-general-b", "c40-target"):
        assert p in L.PRESETS


def test_decide_ship_rule():
    import pytest
    AG = pytest.importorskip('analyze_general', reason='analysis scripts live in round2/hf_jobs/ckpt3040, which is not in a job pack')
    cmp = lambda lo, diff=1.0, tasks=None: {"tasks": {t: {"diff_pp": d} for t, d in (tasks or {"mmlu": 1.0}).items()}, "macro": {"ci95_pp": [lo, lo + 2], "diff_pp": diff}}
    base_ok = cmp(-3.0, -2.0); good = cmp(0.5)
    assert AG.decide(base_ok, good, 0, {"target_ok": True})["ship"] == "ckpt40"
    assert AG.decide(base_ok, cmp(0.0), 0, {"target_ok": True})["ship"] == "ckpt50"                         # CI lower bound must be strictly above 0
    assert AG.decide(base_ok, good, 0, {"target_ok": False})["ship"] == "ckpt50"                            # target significantly worse
    assert AG.decide(base_ok, good, 3, {"target_ok": True})["ship"] == "ckpt50"                             # items missing
    assert AG.decide(base_ok, good, 0, None)["ship"] == "ckpt50 (target missing)"
    d = AG.decide(cmp(0, -1.0, {"tooluse": -10.0}), good, 0, {"target_ok": True})
    assert d["ship"] == "ckpt50" and d["flags"] == ["tooluse vs base -10.0 pp"]                             # flagged task versus base
    d = AG.decide(base_ok, cmp(0.5, 1.0, {"gsm8k": -11.0}), 0, {"target_ok": True})
    assert d["ship"] == "ckpt50" and d["flags"] == ["gsm8k vs ckpt50 -11.0 pp"]                             # flagged task versus ckpt-50
    assert AG.decide(cmp(0, -5.0), good, 0, {"target_ok": True})["flags"] == ["macro vs base -5.0 pp"]


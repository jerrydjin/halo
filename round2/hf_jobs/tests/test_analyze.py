"""analyze.py on fixtures built from the committed pass-0 scored file: every input shape, the claim rule, missing passes, the general table."""
import copy
import json

import analyze
import pytest
from conftest import REPO

PASS0 = REPO / "round2/pivot/screen100/out/SCREEN100_SCORED.json"
SCORED0 = json.loads(PASS0.read_text())


def scored(ad_succ, base_succ, ad_fin=50, base_fin=40):
    d = copy.deepcopy(SCORED0)
    d["arms"]["adapter"].update(success=ad_succ, finished=ad_fin)
    d["arms"]["base"].update(success=base_succ, finished=base_fin)
    d["paired_success"]["diff_adapter_minus_base_pp"] = float(ad_succ - base_succ)
    return d


def job_dir(tmp_path, name, d, first_pass, as_summary=False):
    """A job output dir as l3_passes leaves it: pass0/scored.json (local index), summary.json, WRAPPER_META.json."""
    out = tmp_path / name
    (out / "pass0").mkdir(parents=True)
    (out / "pass0" / "scored.json").write_text(json.dumps(d))
    s = {k: v for k, v in d.items() if k != "rows"}
    (out / "summary.json").write_text(json.dumps({"protocol": {}, "per_pass": [s], "pooled": s}))
    if as_summary:
        (out / "pass0" / "scored.json").unlink()
    (out / "WRAPPER_META.json").write_text(json.dumps({"first_pass": first_pass, "passes": 1}))
    return out


def test_pass0_from_the_committed_file():
    r = analyze.pass_row(analyze.load_pass(PASS0, 0))
    assert (r["adapter"]["success"], r["adapter"]["finished"], r["base"]["success"], r["base"]["finished"]) == (35, 46, 24, 29)
    assert r["diff_success"] == 11 and r["mcnemar_p"] == 0.043285


def test_every_input_shape_gives_the_same_row(tmp_path):
    d = scored(30, 25)
    a = job_dir(tmp_path, "a", d, 1)
    b = job_dir(tmp_path, "b", d, 1, as_summary=True)
    rows = [analyze.pass_row(analyze.load_pass(p, 1)) for p in (a, a / "pass0" / "scored.json", a / "summary.json", b)]
    assert all(r == rows[0] for r in rows) and rows[0]["diff_success"] == 5


def test_wrapper_meta_mismatch_and_multi_pass_summary_refused(tmp_path):
    a = job_dir(tmp_path, "a", scored(30, 25), 1)
    with pytest.raises(ValueError, match="first_pass 1"):
        analyze.load_pass(a, 2)
    m = tmp_path / "multi"
    m.mkdir()
    s = {k: v for k, v in SCORED0.items() if k != "rows"}
    (m / "summary.json").write_text(json.dumps({"per_pass": [s, s]}))
    with pytest.raises(ValueError, match="2 passes"):
        analyze.load_pass(m / "summary.json", 1)


def rows_for(pairs):
    return {k: analyze.pass_row(scored(a, b)) for k, (a, b) in enumerate(pairs)}


def test_claim_holds_with_two_wins_and_positive_mean():
    l3 = analyze.l3_analysis(rows_for([(35, 24), (30, 31), (33, 25)]))
    assert l3["adapter_wins"] == 2 and l3["diff_of_means"] > 0 and l3["claim"] == analyze.CLAIM_HOLDS
    assert l3["adapter"]["success"] == {"mean": 32.667, "min": 30, "max": 35, "sd": 2.517, "values": [35, 30, 33]}


def test_claim_fails_with_one_win_even_if_mean_is_positive():
    l3 = analyze.l3_analysis(rows_for([(45, 24), (25, 26), (27, 28)]))
    assert l3["diff_of_means"] > 0 and l3["adapter_wins"] == 1 and l3["claim"] == analyze.CLAIM_NOT


def test_claim_fails_with_two_wins_and_negative_mean():
    l3 = analyze.l3_analysis(rows_for([(25, 24), (25, 24), (10, 30)]))
    assert l3["adapter_wins"] == 2 and l3["diff_of_means"] < 0 and l3["claim"] == analyze.CLAIM_NOT


def test_missing_pass_is_listed_not_scored():
    rows = rows_for([(35, 24), (30, 20)])
    rows[2] = None
    l3 = analyze.l3_analysis(rows)
    assert l3["passes_missing"] == [2] and l3["claim"].startswith("NOT EVALUABLE")
    assert l3["adapter"]["success"]["values"] == [35, 30]


def test_pooled_discordant_counts_add_up():
    rows = rows_for([(35, 24)] * 3)
    l3 = analyze.l3_analysis(rows)
    c = SCORED0["paired_success"]
    assert l3["pooled_discordant"]["adapter_only_c"] == 3 * c["adapter_only_c"] and l3["pooled_discordant"]["base_only_b"] == 3 * c["base_only_b"]
    assert l3["pooled_discordant"]["mcnemar_exact_p"] == round(analyze.mcnemar_exact(3 * c["base_only_b"], 3 * c["adapter_only_c"]), 6)


def test_cli_report_with_general_table(tmp_path):
    p1 = job_dir(tmp_path, "p1", scored(33, 22), 1)
    p2 = job_dir(tmp_path, "p2", scored(31, 26), 2)
    st = {"n": 48, "adapter": {"accuracy": 0.5, "finish_rate": 0.9}, "base": {"accuracy": 0.7, "finish_rate": 0.95}, "diff_pp": -20.0,
          "ci95_pp": [-35.0, -4.0], "mcnemar_p": 0.02, "flagged": True, "clear_drop": True, "n_missing": 0}
    ok = dict(st, diff_pp=0.0, ci95_pp=[-10.0, 10.0], flagged=False, clear_drop=False)
    general = {"tasks": {"ifeval": ok, "gsm8k": st, "mmlu": ok, "tooluse": ok},
               "macro": {"adapter_accuracy": 0.5, "base_accuracy": 0.55, "diff_pp": -5.0, "ci95_pp": [-9.0, -1.0], "flagged": True},
               "flags": {"flagged_tasks": ["gsm8k"], "clear_drop_tasks": ["gsm8k"], "macro_flagged": True}, "rule": "r"}
    gpath = tmp_path / "summary.json"
    gpath.write_text(json.dumps(general))
    out = tmp_path / "report.md"
    assert analyze.main(["--l3-pass0", str(PASS0), "--l3-pass1", str(p1), "--l3-pass2", str(p2), "--general", str(gpath), "--out", str(out)]) == 0
    text = out.read_text()
    assert "| 0 | 35/100 | 46/100 | 24/100 | 29/100 | +11 |" in text and "| 1 | 33/100 |" in text and "| 2 | 31/100 |" in text
    assert f"**{analyze.CLAIM_HOLDS}**" in text
    assert "| gsm8k | 48 | 0.500 | 0.700 | -20.0 | [-35.0, -4.0] | 0.02 | 0.90 | 0.95 | CLEAR DROP |" in text
    assert "| macro |" in text and "FLAGGED |" in text and "No regression detected" not in text

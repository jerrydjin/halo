"""Scorer: gold claims succeed, every kind of corruption scores 0 (bucket != success), tolerance edges, function-syntax variants."""
import copy
import pytest

from toy import make_target
from scorer import score, actual_effect, compile_fn, truth_table, aggregate

HELDOUT = list(range(20000, 20030))
TRAIN = list(range(100000, 100020))


def gold_claim(t, gt, **over):
    k = int(gt["output"][1]); eff = actual_effect(t, gt["components"], k)
    c = {"output": gt["output"], "components": ", ".join(gt["components"]), "function": gt["function"], "ablation_effect": f"{eff:.2f}",
         "components_list": list(gt["components"]), "effect": round(eff, 2)}
    c.update(over)
    return c


def rec(claim):
    return {"final": {"claim": claim, "left_thinking": True}}


@pytest.mark.parametrize("seed", HELDOUT + TRAIN)
def test_gold_claim_scores_success(seed):
    t, gt = make_target(seed)
    row = score(t, gt, rec(gold_claim(t, gt)))
    assert row["bucket"] == "success" and row["comps_ok"] and row["fn_ok"] and row["reproduced"] and not row["distractor"]
    assert row["actual_effect"] >= 0.5      # the planted path has a real causal drop on every target


@pytest.mark.parametrize("seed", HELDOUT)
def test_corruptions_score_zero(seed):
    t, gt = make_target(seed); g = gold_claim(t, gt)
    n, m = gt["components"]; dn, dm = gt["distractor"]
    other_l1 = next(f"L1.{i}" for i in range(8) if f"L1.{i}" not in (n, dn))
    other_l2 = next(f"L2.{i}" for i in range(8) if f"L2.{i}" not in (m, dm))
    swap = lambda cs: dict(g, components=", ".join(cs), components_list=sorted(cs))
    alt_gate = {"AND": "OR", "OR": "AND", "AND_NOT": "AND"}[gt["gate"]]
    a, b = gt["features"]
    cases = {
        "distractor_L1_for_true_L1": (swap([dn if n.startswith("L1") else n, m]), "distractor"),
        "distractor_relay": (swap([n, dm]), "distractor"),
        "both_distractors": (swap([dn, dm]), "distractor"),
        "random_L1": (swap([other_l1, m]), "wrong_circuit"),
        "random_L2": (swap([n, other_l2]), "wrong_circuit"),
        "only_one_true_component": (swap([n]), "wrong_circuit"),
        "extra_component": (swap([n, m, other_l1]), "wrong_circuit"),
        "no_components": (swap([]), "wrong_circuit"),
        "wrong_gate": (dict(g, function=f"f{a} {alt_gate} f{b}"), "wrong_circuit"),
        "wrong_features": (dict(g, function=gt["function"].replace(f"f{a}", "f_"), ), "wrong_circuit"),
        "unparseable_function": (dict(g, function="the circuit detects a and b"), "wrong_circuit"),
        "empty_function": (dict(g, function=""), "wrong_circuit"),
    }
    for name, (claim, want) in cases.items():
        row = score(t, gt, rec(claim))
        assert row["bucket"] == want, (name, row["bucket"])
        assert row["bucket"] != "success"


@pytest.mark.parametrize("seed", HELDOUT[:10])
def test_effect_number_must_reproduce(seed):
    t, gt = make_target(seed); g = gold_claim(t, gt); act = actual_effect(t, gt["components"], int(gt["output"][1]))
    tol = max(0.25 * abs(act), 0.3)
    inside = score(t, gt, rec(dict(g, effect=act + 0.95 * tol)))["bucket"]
    outside = score(t, gt, rec(dict(g, effect=act + 1.1 * tol)))["bucket"]
    assert inside == "success" and outside == "not_reproduced"
    assert score(t, gt, rec(dict(g, effect=None)))["bucket"] == "not_reproduced"      # no number given
    assert score(t, gt, rec(dict(g, effect=-act)))["bucket"] == "not_reproduced"      # wrong sign


@pytest.mark.parametrize("final", [None, {}, {"claim": None}, {"claim": None, "left_thinking": False}])
def test_no_claim_is_truncated(final):
    t, gt = make_target(20000)
    row = score(t, gt, {"final": final})
    assert row["bucket"] == "truncated"
    assert row["trunc_kind"] == ("no_claim" if (final or {}).get("left_thinking") else "never_left_thinking")
    assert score(t, gt, {})["bucket"] == "truncated"


def test_function_syntaxes_are_truth_table_equivalent():
    t, gt = make_target(20001)
    a, b = gt["features"]; g = gt["gate"]
    variants = {"AND": [f"f{a} AND f{b}", f"f{b} AND f{a}", f"f{a} && f{b}", f"(f{a} ∧ f{b})", f"f{a} and f{b}."],
                "OR": [f"f{a} OR f{b}", f"f{b} | f{a}", f"f{a} ∨ f{b}"],
                "AND_NOT": [f"f{a} AND NOT f{b}", f"f{a} && !f{b}", f"NOT f{b} AND f{a}", f"f{a} & ~f{b}"]}[g]
    for v in variants:
        assert truth_table(compile_fn(v)) == truth_table(compile_fn(gt["function"])), v


@pytest.mark.parametrize("bad", ["", None, "f9 AND f1", "__import__('os')", "f1 AND", "1 + 1", "f1 AND (f2", "open('x')", "f1; f2"])
def test_compile_fn_rejects_junk_and_never_evals_code(bad):
    assert compile_fn(bad) is None


def test_scorer_does_not_mutate_inputs_and_is_pure():
    t, gt = make_target(20002); c = rec(gold_claim(t, gt)); before = copy.deepcopy((t, gt, c))
    r1 = score(t, gt, c); r2 = score(t, gt, c)
    assert (t, gt, c) == before and r1 == r2


def test_aggregate_rate_and_verdict():
    rows = [{"bucket": "success"}] + [{"bucket": "wrong_circuit"}] * 2 + [{"bucket": "truncated", "trunc_kind": "no_claim"}]
    a = aggregate(rows)
    assert (a["n"], a["success"], a["rate"], a["verdict"]) == (4, 1, 0.25, "GO (headroom for training)")
    assert a["trunc_kinds"] == {"never_left_thinking": 0, "no_claim": 1}

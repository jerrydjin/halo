"""CPU tests of arm C Part 3 (armc/build_groups.py): the shaped reward on crafted claims, grouping of real loop.run branch records, the
all-equal drop and stats, the leak guard, and format equality with round-2 GRPO rows. No network, no torch."""
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPO / "competition" / "interp_env")]
from loop import run as run_loop  # noqa: E402
from scorer import actual_effect  # noqa: E402
from toy import make_target  # noqa: E402

from armc import build_groups as G  # noqa: E402
from armc import seeds as S  # noqa: E402

R2 = REPO / "round2" / "pivot" / "grpo_r2" / "out" / "groups"
SEED = S.stage_seeds(1)[0]
TARGET, GT = make_target(SEED)
K_OUT = int(GT["output"][1])
TRUE_EFF = actual_effect(TARGET, GT["components"], K_OUT)


def wrap(think, ans):
    return f"<|content_thinking|>{think}<|end_message|><|message_model|><|content_text|>{ans}<|end_message|><|content_model_end_sampling|>"


def claim(comps=None, fn=None, eff=None):
    comps = GT["components"] if comps is None else comps
    return wrap("think", f"CLAIM:\noutput: {GT['output']}\ncomponents: {', '.join(comps)}\nfunction: {fn or GT['function']}\n"
                          f"ablation_effect: {TRUE_EFF if eff is None else eff}")


WRONG_FN = "f0 OR f1" if GT["function"] != "f0 OR f1" else "f2 OR f3"
NOCLAIM = wrap("still looking", "I need more data.")


def episode(texts_by_round, finished_at=None):
    """One real loop.run episode (official 4 rounds / 24 calls) whose turn at round t is texts_by_round(t)."""
    def gen(msgs_list, max_new, metas):
        return [(texts_by_round(rnd), 100, finished_at is None or rnd != finished_at) for _, _, rnd in metas]
    return run_loop([TARGET], gen, caps=lambda r, n: 2048, log=lambda *_: None, rounds=4, limit=24)[0]


def trunk(texts_by_round, finished_at=None, complete=True):
    """A trunk record as rollout_stage.run_trunk writes it (rec["armc"] tag)."""
    rec = episode(texts_by_round, finished_at)
    rec["armc"] = {"tag": f"s1|trunk|{SEED}", "events": [], "complete": complete}
    return rec


def branch(r, j, text_r, later=NOCLAIM, complete=True, prefix_ok=True):
    """A branch record as rollout_stage.run_branch writes it: rec["armc"] carries trunk_seed / state_round / j / complete / prefix_ok."""
    rec = episode(lambda t: NOCLAIM if t < r else (text_r if t == r else later))
    rec["armc"] = {"tag": f"s1|branch|{SEED}|r{r}|j{j}", "events": [], "complete": complete, "trunk_tag": f"s1|trunk|{SEED}",
                   "trunk_seed": SEED, "state_round": r, "j": j, "prefix_ok": prefix_ok}
    return rec


# ---------------------------------------------------------------- reward
@pytest.mark.parametrize("text,want", [
    (claim(), Fraction(1)),
    (claim(fn=WRONG_FN), Fraction(2, 3)),
    (claim(fn=WRONG_FN, eff=99.0), Fraction(1, 3)),
    (claim(comps=GT["distractor"]), Fraction(1, 3)),          # fn right only: no distractor term, no extra penalty
    (claim(comps=GT["distractor"], fn=WRONG_FN), Fraction(0)),
    (NOCLAIM, Fraction(0)),
])
def test_reward_on_crafted_claims(text, want):
    rec = episode(lambda t: text)
    assert G.reward(TARGET, GT, rec)[0] == want


def test_reward_zero_for_truncated_and_missing_final():
    rec = episode(lambda t: claim(), finished_at=0)
    assert rec["final"]["claim"] is not None and G.reward(TARGET, GT, rec) == (0, "truncated")
    assert G.reward(TARGET, GT, {"seed": SEED, "final": None}) == (0, "no_final")
    bad = episode(lambda t: claim()); bad["final"]["claim"] = {"components": "L1.0"}      # no components_list: scorer cannot evaluate it
    assert G.reward(TARGET, GT, bad) == (0, "malformed")


# ---------------------------------------------------------------- groups
def _branch_set():
    recs = [branch(0, j, t) for j, t in enumerate([claim(), claim(fn=WRONG_FN), NOCLAIM, claim()])]          # mixed at r=0
    recs += [branch(1, j, NOCLAIM, later=claim(fn=WRONG_FN, eff=99.0)) for j in range(4)]                   # all 1/3 at r=1: dropped
    recs += [branch(2, j, claim()) for j in range(3)]                                                       # incomplete at r=2
    return recs


def test_build_groups_and_stats():
    rows, metas, st = G.build(_branch_set(), stage=1)
    assert len(rows) == 1 and metas[0]["r"] == 0 and metas[0]["seed"] == SEED
    assert rows[0]["rewards"] == [1.0, float(Fraction(2, 3)), 0.0, 1.0]
    assert rows[0]["prompt"] == [{"role": "user", "content": rows[0]["prompt"][0]["content"]}] and rows[0]["reasoning_effort"] == "minimal"
    assert rows[0]["completions"][1] == [{"role": "assistant", "content": claim(fn=WRONG_FN).split("<|content_text|>")[1].split("<|end_message|>")[0],
                                          "reasoning_content": "think"}]
    assert st["groups_complete"] == 2 and st["groups_mixed"] == 1 and st["mixed_fraction"] == 0.5 and not st["stop_stage"]
    assert st["groups_per_turn"] == {"0": {"groups": 1, "mixed": 1}, "1": {"groups": 1, "all_equal": 1}, "2": {"groups": 1, "incomplete": 1}}
    assert st["reward_hist_all"] == {"0": 1, "1/3": 4, "2/3": 1, "1": 2} and st["reward_hist_kept"] == {"0": 1, "1/3": 0, "2/3": 1, "1": 2}


def test_state_prefix_is_history_before_turn_r():
    recs = [branch(1, 0, claim()), branch(1, 1, NOCLAIM, later=claim()), branch(1, 2, NOCLAIM), branch(1, 3, NOCLAIM)]
    rows, metas, _ = G.build(recs, stage=1)
    p = rows[0]["prompt"]
    assert [m["role"] for m in p] == ["user", "assistant", "user"] and p[1]["content"] == "I need more data."
    # the reward is the rollout's end claim (round 2 here), the completion is the sampled turn r
    assert rows[0]["rewards"] == [1.0, 1.0, 0.0, 0.0] and rows[0]["completions"][1][0]["content"] == "I need more data."
    assert recs[1]["final"]["round"] == 2


def test_low_mixed_fraction_stops_stage():
    recs = [branch(0, j, claim()) for j in range(4)] + [branch(1, j, NOCLAIM, later=NOCLAIM) for j in range(4)]
    _, _, st = G.build(recs, stage=1)
    assert st["mixed_fraction"] == 0.0 and st["stop_stage"]


def test_unusable_groups_are_skipped_not_scored():
    """A server error / deadline (complete False) or a prefix that does not replay the trunk makes the whole group unusable."""
    for bad in (dict(complete=False), dict(prefix_ok=False)):
        recs = [branch(0, j, t) for j, t in enumerate([claim(), NOCLAIM, NOCLAIM, NOCLAIM])]
        recs[1] = branch(0, 1, NOCLAIM, **bad)
        rows, _, st = G.build(recs, stage=1)
        assert rows == [] and st["groups_per_turn"] == {"0": {"groups": 1, "unusable": 1}} and st["groups_complete"] == 0 and st["stop_stage"]


def test_branch_key_reads_rollout_stage_tag():
    rec = branch(2, 3, claim())
    assert G.branch_key(rec) == (SEED, 2, 3)
    rec["armc"]["trunk_seed"] = SEED + 1
    with pytest.raises(AssertionError, match="trunk seed"):
        G.branch_key(rec)
    with pytest.raises(KeyError):
        G.branch_key({"seed": SEED, "branch": {"r": 0, "j": 0}})      # the pre-glue tag is not read


def test_leak_guard_and_prefix_guard():
    rec = branch(0, 0, claim()); rec["seed"] = rec["armc"]["trunk_seed"] = 20000
    with pytest.raises(AssertionError, match="LEAK GUARD"):
        G.build([rec], stage=1)
    wrong_level = S.stage_seeds(3)[0]
    assert S.gate_of(wrong_level) != "OR"
    rec["seed"] = rec["armc"]["trunk_seed"] = wrong_level
    with pytest.raises(AssertionError, match="LEAK GUARD"):
        G.build([rec], stage=1)
    recs = [branch(1, j, claim()) for j in range(4)]
    recs[2]["msgs"][1] = {"role": "assistant", "content": "other"}
    with pytest.raises(AssertionError, match="disagree"):
        G.build(recs, stage=1)


def test_trunk_stats_c0_easy_switch():
    recs = [trunk(lambda t: claim())] + [trunk(lambda t: NOCLAIM) for _ in range(9)]
    ts = G.trunk_stats(recs + [trunk(lambda t: claim(), complete=False)], stage=1)
    assert ts["success"] == 1 and ts["n"] == 10 and ts["incomplete"] == 1 and ts["c0_easy_switch"] and ts["success_by_gate"] == {"OR": {"success": 1, "n": 10}}
    assert not G.trunk_stats(recs[:2], stage=1)["c0_easy_switch"]            # 1/2 >= 15%
    assert not G.trunk_stats(recs, stage=1, rounds=6, limit=36)["c0_easy_switch"]   # the switch happens once, at the official protocol


# ---------------------------------------------------------------- format
def test_renderer_reproduces_every_r2_row():
    t = G.load_template()
    raw = [json.loads(x) for x in open(R2 / "r2_groups_raw.jsonl")]
    pre = [json.loads(x) for x in open(R2 / "r2_groups.jsonl")]
    assert len(raw) == len(pre) > 400
    for a, b in zip(raw, pre, strict=True):
        rr = G.render_row(t, a)
        assert rr["prompt"] == b["prompt"] and rr["completions"] == b["completions"]


def test_prerendered_row_format_equals_r2_row():
    r2 = json.loads(open(R2 / "r2_groups.jsonl").readline())
    rows, metas, _ = G.build(_branch_set(), stage=1)
    pre = G.prerender(rows, metas, G.load_template())
    assert list(pre[0]) == list(r2) and list(pre[0]["meta"]) == list(r2["meta"])
    assert {k: type(v) for k, v in pre[0]["meta"].items()} == {k: type(v) for k, v in r2["meta"].items()}
    assert pre[0]["meta"]["source"] == "grpo" and isinstance(pre[0]["prompt"], str) and all(isinstance(c, str) for c in pre[0]["completions"])
    assert pre[0]["completions"][0].startswith("<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>CLAIM:")
    assert pre[0]["completions"][0].endswith("<|end_message|><|content_model_end_sampling|>")


def test_prompt_equals_eval_interp_render_at_effort_01():
    """eval_interp renders apply_chat_template(msgs, add_generation_prompt=True, reasoning_effort=0.1); the row prompt is the same string."""
    rows, metas, _ = G.build([branch(2, j, t) for j, t in enumerate([claim(), NOCLAIM, NOCLAIM, NOCLAIM])], stage=1)
    t = G.load_template()
    pre = G.prerender(rows, metas, t)
    assert pre[0]["prompt"] == G.render_chat(t, rows[0]["prompt"], add_generation_prompt=True, reasoning_effort=0.1)
    assert "Thinking effort level: 0.1<|end_message|>" in pre[0]["prompt"] and pre[0]["prompt"].count("<|message_model|>") == 2


def test_main_writes_outputs(tmp_path):
    root = tmp_path / "armc"                                   # rollout_stage.out_dir layout: <root>/s<stage>/{trunk,branch}
    (root / "s1" / "branch").mkdir(parents=True); (root / "s1" / "trunk").mkdir(parents=True)
    (root / "s1" / "branch" / "records.json").write_text(json.dumps(_branch_set()))
    (root / "s1" / "trunk" / "records.json").write_text(json.dumps([trunk(lambda t: claim())]))
    assert G.main(["--stage", "1", "--root", str(root)]) == 0
    out = root / "s1" / "groups"
    st = json.loads((out / "stats.json").read_text())
    assert st["rows"]["n"] == 1 and st["trunk"]["success"] == 1 and len(st["inputs"]) == 2
    assert len((out / "armc_groups.jsonl").read_text().splitlines()) == 1
    assert len((out / "armc_groups_raw.jsonl").read_text().splitlines()) == len((out / "armc_groups_meta.jsonl").read_text().splitlines()) == 1

"""$0 CPU tests for the GRPO prep: reward formula, dataset invariants (incl. the holdout-overlap assertion's result), config invariants, health verdict."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent
sys.path[:0] = [str(HERE)]
import grpo_reward as R, grpo_callbacks as C
import yaml

ROWS = [json.loads(l) for l in open(HERE / "data" / "grpo_offline_dataset.jsonl")]
META = [json.loads(l) for l in open(HERE / "data" / "grpo_dataset_meta.jsonl")]
CFG = yaml.safe_load((PIVOT / "configs" / "grpo-pivot-mini-lora.yaml").read_text())
SFT = yaml.safe_load((PIVOT / "configs" / "interp-pivot-mini-lora.yaml").read_text())


def test_reward_example_group():
    assert R.group_rewards([True, True, False, False], [900, 1500, 2048, 1200]) == [1.1, 1.0, 0.0, 0.0]


def test_reward_edges():
    assert R.group_rewards([True, False, False, False], [1000, 2048, 2048, 500]) == [1.05, 0, 0, 0]          # single accepted: neutral bonus
    assert R.group_rewards([True, True, False], [800, 800, 2048]) == [1.05, 1.05, 0]                       # tie: neutral
    assert R.group_rewards([False, False], [10, 20]) == [0, 0]
    r = R.group_rewards([True, True, True, False], [500, 1000, 1500, 2048]); assert r[0] == 1.1 and r[2] == 1.0 and r[3] == 0 and all(1.0 <= x <= 1.1 for x in r[:3])
    assert max(R.group_rewards([True] * 4, [1, 2, 3, 4])) <= 1.1 and R.LEN_BONUS_WEIGHT == 0.10


def test_dataset_invariants():
    assert len(ROWS) == len(META) == 311
    for r, m in zip(ROWS, META):
        assert set(r) == {"prompt", "completions", "rewards", "reasoning_effort"} and r["reasoning_effort"] == "minimal"
        assert 2 <= len(r["rewards"]) <= 4 and len(r["completions"]) == len(r["rewards"]) and min(r["rewards"]) == 0.0 and max(r["rewards"]) >= 1.0
        assert r["rewards"] == R.group_rewards(m["accepted"], m["n_tokens"])
        assert m["seed"] >= 300000 and not (20000 <= m["seed"] < 20100) and not (7700 <= m["seed"] < 7736)
        assert m["stratum"] in ("L3-full", "L3-mid", "L3-mini", "L1-full")
        for a, f, rw in zip(m["accepted"], m["finished"], r["rewards"]):
            assert (rw > 0) == a and (not a or f)                      # truncated/unfinished never rewarded
    assert len({m["seed"] for m in META}) == len(META)


def test_config_invariants():
    assert CFG["lora_r"] == 16 and CFG["lora_alpha"] == 32 and CFG["use_peft"] and CFG["lora_target_modules"] == SFT["lora_target_modules"]
    assert CFG["max_prompt_length"] >= 2048 and CFG["max_completion_length"] == 2048 and CFG["drop_degenerate_groups"] is True
    assert CFG["kl_beta"] == 0.0 and CFG["reasoning_effort_field"] == "reasoning_effort" and CFG["per_device_train_batch_size"] == 1
    assert CFG["eval_strategy"] == "no" and CFG["max_steps"] == 50 and CFG["save_steps"] == 10
    rep = json.load(open(HERE / "data" / "GRPO_DATASET_REPORT.json")); assert rep["prompt_tokens"]["max"] <= CFG["max_prompt_length"]


def test_health_verdict():
    good = {"logs": [{"loss": 0.1 - 0.001 * i} for i in range(30)], "step_times": [20] + [12] * 29, "peak_mem_gib": 70}
    assert C.grpo_health_verdict(good)["ok"]
    for bad, why in (({**good, "peak_mem_gib": 121}, "peak"), ({**good, "step_times": [20] + [37] * 29}, "s/step"), ({**good, "logs": good["logs"][:10]}, "only")):
        v = C.grpo_health_verdict(bad); assert not v["ok"] and any(why in x for x in v["reasons"])
    nan = {**good, "logs": [{"loss": float("nan")}] + good["logs"][1:]}; assert not C.grpo_health_verdict(nan)["ok"]
    flat_up = {**good, "logs": [{"loss": 0.01 * i} for i in range(30)]}; assert not C.grpo_health_verdict(flat_up)["ok"]       # no trend signal at all

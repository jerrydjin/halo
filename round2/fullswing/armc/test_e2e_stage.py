"""End-to-end CPU test of one arm C stage's glue: rollout_stage's trunk + branch (the real VllmGen, R.complete replaced by a scripted policy, no
vLLM, no network) on 3 stage-1 train seeds -> records.json in rollout_stage's layout -> build_groups.main -> pre-rendered rows that pass
modal_armc_train's row and prompt-length checks and fs_offline_grpo's pre-rendered dataset check; then levdev records -> step_up."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(REPO / "competition" / "interp_env"), str(REPO / "round2" / "pivot" / "forced_stop_train")]
import fs_common as F  # noqa: E402
import fs_offline_grpo as FS  # noqa: E402
import modal_armc_train as A  # noqa: E402
import rollout_stage as RS  # noqa: E402
import run_stage as RUN  # noqa: E402
from iprotocol import first_prompt  # noqa: E402
from scorer import actual_effect  # noqa: E402
from toy import make_target  # noqa: E402

from armc import build_groups as G  # noqa: E402
from armc import seeds as S  # noqa: E402
from armc import step_up as SU  # noqa: E402

SEEDS = S.stage_seeds(1)[:3]
LEVDEV = S.levdev_seeds(1)[:3]
ROUNDS, LIMIT = RS.OFFICIAL
EOS = RS.R.EOS_MARK


def _body(think, ans):
    """A model turn as vLLM returns it on an EOS stop: everything but the EOS marker (VllmGen appends it, as the HF path decodes it)."""
    return f"<|content_thinking|>{think}<|end_message|><|message_model|><|content_text|>{ans}<|end_message|>"


def _claim(seed, right_fn=True):
    target, gt = make_target(seed)
    k = int(gt["output"][1])
    fn = gt["function"] if right_fn else ("f0 OR f1" if gt["function"] != "f0 OR f1" else "f2 OR f3")
    return _body("decide", f"CLAIM:\noutput: {gt['output']}\ncomponents: {', '.join(gt['components'])}\nfunction: {fn}\n"
                           f"ablation_effect: {actual_effect(target, gt['components'], k)}")


class ScriptedPolicy:
    """Stands in for R.complete. The renderer stub encodes (seed, round) as the prompt ids; the request seed (a hash of the episode tag and
    round) picks the turn, so trunk and each branch sample j diverge deterministically. Round 0 always calls a tool."""

    def __init__(self, skill):
        self.skill, self.calls = skill, []

    def __call__(self, url, model, ids, seed, max_tokens, temperature, top_p=1.0, timeout=600):
        tseed, rnd = ids
        self.calls.append({"seed": tseed, "round": rnd, "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "model": model})
        if rnd == 0:
            text = _body("look", 'CALL run {"inputs": "all"}')
        else:
            pick = seed % 4
            text = (_claim(tseed) if pick < self.skill else _claim(tseed, right_fn=False) if pick == 3 else _body("hmm", "I need more data."))
        return {"text": text, "n_tokens": 50, "finish_reason": "stop", "finished": True}


class SeedRenderer:
    """renderer stub for VllmGen: ids = (seed of the episode, number of assistant turns so far)."""

    def __init__(self, seeds):
        self.by_prompt = {first_prompt(make_target(s)[0], LIMIT, ROUNDS): s for s in seeds}

    def ids(self, msgs):
        return [self.by_prompt[msgs[0]["content"]], sum(m["role"] == "assistant" for m in msgs)]


def _gen(monkeypatch, seeds, skill):
    pol = ScriptedPolicy(skill)
    monkeypatch.setattr(RS.R, "complete", pol)
    return RS.VllmGen("http://fake", SeedRenderer(seeds)), pol


@pytest.fixture
def stage_out(tmp_path, monkeypatch):
    """trunk + branch on SEEDS, written where rollout_body writes them (<out_root>/s1/{trunk,branch}/records.json)."""
    gen, pol = _gen(monkeypatch, SEEDS, skill=2)
    quiet = lambda *_: None  # noqa: E731
    trunk = RS.run_trunk(gen, SEEDS, ROUNDS, LIMIT, "s1", log=quiet)
    branch = RS.run_branch(gen, trunk, ROUNDS, LIMIT, "s1", log=quiet)
    for sub, recs in (("trunk", trunk), ("branch", branch)):
        RS._write(RS.out_dir(1, sub, tmp_path) / "records.json", recs)
    return tmp_path, trunk, branch, gen, pol


def test_rollout_records_carry_the_schema_build_groups_reads(stage_out):
    _, trunk, branch, gen, pol = stage_out
    assert all(r["armc"]["complete"] for r in trunk + branch) and all(r["armc"]["prefix_ok"] for r in branch)
    assert len(branch) == RS.K_BRANCH * sum(len(r["turns"]) for r in trunk)
    assert gen.stats["replayed_turns"] == sum(r["armc"]["state_round"] for r in branch) and gen.stats["eos_appended"] == gen.stats["requests"]
    assert all(t["text"].endswith(EOS) for r in trunk + branch for t in r["turns"])
    assert {(c["temperature"], c["top_p"], c["max_tokens"], c["model"]) for c in pol.calls} == {(RS.TEMPERATURE, RS.TOP_P, RS.MAX_TOKENS, RS.R.MERGED_NAME)}
    assert {G.branch_key(r)[0] for r in branch} == set(SEEDS)


def test_stage_records_to_train_rows(stage_out):
    root, _, branch, _, _ = stage_out
    assert G.main(["--stage", "1", "--root", str(root)]) in (0, 2)
    out = root / "s1" / "groups"
    st = json.loads((out / "stats.json").read_text())
    rows = A.read_rows(out / "armc_groups.jsonl")
    assert st["rows"]["n"] == len(rows) == st["groups_mixed"] > 0 and st["groups_complete"] == len(branch) // RS.K_BRANCH
    assert st["trunk"]["n"] == len(SEEDS) and st["trunk"]["incomplete"] == 0
    # modal_armc_train's checks, as train_body / preflight_train run them
    assert A.check_rows(rows) == len(rows) and A.max_steps_for(max(len(rows), A.GROUPS_PER_STEP)) >= 1
    max_prompt = int(yaml.safe_load(A.CONFIG_LOCAL.read_text())["max_prompt_length"])
    byte_tok = lambda text, add_special_tokens=False: {"input_ids": list(text.encode())}  # noqa: E731  bytes bound a byte-level BPE's tokens
    assert A.prompt_lengths(rows, byte_tok, max_prompt)["ok"]
    # fs_offline_grpo's pre-rendered format: the dataset check and the pass-through renderer
    assert FS.check_prerendered_dataset(out / "armc_groups.jsonl") == len(rows)
    for r in rows:
        assert F.is_prerendered_row(r) and F.passthrough_render_row(r) == r
        assert r["prompt"].startswith("<|message_") and r["prompt"].count("Thinking effort level: 0.1") == 1
        assert all(c.endswith(EOS) for c in r["completions"])
    # the raw rows' state prefix is the trunk history before the sampled turn, rendered with the generation prompt as eval_interp does
    raw = A.read_rows(out / "armc_groups_raw.jsonl")
    t = G.load_template()
    assert [G.render_chat(t, x["prompt"], add_generation_prompt=True, reasoning_effort=0.1) for x in raw] == [r["prompt"] for r in rows]
    assert st["rows"]["sha256"] == hashlib.sha256((out / "armc_groups.jsonl").read_bytes()).hexdigest()


def test_levdev_records_to_step_up(tmp_path, monkeypatch):
    quiet = lambda *_: None  # noqa: E731
    recs = {}
    for lab, skill in (("cur", 0), ("new", 3)):
        gen, _ = _gen(monkeypatch, LEVDEV, skill)
        recs[lab] = RS.run_trunk(gen, LEVDEV, ROUNDS, LIMIT, f"s1|levdev|{lab}", log=quiet)
    d = RS.out_dir(1, "levdev", tmp_path)
    RS._write(d / "records.json", recs)
    out = SU.evaluate(SU.load_levdev(d / "records.json"), LEVDEV)
    assert out["arms"]["cur"]["success"] == 0 and out["arms"]["new"]["success"] > 0 and out["step_up"]
    flipped = SU.evaluate({"cur": recs["new"], "new": recs["cur"]}, LEVDEV)
    assert not flipped["step_up"] and not flipped["items"]["1_success_up"]
    recs["new"][0]["armc"]["complete"] = False                          # a deadline-cut episode counts as a failure
    assert SU.evaluate(recs, LEVDEV)["arms"]["new"]["incomplete"] == 1
    with pytest.raises(AssertionError, match="LEAK GUARD"):
        SU.evaluate(recs, LEVDEV[1:])


def test_step_up_rule_edges():
    c = lambda s, f: {"success": s, "finish": f, "cwf": SU.Fraction(s, f) if f else SU.Fraction(0)}  # noqa: E731
    assert SU.step_up_rule(c(2, 20), c(3, 17))["step_up"]                       # finish 17 >= 20 - 3, CWF 3/17 >= 1/20
    assert not SU.step_up_rule(c(2, 20), c(3, 16))["items"]["3_finish_guard"]
    assert not SU.step_up_rule(c(2, 20), c(2, 20))["items"]["1_success_up"]
    assert SU.step_up_rule(c(0, 0), c(1, 1))["step_up"]


def test_run_stage_plan_names_real_entrypoints():
    """Every script and modal entrypoint the launch order names exists, with the arguments its local_entrypoint takes."""
    src = {p.name: p.read_text() for p in HERE.glob("*.py")}
    for stage in RUN.STAGES:
        steps = RUN.plan(stage)
        assert [s for s, _ in steps] == ["seeds", "rollout", "pull", "groups", "train", "merge", "hfscore", "vscore", "strength", "levdev",
                                         "step_up", "final"]
        for _, cmd in steps:
            for word in cmd.split():
                if word.startswith(RUN.ARMC + "/") and word.endswith(".py") or "::" in word:
                    name = word.split("::")[0].rsplit("/", 1)[1]
                    assert name in src, word
                    if "::" in word:
                        assert f"def {word.split('::')[1]}(" in src[name], word
            for flag in [w[2:].replace("-", "_") for w in cmd.split() if w.startswith("--") and "modal run" in cmd]:
                mod = next(w for w in cmd.split() if "::" in w).split("::")[0].rsplit("/", 1)[1]
                assert f"{flag}:" in src[mod], (mod, flag)
    assert "--init-dir" not in dict(RUN.plan(1))["train"] and "--init-dir" in dict(RUN.plan(2))["train"]
    assert dict(RUN.plan(2))["rollout"].count("merged_s1") == 1 and dict(RUN.plan(2))["levdev"].count("merged_s2") == 1


def test_rollout_launcher_reads_the_seed_ledger(tmp_path):
    led = tmp_path / "seeds_used.json"
    with pytest.raises(ValueError, match="--record"):
        S.require_recorded("train", 1, led)
    plan = S.stage_plan(1, led, write=True)
    assert S.require_recorded("train", 1, led) == plan["train"] and S.require_recorded("levdev", 1, led) == plan["levdev"]
    assert "S.require_recorded(" in (HERE / "modal_armc_rollout.py").read_text()

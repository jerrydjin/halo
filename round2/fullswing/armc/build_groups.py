#!/usr/bin/env python3
"""Arm C, Part 3: GRPO groups + shaped reward from the stage's branch records (CPU, no torch, no network).

  input    s<stage>/trunk/records.json and s<stage>/branch/records.json of armc/rollout_stage (JSON lists of loop.run records). A branch
           record is one rollout to the end from trunk state r, tagged by rollout_stage rec["armc"] = {tag, trunk_seed, state_round: r, j,
           complete, prefix_ok, events}: its msgs[:2r+1] is the state prefix (the history loop.run passed to gen at round r) and turns[r]["text"]
           the sampled next turn. Group = (trunk_seed, r), K = 4 rollouts; a group holding a record that is not complete (server error,
           over-context, deadline) or whose prefix does not replay the trunk is unusable, not scored 0 (the policy did not produce it).
  reward   prereg 3.3: R = (comps_ok + fn_ok + reproduced) / 3 from scorer.score on the rollout's final claim; no final, truncated
           (final turn not finished) and no/malformed claim = 0; no distractor term. All-equal groups are dropped.
  rows     armc_groups_raw.jsonl (message rows, round-1 schema as build_r2_groups), armc_groups_meta.jsonl, armc_groups.jsonl (pre-rendered
           str rows with build_combined.uniform_meta, the columns fs_offline_grpo / r2_groups.jsonl use), stats.json.
  render   the staging tokenizer's chat_template.jinja, rendered as transformers' apply_chat_template and split as halo's
           render_offline_grpo_row (template(prompt) and template(prompt + completion) minus that prefix), reasoning_effort 'minimal' (= 0.1).
Usage: build_groups.py --stage 1 [--root /mnt/halo/fullswing/armc] [--trunk P] [--branch P] [--out DIR] [--rounds 4 --limit 24]"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
FULLSWING = HERE.parent
REPO = FULLSWING.parents[1]
PIVOT = REPO / "round2" / "pivot"
for _p in (str(REPO / "competition" / "interp_env"), str(PIVOT / "forced_stop_train"), str(FULLSWING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jinja2  # noqa: E402
from build_combined import uniform_meta  # noqa: E402
from iprotocol import first_prompt, split_resp  # noqa: E402
from jinja2.ext import Extension  # noqa: E402
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402
from scorer import score  # noqa: E402
from toy import make_target  # noqa: E402

from armc import seeds as SEEDS  # noqa: E402

K = 4
ROUNDS, LIMIT = 4, 24
REASONING_EFFORT = "minimal"                      # the template maps it to 0.1, eval_interp's --effort
MIN_MIXED_FRACTION = 0.30                         # prereg 3.3: stop the stage below this
C0_EASY_RATE = 0.15                               # prereg 1: stage-1 trunk success below this switches C1 to --rounds 6 --limit 36 once
ROOT = Path("/mnt/halo/fullswing/armc")
DEFAULT_TOKDIR = PIVOT / "tok"
REWARD_LEVELS = ("0", "1/3", "2/3", "1")


# ---------------------------------------------------------------- chat template (transformers' apply_chat_template, CPU)
class _Generation(Extension):
    """transformers' {% generation %} block, rendered as its body (assistant-mask tracking is not needed here)."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def load_template(tokdir=DEFAULT_TOKDIR):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    return env.from_string((Path(tokdir) / "chat_template.jinja").read_text())


def render_chat(template, messages, add_generation_prompt=False, reasoning_effort=REASONING_EFFORT):
    return template.render(messages=messages, add_generation_prompt=add_generation_prompt, reasoning_effort=reasoning_effort)


def render_row(template, row):
    """Raw message row -> {"prompt": str, "completions": [str]}, split as render_offline_grpo_row / render_prompt_completions."""
    eff = row.get("reasoning_effort")
    prompt = render_chat(template, row["prompt"], reasoning_effort=eff)
    comps = []
    for c in row["completions"]:
        full = render_chat(template, row["prompt"] + c, reasoning_effort=eff)
        assert full.startswith(prompt), "chat template broke the prefix invariant"
        comps.append(full[len(prompt):])
    return {"prompt": prompt, "completions": comps}


def completion_message(text):
    """As round2/pivot/grpo/build_grpo_dataset.completion_message (not importable on CPU): thinking -> reasoning_content, answer -> content."""
    th, ans, _ = split_resp(text)
    m = {"role": "assistant", "content": ans.strip()}
    if th.strip():
        m["reasoning_content"] = th.strip()
    return m


# ---------------------------------------------------------------- reward
def reward(target, gt, rec):
    """-> (R as Fraction, reason). R = (comps_ok + fn_ok + reproduced) / 3; 0 for no final, truncated, no or malformed claim."""
    fin = rec.get("final")
    if not fin:
        return Fraction(0), "no_final"
    if not fin.get("finished"):
        return Fraction(0), "truncated"
    if fin.get("claim") is None:
        return Fraction(0), "no_claim"
    try:
        row = score(target, gt, rec)
    except Exception:   # noqa: BLE001  a claim the scorer cannot evaluate is malformed, which the prereg scores 0
        return Fraction(0), "malformed"
    if "comps_ok" not in row:
        return Fraction(0), "malformed"
    return Fraction(int(bool(row["comps_ok"])) + int(bool(row["fn_ok"])) + int(bool(row["reproduced"])), 3), row["bucket"]


def _level_name(fr):
    return REWARD_LEVELS[int(fr * 3)]


# ---------------------------------------------------------------- groups
def load_records(path):
    """rollout_stage's trunk/branch records.json: a JSON list of loop.run records."""
    data = json.loads(Path(path).read_text())
    assert isinstance(data, list), f"{path}: expected a list of loop.run records (rollout_stage trunk/branch), got {type(data).__name__}"
    return data


def branch_key(rec):
    """-> (trunk seed, state round r, sample j) from rollout_stage's rec["armc"] tag."""
    a = rec["armc"]
    assert int(a["trunk_seed"]) == int(rec["seed"]), f"branch record seed {rec['seed']} differs from its trunk seed {a['trunk_seed']}"
    return int(a["trunk_seed"]), int(a["state_round"]), int(a["j"])


def is_usable(rec):
    """A rollout the policy produced end to end: rollout_stage marked it complete and its prefix replays the trunk."""
    a = rec["armc"]
    return bool(a.get("complete")) and bool(a.get("prefix_ok"))


def build(branch_recs, stage, rounds=ROUNDS, limit=LIMIT):
    """-> (raw_rows, metas, stats). Raises on a leaked seed, a wrong first prompt, or rollouts of one group with different prefixes."""
    by = collections.defaultdict(list)
    for rec in branch_recs:
        seed, r, j = branch_key(rec)
        by[(seed, r)].append((j, rec))
    targets = {}
    rows, metas = [], []
    per_turn = collections.defaultdict(collections.Counter)
    hist_all, hist_kept, reasons = collections.Counter(), collections.Counter(), collections.Counter()
    for (seed, r), items in sorted(by.items()):
        assert SEEDS.is_train_seed(stage, seed), f"LEAK GUARD: seed {seed} is not a clean stage-{stage} train seed"
        if seed not in targets:
            targets[seed] = make_target(seed)
        target, gt = targets[seed]
        items.sort(key=lambda x: x[0])
        per_turn[r]["groups"] += 1
        if [j for j, _ in items] != list(range(K)):
            per_turn[r]["incomplete"] += 1
            continue
        recs = [rec for _, rec in items]
        if not all(is_usable(x) for x in recs):
            per_turn[r]["unusable"] += 1
            continue
        prefix = recs[0]["msgs"][:2 * r + 1]
        assert len(prefix) == 2 * r + 1 and prefix[-1]["role"] == "user", (seed, r, "state prefix too short")
        assert prefix[0]["content"] == first_prompt(target, limit, rounds), (seed, "first prompt is not the official one")
        assert all(x["msgs"][:2 * r + 1] == prefix for x in recs), (seed, r, "group rollouts disagree on the state prefix")
        scored = [reward(target, gt, x) for x in recs]
        rw = [fr for fr, _ in scored]
        reasons.update(why for _, why in scored)
        hist_all.update(_level_name(fr) for fr in rw)
        if len(set(rw)) == 1:
            per_turn[r]["all_equal"] += 1
            continue
        per_turn[r]["mixed"] += 1
        hist_kept.update(_level_name(fr) for fr in rw)
        rewards = [float(fr) for fr in rw]
        rows.append({"prompt": [dict(m) for m in prefix], "completions": [[completion_message(x["turns"][r]["text"])] for x in recs],
                     "rewards": rewards, "reasoning_effort": REASONING_EFFORT})
        metas.append({"id": f"armc-s{stage}-{seed}-r{r}", "seed": seed, "stratum": f"armc-C{stage}-{gt['gate']}", "r": r, "rewards": rewards,
                      "reasons": [why for _, why in scored], "n_tokens": [int(x["turns"][r]["n_tokens"]) for x in recs],
                      "finished": [bool(x["turns"][r]["finished"]) for x in recs]})
    complete = sum(c["mixed"] + c["all_equal"] for c in per_turn.values())
    mixed = sum(c["mixed"] for c in per_turn.values())
    frac = round(mixed / complete, 4) if complete else None
    stats = {"stage": stage, "k": K, "n_branch_records": len(branch_recs), "groups_seen": sum(c["groups"] for c in per_turn.values()),
             "groups_complete": complete, "groups_mixed": mixed, "groups_all_equal": complete - mixed, "mixed_fraction": frac,
             "min_mixed_fraction": MIN_MIXED_FRACTION, "stop_stage": frac is None or frac < MIN_MIXED_FRACTION,
             "groups_per_turn": {str(r): dict(c) for r, c in sorted(per_turn.items())},
             "reward_hist_all": {k: hist_all.get(k, 0) for k in REWARD_LEVELS}, "reward_hist_kept": {k: hist_kept.get(k, 0) for k in REWARD_LEVELS},
             "zero_and_bucket_reasons": dict(reasons), "train_steps": -(-len(rows) * K // 8)}
    return rows, metas, stats


def trunk_stats(trunk_recs, stage, rounds=ROUNDS, limit=LIMIT):
    """Official success of the complete trunk episodes (calibration; incomplete ones are counted apart). c0_easy_switch only on stage 1
    at the official protocol."""
    done = [rec for rec in trunk_recs if rec["armc"].get("complete")]
    n, succ, fin, by_gate = len(done), 0, 0, collections.defaultdict(lambda: [0, 0])
    for rec in done:
        seed = int(rec["seed"])
        assert SEEDS.is_train_seed(stage, seed), f"LEAK GUARD: trunk seed {seed} is not a clean stage-{stage} train seed"
        target, gt = make_target(seed)
        ok = score(target, gt, rec)["bucket"] == "success"
        succ += ok; fin += bool((rec.get("final") or {}).get("finished"))
        by_gate[gt["gate"]][0] += ok; by_gate[gt["gate"]][1] += 1
    official = (rounds, limit) == (ROUNDS, LIMIT)
    return {"n": n, "incomplete": len(trunk_recs) - n, "success": succ, "finished": fin, "rate": round(succ / n, 4) if n else None,
            "success_by_gate": {g: {"success": v[0], "n": v[1]} for g, v in sorted(by_gate.items())},
            "protocol": {"rounds": rounds, "limit": limit},
            "c0_easy_switch": bool(stage == 1 and official and n and succ < C0_EASY_RATE * n)}


def prerender(rows, metas, template):
    out = []
    for i, (row, m) in enumerate(zip(rows, metas, strict=True)):
        rr = render_row(template, row)
        out.append({"prompt": rr["prompt"], "completions": rr["completions"], "rewards": [float(x) for x in row["rewards"]],
                    "meta": uniform_meta({"source": "grpo", "id": m["id"], "seed": int(m["seed"]), "stratum": m["stratum"], "group": i})})
    return out


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=sorted(SEEDS.LEVELS))
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--trunk"); ap.add_argument("--branch"); ap.add_argument("--out")
    ap.add_argument("--tokdir", default=str(DEFAULT_TOKDIR))
    ap.add_argument("--rounds", type=int, default=ROUNDS); ap.add_argument("--limit", type=int, default=LIMIT)
    a = ap.parse_args(argv)
    base = Path(a.root) / f"s{a.stage}"
    trunk_p, branch_p = Path(a.trunk or base / "trunk" / "records.json"), Path(a.branch or base / "branch" / "records.json")
    out = Path(a.out or base / "groups"); out.mkdir(parents=True, exist_ok=True)
    rows, metas, stats = build(load_records(branch_p), a.stage, a.rounds, a.limit)
    stats["trunk"] = trunk_stats(load_records(trunk_p), a.stage, a.rounds, a.limit) if trunk_p.is_file() else None
    pre = prerender(rows, metas, load_template(a.tokdir))
    _write_jsonl(out / "armc_groups_raw.jsonl", rows)
    _write_jsonl(out / "armc_groups_meta.jsonl", metas)
    _write_jsonl(out / "armc_groups.jsonl", pre)
    stats["inputs"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (trunk_p, branch_p) if p.is_file()}
    stats["rows"] = {"path": str(out / "armc_groups.jsonl"), "n": len(pre), "sha256": hashlib.sha256((out / "armc_groups.jsonl").read_bytes()).hexdigest()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("groups_complete", "groups_mixed", "mixed_fraction", "stop_stage", "train_steps")} | {"trunk": stats["trunk"]}))
    return 2 if stats["stop_stage"] else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Efficiency-shot RETRY (round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md): binned length reward, retry group builder, checkpoint pre-filter. CPU only, no network.

REWARD (exact):  for a rollout finished by EOS within 4,096 tokens with L sampled tokens:
    r = c * (1 - LAMBDA * (BIN * min(floor(L / BIN), CAP / BIN)) / CAP)      c = 1 if the frozen scorer says correct else 0, LAMBDA = 0.1, BIN = 512, CAP = 4096
  = c * (1 - 0.1 * b / 8) with b = min(floor(L / 512), 8): correct rollouts in the same 512-token bin tie; a correct rollout one bin (512 tokens) shorter
  gets +0.0125; wrong = 0; unfinished = masked (dropped before reward and advantage), exactly as A2 and the efficiency shot.
GROUPS: mixed groups only (>= 1 correct and >= 1 wrong among the non-masked members; A2's 'usable'); the first ROWS = 480 in ascending seed order;
  8 rows per optimiser step (gradient_accumulation_steps 8) x 60 steps. Rows are the already-rendered rows of the efficiency shot's train job
  (render.json sha256 c5f968f8...): prompts and completions are untouched, only the rewards column changes."""
from __future__ import annotations
import argparse, hashlib, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "pivot" / "grpo")]   # logp_guard
LAMBDA, BIN, CAP = 0.1, 512, 4096
STEPS, ROWS_PER_STEP = 60, 8
ROWS = STEPS * ROWS_PER_STEP
SRC_RENDERED_SHA = "c5f968f88fe4e739ddea6e77aa1230e02bf05c49fb24e1bf10770a647e849420"   # eff-train_6b19aec7.../data/eff_groups.jsonl (render.json)
SRC_META_SHA = "41db8e8dbe8d5a5a77cb805fcb985fe5b3bf083c1a7825d635ea04d8fdfce67a"       # eff_groups_meta.jsonl (eff_groups_raw_expect.json)
EOS_STR = "<|content_model_end_sampling|>"
SEED_LO, SEED_HI = 342000, 360000


def binned_len(n_tokens, bin_=BIN, cap=CAP):
    return bin_ * min(int(n_tokens) // bin_, cap // bin_)


def reward_binned(ok, n_tokens, lam=LAMBDA):
    """finished rollouts only (masked ones never reach here)."""
    return (1.0 - lam * binned_len(n_tokens) / CAP) if ok else 0.0


def reward_continuous(ok, n_tokens, lam=LAMBDA):
    return (1.0 - lam * min(int(n_tokens), CAP) / CAP) if ok else 0.0


def reward_correct_only(ok, n_tokens=None):
    return 1.0 if ok else 0.0


def advantages(rewards):
    """Halo's quantile_norm (halo/trainers/grpo/objective/advantages.py::_quantile_norm): norm.ppf((rankdata(r) - 0.5) / n), average ranks for ties."""
    import numpy as np
    from scipy import stats
    r = np.asarray(rewards, dtype=np.float64)
    return stats.norm.ppf((stats.rankdata(r) - 0.5) / len(r))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def binning_effect(metas):
    """metas: meta dicts of mixed groups (ok, n_tokens aligned). Counts, using the real quantile_norm advantages:
      n_ge2_correct        groups with >= 2 correct members (a length order exists at all)
      ranking_changed      groups whose advantage vector with the BINNED reward differs from the CONTINUOUS one (the same lambda): binning merged >= 1 pair
      length_signal_kept   groups whose binned advantages differ from correctness-only (A2) advantages: >= 2 distinct bins among the correct members
      same_as_A2           groups where binning leaves nothing of the length term (all correct members in one bin) = A2's advantages exactly
      pairs                correct-correct pairs: strictly ordered under the continuous reward / still strictly ordered after binning"""
    import numpy as np
    out = {"groups": len(metas), "n_ge2_correct": 0, "ranking_changed": 0, "length_signal_kept": 0, "same_as_A2": 0, "pairs_ordered_continuous": 0,
           "pairs_ordered_binned": 0, "groups_with_tie_among_correct_after_binning": 0}
    for m in metas:
        oks, ns = m["ok"], m["n_tokens"]
        corr = [i for i, o in enumerate(oks) if o]
        if len(corr) >= 2: out["n_ge2_correct"] += 1
        cont = [reward_continuous(o, n) for o, n in zip(oks, ns)]; binn = [reward_binned(o, n) for o, n in zip(oks, ns)]; a2 = [reward_correct_only(o) for o in oks]
        ac, ab, a0 = advantages(cont), advantages(binn), advantages(a2)
        if not np.allclose(ac, ab, atol=1e-9): out["ranking_changed"] += 1
        if not np.allclose(ab, a0, atol=1e-9): out["length_signal_kept"] += 1
        else: out["same_as_A2"] += 1
        for x in range(len(corr)):
            for y in range(x + 1, len(corr)):
                i, j = corr[x], corr[y]
                out["pairs_ordered_continuous"] += int(cont[i] != cont[j]); out["pairs_ordered_binned"] += int(binn[i] != binn[j])
        if len(corr) >= 2 and len({binn[i] for i in corr}) < len(corr): out["groups_with_tie_among_correct_after_binning"] += 1
    return out


def build(rendered_path, meta_path, out_dir, rows=ROWS, check_src_sha=True):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    src = {"rendered_sha256": sha256_file(rendered_path), "meta_sha256": sha256_file(meta_path)}
    if check_src_sha:
        assert src["rendered_sha256"] == SRC_RENDERED_SHA, f"rendered source sha {src['rendered_sha256']} != {SRC_RENDERED_SHA}"
        assert src["meta_sha256"] == SRC_META_SHA, f"meta source sha {src['meta_sha256']} != {SRC_META_SHA}"
    rend_f, meta_f = open(rendered_path), open(meta_path)
    keep, keep_meta, n_src_mixed, last_idx = [], [], 0, -1
    for idx, (rl, ml) in enumerate(zip(rend_f, meta_f)):
        m = json.loads(ml)
        if m["category"] != "mixed": continue
        n_src_mixed += 1
        if len(keep) >= rows: continue
        r = json.loads(rl)
        assert len(r["completions"]) == len(m["ok"]) == len(m["n_tokens"]), f"row {idx}: completions / meta length mismatch"
        assert r["meta"]["id"] == m["id"] and r["meta"]["seed"] == m["seed"], f"row {idx}: rendered / meta id mismatch"
        assert SEED_LO <= m["seed"] < SEED_HI, f"seed {m['seed']} outside the efficiency pool range"
        assert all(c.endswith(EOS_STR) for c in r["completions"]), f"row {idx}: a completion does not end with the EOS string"
        new = [reward_binned(o, n) for o, n in zip(m["ok"], m["n_tokens"])]
        assert any(x == 0.0 for x in new) and any(x > 0.0 for x in new), f"row {idx}: not a mixed group after re-reward"
        assert (not any(m["ok"][i] for i in range(len(new)) if new[i] == 0.0)), "wrong/zero mismatch"
        r["rewards"] = new; r["meta"] = dict(r["meta"], group=len(keep), reward="binned512_l0.1")
        mm = dict(m, rewards=new, category="mixed", src_index=idx); keep.append(r); keep_meta.append(mm); last_idx = idx
    assert len(keep) == rows, f"only {len(keep)} mixed groups, need {rows}"
    gp, mp = out / "eff_retry_groups.jsonl", out / "eff_retry_groups_meta.jsonl"
    gp.write_text("".join(json.dumps(r) + "\n" for r in keep)); mp.write_text("".join(json.dumps(m) + "\n" for m in keep_meta))
    all_mixed = [json.loads(l) for l in open(meta_path) if '"category": "mixed"' in l]
    eff = {"selected_480": binning_effect(keep_meta), "all_2812_mixed": binning_effect(all_mixed)}
    expect = {"sha256": sha256_file(gp), "meta_sha256": sha256_file(mp), "rows": len(keep), "steps": STEPS, "rows_per_step": ROWS_PER_STEP,
              "reward": {"formula": "c * (1 - 0.1 * min(floor(L/512), 8) / 8)", "lambda": LAMBDA, "bin": BIN, "cap": CAP}, "source": src, "stop": False}
    seeds = [m["seed"] for m in keep_meta]
    rep = {"expect": expect, "source_mixed_available": n_src_mixed, "seed_range_used": [min(seeds), max(seeds)], "distinct_seeds": len(set(seeds)),
           "strata": {s: sum(1 for m in keep_meta if m["stratum"] == s) for s in sorted({m["stratum"] for m in keep_meta})},
           "completions": sum(len(r["completions"]) for r in keep), "correct_completions": sum(sum(m["ok"]) for m in keep_meta),
           "binning_effect": eff, "reward_values": sorted({round(x, 6) for m in keep_meta for x in m["rewards"]}), "last_source_row": last_idx}
    (out / "eff_retry_expect.json").write_text(json.dumps(expect, indent=1)); (out / "RETRY_GROUPS_REPORT.json").write_text(json.dumps(rep, indent=1))
    return rep


def check_retry_inputs(groups, expect_path):
    """job-side input check for the pre-rendered retry file."""
    exp = json.loads(Path(expect_path).read_text()); errs = []
    got = sha256_file(groups); rows = sum(1 for _ in open(groups))
    if got != exp["sha256"]: errs.append("groups sha256 mismatch")
    if rows != exp["rows"]: errs.append("row count mismatch")
    if exp.get("stop"): errs.append("builder said stop")
    for l in open(groups):
        r = json.loads(l)
        if not (isinstance(r.get("prompt"), str) and all(isinstance(c, str) and c.endswith(EOS_STR) for c in r["completions"]) and len(r["completions"]) == len(r["rewards"])):
            errs.append("a row is not a pre-rendered group whose completions end with the EOS string"); break
    return {"expect": exp, "sha256": got, "rows": rows, "errors": errs, "ok": not errs}


ARM_STEPS = (20, 40, 60)   # the scheduled saves; a guard-stop checkpoint is never an eval arm
PREFILTER_FLOOR, LOGP_WINDOW, LOGP_GUARD_FLOOR = -1.0, 5, -0.8


def prefilter_report(logs, ckpt_steps_on_disk, remote, window=LOGP_WINDOW, floor=PREFILTER_FLOOR):
    """Pre-filter between train and eval. logs = grpo_metrics.json['logs']. A scheduled checkpoint (20/40/60 present on disk) is SKIPPED when the mean token
    log-prob of the last <window> logged steps up to its step is below floor. Returns the report incl. the exact eval --arm arguments (ckpt-50 first)."""
    import logp_guard as LG
    arms = [x for x in sorted(ckpt_steps_on_disk) if x in ARM_STEPS]
    pf = LG.prefilter(logs, arms, window=window, floor=floor)
    keep = [x for x in arms if not pf[x]["skip"]]
    return {"window": window, "floor": floor, "checkpoints_on_disk": sorted(ckpt_steps_on_disk), "prefilter": {str(k): v for k, v in pf.items()},
            "skipped": [f"c{x}" for x in arms if pf[x]["skip"]], "eval_arm_names": [f"c{x}" for x in keep], "out_remote": remote,
            "eval_arm_args": ["--arm", "ckpt50=/bucket/adapter/ckpt50"] + [y for x in keep for y in ("--arm", f"c{x}={remote}/ckpt/checkpoint-{x}")]}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "prefilter": return main_prefilter(argv[1:])
    if argv and argv[0] == "build": argv = argv[1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rendered", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=ROWS); ap.add_argument("--no-src-sha-check", action="store_true")
    a = ap.parse_args(argv)
    rep = build(a.rendered, a.meta, a.out, a.rows, check_src_sha=not a.no_src_sha_check)
    print(json.dumps({k: rep[k] for k in ("source_mixed_available", "seed_range_used", "distinct_seeds", "strata", "completions", "correct_completions", "reward_values")}, indent=1))
    print("binning_effect", json.dumps(rep["binning_effect"], indent=1)); print("expect", json.dumps(rep["expect"], indent=1))
    return 0


def main_prefilter(argv):
    """eff_retry.py prefilter --metrics grpo_metrics.json --steps 20,40,60 --out-remote /bucket/out/eff/NAME_JOBID  -> JSON + 'EVAL_ARGS ...'; exit 3 if no arm survives."""
    ap = argparse.ArgumentParser(prog="eff_retry.py prefilter")
    ap.add_argument("--metrics", required=True); ap.add_argument("--steps", required=True, help="checkpoint steps that exist, e.g. 20,40,60")
    ap.add_argument("--out-remote", required=True); ap.add_argument("--window", type=int, default=LOGP_WINDOW); ap.add_argument("--floor", type=float, default=PREFILTER_FLOOR)
    a = ap.parse_args(argv)
    logs = json.loads(Path(a.metrics).read_text()).get("logs", [])
    rep = prefilter_report(logs, [int(x) for x in a.steps.split(",") if x], a.out_remote, a.window, a.floor)
    print(json.dumps(rep, indent=1))
    if not rep["eval_arm_names"]:
        print("NO_EVAL: every scheduled checkpoint is below the pre-filter floor or missing; do not launch the eval"); return 3
    print("EVAL_ARGS " + " ".join(rep["eval_arm_args"])); return 0


if __name__ == "__main__":
    sys.exit(main())

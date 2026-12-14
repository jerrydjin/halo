#!/usr/bin/env python3
"""Efficiency-shot CPU dry run ($0, no job launched, no network except none): exercises every piece the GPU jobs run, on fixtures.
  1 job specs: every preset's exact `hf jobs run` argv + cap (offline), and the cost table from eff_common (prereg section 4);
  2 configs: both YAMLs load; the only diffs vs the A2 config are the preregistered ones;
  3 reward + length penalty on hand fixtures (masking, wrong < correct-long < correct-short, ties);
  4 data: build_eff_groups.py on REAL A2 on-policy samples (grpo_a2/out/samples_all.jsonl, 1,200 seeds x 4 @4096; old seeds, so
    --fixture-any-seed) with the frozen scorer: categories, selection, steps; and a smoke-sized build;
  5 eff_train_job.py --plan-only on those groups (sha / row / step checks, config with max_steps);
  6 win-rule statistics: eff_common.paired_newcombe == vendored analyze_screen at 95%, verdicts on synthetic 2x2 tables;
  7 guard: launch verdicts on fake balances (pass, cap breach, floor breach, timeout too long, duplicate tag);
  8 eff_eval.py --dry-run (fake generator) in dev and confirm modes (items, chunk plan, scoring, guards, dev pick);
  9 eff_sample_job.py --twin (r2_sample_stage's fake vLLM server, real Renderer with the Mini tokenizer);
 10 eff_pack.py into a scratch dir (required files present).
Prints one line per step and EFF_DRYRUN_OK at the end."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent)]
import eff_common as E  # noqa: E402
PY = sys.executable
WORK = Path(os.environ.get("EFF_DRY_WORK") or tempfile.mkdtemp(prefix="eff_dry_"))
ok_all = True


def step(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def run(args, **kw):
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=str(REPO), **kw)
    return p.returncode, p.stdout, p.stderr


def s1_specs():
    import eff_launch as L, guard
    tot = 0.0
    for k in L.PRESETS:
        tag, fl, t, argv = L.build_argv(k, "0" * 40)
        cap = guard.job_cap_usd(fl, t); tot += cap
        if k in ("smoke-sample", "train", "confirm-0"): print("   argv", k, ":", " ".join(argv))
    rc, so, _ = run([str(HERE / "eff_launch.py"), "launch", "smoke-sample", "--code-sha", "0" * 40, "--offline"])
    step("1 job specs", rc == 0 and "offline dry run" in so, f"{len(L.PRESETS)} presets, sum of caps ${tot:.2f}; cost table {json.dumps(E.step_cost_table())}")


def s2_configs():
    import yaml
    a2 = yaml.safe_load((REPO / "round2/pivot/forced_stop_train/configs/fs-grpo-a2-from-ckpt50.yaml").read_text())
    res = {}
    for f in ("eff-grpo-from-ckpt50.yaml", "eff-smoke.yaml"):
        c = yaml.safe_load((HERE / "configs" / f).read_text())
        res[f] = {k: (a2.get(k), c.get(k)) for k in sorted(set(a2) | set(c)) if a2.get(k) != c.get(k)}
    main = res["eff-grpo-from-ckpt50.yaml"]
    allowed = {"gradient_accumulation_steps", "max_steps", "save_steps", "save_total_limit", "save_only_model", "output_dir", "dataset", "init_adapter"}
    c = yaml.safe_load((HERE / "configs" / "eff-grpo-from-ckpt50.yaml").read_text())
    ok = set(main) <= allowed and c["learning_rate"] == 5e-5 and c["gradient_accumulation_steps"] == 32 and c["max_steps"] == E.STEPS
    step("2 configs", ok, "main diffs vs A2: " + json.dumps({k: v for k, v in main.items() if k not in ("dataset", "init_adapter", "output_dir")}))


def s3_reward():
    r = E.reward
    cases = [("correct, 1000 tok", r(True, True, 1000)), ("correct, 3000 tok", r(True, True, 3000)), ("correct, 4096 tok", r(True, True, 4096)),
             ("wrong, 300 tok", r(False, True, 300)), ("truncated (masked)", r(True, False, 4096))]
    ok = cases[0][1] > cases[1][1] > cases[2][1] > cases[3][1] == 0.0 and cases[4][1] is None and abs(cases[0][1] - (1 - 0.5 * 1000 / 4096)) < 1e-12
    cats = {"mixed": E.categorize([0.8, 0.0, 0.6], [True, False, True]), "all_correct": E.categorize([0.8, 0.7], [True, True]),
            "tied": E.categorize([0.8, 0.8], [True, True]), "all_wrong": E.categorize([0.0, 0.0], [False, False]), "skipped_lt2": E.categorize([0.9], [True])}
    ok &= all(k == v for k, v in cats.items())
    g = [{"seed": s, "category": "mixed" if s % 5 == 0 else "all_correct"} for s in range(100)]
    rows, plan = E.select(g, rows_per_step=4, steps=10, min_steps=1)
    ok &= plan["n_all_correct_kept_cap"] == 2 * plan["n_mixed_available"] and plan["rows_used"] == 40 and rows == sorted(rows, key=lambda x: x["seed"])
    step("3 reward/length penalty", ok, "; ".join(f"{n} -> {v if v is None else round(v, 4)}" for n, v in cases) + f"; categories {cats}; select {plan}")


def s4_data():
    samples = REPO / "round2/pivot/grpo_a2/out/samples_all.jsonl"
    out = WORK / "groups_main"
    rc, so, se = run([str(HERE / "build_eff_groups.py"), str(samples), "--out", str(out), "--no-render", "--fixture-any-seed", "--min-steps", "1"])
    rep = json.loads((out / "EFF_GROUPS_REPORT.json").read_text()) if rc == 0 else {}
    s = rep.get("summary", {}); p = rep.get("plan", {})
    step("4a data (A2 samples = 1,200 seeds; the real run has 14,400; --min-steps 1 here, 200 in the real run)", rc == 0, f"rollouts {s.get('rollouts')} masked {s.get('masked_fraction')} groups {s.get('groups')} "
         f"categories {s.get('categories')} plan {p} reward_correct {rep.get('reward_correct')}" + ("" if rc == 0 else se[-800:]))
    sm = WORK / "groups_smoke"
    rc2, so2, se2 = run([str(HERE / "build_eff_groups.py"), str(samples), "--out", str(sm), "--no-render", "--fixture-any-seed", "--steps", "4",
                         "--rows-per-step", "4", "--min-steps", "1"])
    rep2 = json.loads((sm / "EFF_GROUPS_REPORT.json").read_text()) if rc2 == 0 else {}
    step("4b data (smoke-sized plan)", rc2 == 0 and rep2.get("plan", {}).get("rows_used") == 16, json.dumps(rep2.get("plan")) + ("" if rc2 == 0 else se2[-500:]))
    return out, sm, rep


def s5_train_plan(out):
    rc, so, se = run([str(HERE / "eff_train_job.py"), "--groups-dir", str(out), "--out", str(WORK / "train_plan"), "--timeout-s", "15000", "--plan-only"])
    line = [l for l in so.splitlines() if l.startswith("EFF_TRAIN")]
    step("5 train plan-only", rc == 0 and line and "PLAN_OK" in line[-1], (line[-1] if line else (so + se)[-600:]))
    rc2, so2, se2 = run([str(HERE / "eff_train_job.py"), "--groups-dir", str(WORK / "groups_smoke"), "--out", str(WORK / "train_plan_smoke"), "--timeout-s", "1500",
                         "--config", str(HERE / "configs/eff-smoke.yaml"), "--max-steps", "4", "--smoke-resume", "2", "--plan-only"])
    line2 = [l for l in so2.splitlines() if l.startswith("EFF_TRAIN")]
    step("5b smoke train plan-only", rc2 == 0 and line2 and "PLAN_OK" in line2[-1], (line2[-1] if line2 else (so2 + se2)[-600:]))


def s6_stats():
    sys.path.insert(0, str(REPO / "competition/l3_eval/vendor")); sys.path.insert(0, str(REPO / "competition/l3_eval"))
    import vendor_path
    mods = vendor_path.load(); AS = mods["analyze_screen"]
    tabs = [(100, 25, 20, 155), (120, 10, 30, 140), (50, 40, 10, 200), (0, 0, 0, 300), (150, 0, 0, 150)]
    agree = all(max(abs(a - b) for a, b in zip(AS.paired_newcombe(*t), E.paired_newcombe(*t, alpha_two_sided=0.05))) < 2e-4 for t in tabs)
    ex = []
    for t in [(110, 15, 15, 160), (110, 12, 18, 160), (110, 25, 15, 150)]:
        ni = E.noninferiority({"both": t[0], "adapter_only_c": t[1], "base_only_b": t[2], "neither": t[3]})
        ex.append(f"{t}: diff {ni['diff_pp']}pp lower95 {ni['lower_pp']}pp pass {ni['pass']}")
    tr = [E.token_reduction(1700, 1400)["pass"], E.token_reduction(1700, 1500)["pass"]]
    step("6 win-rule stats", agree and tr == [True, False], "Newcombe matches analyze_screen at 95% on 5 tables (|diff| < 2e-4; z 1.95996 vs 1.96); " + " | ".join(ex) + f"; tokens 1700->1400 pass, 1700->1500 fail")


def s7_guard():
    import eff_launch as L
    st = L.load_state()
    base = {"jobs": [], "baseline_usd": E.BASELINE_USD, "cap_usd": E.CAP_USD}
    def v(bal, t=1500, state=None, tag="eff-x"):
        return L.evaluate(tag, "h200", t, state or json.loads(json.dumps(base)), lambda: {"balance_usd": bal, "balances": []}, "dry run")
    a = v(156.6657).ok
    b = v(60.0).ok                                          # spent 96.67 + cap 2.17 <= 110 but floor: 60 - 2.17 = 57.8 >= 46.67 -> ok
    c = v(48.0).ok                                          # floor breach
    s_open = json.loads(json.dumps(base)); s_open["jobs"] = [{"tag": "eff-y", "status": "launched", "cap_usd": 60.0}]
    d = v(150.0, state=s_open, t=15000).ok                  # spent 6.67 + open 60 + cap 21 = 87.6 <= 110; floor 150-60-21=69 -> ok
    s_open2 = json.loads(json.dumps(base)); s_open2["jobs"] = [{"tag": "eff-y", "status": "launched", "cap_usd": 95.0}]
    e = v(150.0, state=s_open2, t=15000).ok                 # cap breach (open caps counted)
    f = v(156.6657, t=20000).ok                             # timeout > 15000
    g = v(156.6657, state=s_open, tag="eff-y").ok           # duplicate tag
    ok = a and b and not c and d and not e and not f and not g
    step("7 guard", ok, f"fresh pass={a}; balance 60 pass={b}; balance 48 floor-refuse={not c}; open 60 pass={d}; open 95 cap-refuse={not e}; "
         f"timeout 20000 refuse={not f}; dup tag refuse={not g}; live state jobs={len(st.get('jobs', []))}")


def s8_eval():
    rc, so, se = run([str(HERE / "eff_eval.py"), "--arm", "ckpt50=X", "--arm", "c160=Y", "--arm", "c280=Z", "--ref", "ckpt50", "--seeds", "20000-20059",
                      "--mode", "dev", "--out", str(WORK / "eval_dev"), "--dry-run"])
    l1 = [l for l in so.splitlines() if l.startswith("EFF_EVAL ")]
    rc2, so2, se2 = run([str(HERE / "eff_eval.py"), "--arm", "ckpt50=X", "--arm", "pick=Y", "--ref", "ckpt50", "--seeds", "420000-420099", "--job-index", "0",
                         "--mode", "confirm", "--out", str(WORK / "eval_confirm"), "--dry-run"])
    summ = json.loads((WORK / "eval_confirm" / "summary.json").read_text()) if rc2 == 0 else {}
    chunks = summ.get("protocol", {}).get("chunks")
    step("8 eval dry-run", rc == 0 and rc2 == 0 and "EFF_EVAL_DRYRUN_OK" in so2,
         (l1[-1][:400] if l1 else se[-400:]) + f" | confirm chunks {chunks}; win rule (fake) {json.dumps(summ.get('per_arm', {}).get('pick', {}).get('win_rule_this_job_only', {}).get('WIN'))}")


def s9_sample_twin():
    env = dict(os.environ, EFF_TOKDIR=os.environ.get("EFF_TOKDIR", "/workspace/halo-staging/round2/pivot/tok"))
    p = subprocess.run([PY, str(HERE / "eff_sample_job.py"), "--seeds", str(HERE / "out/eff_seeds_smoke.json"), "--timeout-s", "600", "--twin",
                        "--out", str(WORK / "sample_twin")], capture_output=True, text=True, cwd=str(REPO), env=env)
    line = [l for l in p.stdout.splitlines() if l.startswith("EFF_SAMPLE_TWIN")]
    step("9 sample twin (fake vLLM)", p.returncode == 0 and line and '"DONE"' in line[-1], line[-1] if line else (p.stdout + p.stderr)[-700:])


def s10_pack():
    rc, so, se = run([str(HERE / "eff_pack.py"), "--out", str(WORK / "pack"), "--allow-dirty"])
    step("10 pack", rc == 0 and "EFF_PACK_OK" in so, (so.strip().splitlines() or [""])[0] if rc == 0 else se[-500:])


if __name__ == "__main__":
    print("EFF dry run, work dir", WORK, flush=True)
    s1_specs(); s2_configs(); s3_reward(); out, sm, _ = s4_data(); s5_train_plan(out); s6_stats(); s7_guard(); s8_eval(); s9_sample_twin(); s10_pack()
    print("EFF_DRYRUN_OK" if ok_all else "EFF_DRYRUN_FAIL")
    sys.exit(0 if ok_all else 1)

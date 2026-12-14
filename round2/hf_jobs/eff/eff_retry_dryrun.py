#!/usr/bin/env python3
"""Efficiency RETRY CPU dry run (USD 0; nothing launched, no network, no bucket write): every retry piece on real inputs or synthetic sequences.
  1 groups   eff_retry.py build on the REAL eff sampled+rendered rows -> 480 mixed groups, formula table, binning effect, determinism
  2 config   eff-retry-a2.yaml vs the A2 config (key diff) + eff_train_job.py --prerendered --plan-only
  3 guard    logp_guard on synthetic sequences, REPLAYED on the real failed run (265 steps) and on A2, and a real transformers.Trainer test
  4 prefilter synthetic cases, the CLI, and the real failed-run logs
  5 early stop  eff_eval.py --dry-run --early-stop on fake records (real trip) + scripted guard outcomes (trip at 1st / trip at 2nd / no trip)
  6 job spec the exact argv of retry-train / retry-eval, caps, the launcher refusals (no retry approval; floor with open caps) and a local pack (no upload)
Prints one line per step and EFF_RETRY_DRYRUN_OK at the end."""
import argparse, contextlib, io, json, math, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(REPO / "round2" / "pivot" / "grpo"), str(REPO / "competition" / "l3_eval")]
import eff_common as E, eff_retry as R, logp_guard as LG  # noqa: E402
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--rendered", default="/workspace/eff_work/main/rendered/eff_groups.jsonl"); ap.add_argument("--meta", default="/workspace/eff_work/main/groups/eff_groups_meta.jsonl")
ap.add_argument("--failed-metrics", default="/workspace/eff_work/main/trainout/grpo_metrics.json")
ap.add_argument("--a2-metrics", default=str(REPO / "round2/pivot/forced_stop_train/out/grpo_a2/grpo_metrics.json"))
ARGS = ap.parse_args()
WORK = Path(os.environ.get("EFF_DRY_WORK") or tempfile.mkdtemp(prefix="eff_retry_dry_"))
ok_all = True


def step(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def run(args, **kw):
    p = subprocess.run([PY] + args, capture_output=True, text=True, cwd=str(REPO), **kw)
    return p.returncode, p.stdout, p.stderr


def s1_groups():
    g = WORK / "groups"; rep = R.build(ARGS.rendered, ARGS.meta, g)
    print("   reward = c * (1 - 0.1 * min(floor(L/512), 8) / 8)   (c = frozen-scorer correct; wrong 0; unfinished masked)")
    print("   L -> r :", ", ".join(f"{L}:{R.reward_binned(True, L):.4f}" for L in (100, 511, 512, 1023, 1024, 1500, 2047, 2048, 3000, 4095, 4096)))
    e = rep["binning_effect"]["selected_480"]; a = rep["binning_effect"]["all_2812_mixed"]
    print("   selected 480:", json.dumps(e)); print("   all 2812 mixed:", json.dumps(a))
    print("   seeds", rep["seed_range_used"], "distinct", rep["distinct_seeds"], "strata", rep["strata"], "completions", rep["completions"], "correct", rep["correct_completions"])
    rep2 = R.build(ARGS.rendered, ARGS.meta, WORK / "groups2")
    chk = R.check_retry_inputs(g / "eff_retry_groups.jsonl", g / "eff_retry_expect.json")
    bad = WORK / "bad_expect.json"; ex = json.loads((g / "eff_retry_expect.json").read_text()); ex["sha256"] = "0" * 64; bad.write_text(json.dumps(ex))
    neg = R.check_retry_inputs(g / "eff_retry_groups.jsonl", bad)
    rows = [json.loads(l) for l in open(g / "eff_retry_groups.jsonl")]
    ok = (rep["expect"]["rows"] == 480 and rep["expect"]["steps"] == 60 and rep["expect"]["rows_per_step"] == 8 and len(rows) == 480
          and rep["expect"]["sha256"] == rep2["expect"]["sha256"] and chk["ok"] and not neg["ok"]
          and all(min(r["rewards"]) == 0.0 and max(r["rewards"]) > 0 for r in rows) and all(len(r["completions"]) == len(r["rewards"]) >= 2 for r in rows))
    step("1 groups", ok, f"480 mixed groups / 60 steps x 8, sha256 {rep['expect']['sha256'][:16]}.. (rebuild identical: {rep['expect']['sha256'] == rep2['expect']['sha256']}); "
         f"input check ok={chk['ok']}, tampered sha refused={not neg['ok']} {neg['errors']}")
    return g


def s2_config(g):
    import yaml
    a2 = yaml.safe_load((REPO / "round2/pivot/forced_stop_train/configs/fs-grpo-a2-from-ckpt50.yaml").read_text())
    c = yaml.safe_load((HERE / "configs" / "eff-retry-a2.yaml").read_text())
    diff = {k: (a2.get(k), c.get(k)) for k in sorted(set(a2) | set(c)) if a2.get(k) != c.get(k)}
    print("   diff vs A2:", json.dumps(diff))
    base = [str(HERE / "eff_train_job.py"), "--prerendered", str(g), "--config", str(HERE / "configs/eff-retry-a2.yaml"), "--timeout-s", "1800", "--plan-only"]
    rc, so, se = run(base + ["--out", str(WORK / "plan_out"), "--logp-guard-floor=-0.8", "--logp-guard-window", "5", "--prefilter-floor=-1.0"])
    print("   plan-only:", (so.strip().splitlines() or [se[-300:]])[-1])
    rc2, so2, se2 = run(base + ["--out", str(WORK / "plan_out2"), "--groups-dir", str(g)])
    ok = (set(diff) <= {"max_steps", "save_total_limit", "output_dir", "init_adapter"} and c["gradient_accumulation_steps"] == 8 and c["max_steps"] == 60 and c["learning_rate"] == 5e-5
          and c["save_steps"] == 20 and c["lr_scheduler_type"] == "cosine" and c["warmup_steps"] == 3 and rc == 0 and "EFF_TRAIN_PLAN_OK" in so and '"rows_needed": 480' in so and rc2 != 0)
    step("2 config", ok, "accum 8, 60 steps, lr 5e-5 cosine warmup 3, saves at 20/40/60 (save_steps 20; limit 5), 480 rows needed = 480 given; --groups-dir together with --prerendered refused")


def s3_guard():
    seq = lambda vals: [{"step": i + 1, "positive/logps_mean": v, "negative/logps_mean": v - 0.02} for i, v in enumerate(vals)]
    cases = {"steady -0.4": ([-0.4] * 60, None), "one spike -2.0 at step 30": ([-0.4] * 29 + [-2.0] + [-0.4] * 30, None),
             "slow drift (-0.5, -0.02/step from 10)": ([-0.5 - max(0, i - 10) * 0.02 for i in range(60)], "trip"),
             "fast drift (-0.5, -0.12/step from 12)": ([-0.5 - max(0, i - 12) * 0.12 for i in range(60)], "trip"),
             "dips to -0.85 for 4 steps": ([-0.4] * 20 + [-0.85] * 4 + [-0.4] * 36, None), "dips to -0.85 for 5 steps": ([-0.4] * 20 + [-0.85] * 5 + [-0.4] * 35, "trip")}
    res = {}
    for k, (v, want) in cases.items():
        t = LG.replay(seq(v), 5, -0.8); res[k] = (t or {}).get("step"); print(f"   synthetic {k}: trip at {res[k]}" + (f" (rolling mean {t['rolling_mean_logp']})" if t else ""))
        assert (t is not None) == (want == "trip"), k
    nan_logs = seq([-0.4] * 10); nan_logs[4]["positive/logps_mean"] = float("nan"); nan_logs[5] = {"step": 6}
    nan_ok = LG.replay(nan_logs, 5, -0.8) is None and abs(LG.step_value(nan_logs[4]) - (-0.42)) < 1e-9 and LG.step_value(nan_logs[5]) is None
    out = {}
    for tag, pth in (("failed 265-step run", ARGS.failed_metrics), ("A2 (40 steps, healthy)", ARGS.a2_metrics)):
        if Path(pth).is_file():
            logs = json.loads(Path(pth).read_text())["logs"]; t = LG.replay(logs, 5, -0.8); out[tag] = (t or {}).get("step")
            vals = [LG.step_value(l) for l in logs]; vals = [x for x in vals if x is not None]
            print(f"   REAL {tag}: {len(logs)} logged steps, per-step logp min {min(vals):.3f} max {max(vals):.3f}; guard (window 5, floor -0.8) " + (f"trips at step {t['step']} (rolling {t['rolling_mean_logp']})" if t else "never trips"))
        else: print(f"   REAL {tag}: metrics file not found ({pth}), skipped")
    rc, so, se = run([str(HERE / "tests/tiny_trainer_guard.py")])
    for l in (so.strip().splitlines() + se.strip().splitlines()):
        if "LOGP_GUARD" in l or "global_step" in l or "checkpoints" in l or "TINY" in l: print("   trainer:", l.strip()[:260])
    ok = nan_ok and rc == 0 and "TINY_TRAINER_GUARD_OK" in so and out.get("failed 265-step run") is not None and out.get("A2 (40 steps, healthy)") is None
    step("3 guard", ok, f"synthetic trips {res}; non-finite/missing values ignored={nan_ok}; real Trainer: stop + save + clean exit; failed-run replay trips at {out.get('failed 265-step run')}, A2 replay trips at {out.get('A2 (40 steps, healthy)')}")


def s4_prefilter():
    seq = lambda vals: [{"step": i + 1, "positive/logps_mean": v, "negative/logps_mean": v} for i, v in enumerate(vals)]
    wm = lambda r: ", ".join(f"c{s}: {v['window_mean_logp']}" for s, v in r["prefilter"].items())
    a = R.prefilter_report(seq([-0.4] * 60), [20, 40, 60], "/bucket/out/eff/X", 5, -1.0)
    b = R.prefilter_report(seq([-0.4] * 30 + [-1.2] * 30), [20, 40, 60], "/bucket/out/eff/X", 5, -1.0)
    c = R.prefilter_report(seq([-0.4] * 20 + [-1.5] * 40), [20, 40, 60], "/bucket/out/eff/X", 5, -1.0)
    d = R.prefilter_report(seq([-0.4] * 37), [20, 37], "/bucket/out/eff/X", 5, -1.0)
    e = R.prefilter_report(seq([-1.5] * 60), [20, 40, 60], "/bucket/out/eff/X", 5, -1.0)
    for k, r in (("all healthy", a), ("drops below -1.0 after step 30", b), ("-1.5 from step 21 (c20 window ends at step 20)", c), ("stopped at 37 (ckpt 20 and 37 exist)", d), ("all below -1.0", e)):
        print(f"   {k}: arms {r['eval_arm_names']} skipped {r['skipped']} window means {{{wm(r)}}}")
    m = WORK / "synth_metrics.json"; m.write_text(json.dumps({"logs": seq([-0.4] * 30 + [-1.2] * 30)}))
    rc, so, _ = run([str(HERE / "eff_retry.py"), "prefilter", "--metrics", str(m), "--steps", "20,40,60", "--out-remote", "/bucket/out/eff/eff-retry-train_JOBID"])
    print("   CLI:", [l for l in so.splitlines() if l.startswith("EVAL_ARGS")][0]); m.write_text(json.dumps({"logs": seq([-1.5] * 60)}))
    rc2, so2, _ = run([str(HERE / "eff_retry.py"), "prefilter", "--metrics", str(m), "--steps", "20,40,60", "--out-remote", "/x"])
    print("   CLI, nothing survives: exit", rc2, "|", so2.strip().splitlines()[-1])
    if Path(ARGS.failed_metrics).is_file():
        r = R.prefilter_report(json.loads(Path(ARGS.failed_metrics).read_text())["logs"], [20, 40, 60], "/x", 5, -1.0)
        print(f"   REAL failed-run logs read at steps 20/40/60: arms {r['eval_arm_names']} skipped {r['skipped']} window means {{{wm(r)}}}")
    ok = (a["eval_arm_names"] == ["c20", "c40", "c60"] and b["eval_arm_names"] == ["c20"] and c["eval_arm_names"] == ["c20"] and d["eval_arm_names"] == ["c20"] and e["eval_arm_names"] == []
          and rc == 0 and "c20=/bucket/out/eff/eff-retry-train_JOBID/ckpt/checkpoint-20" in so and rc2 == 3 and b["eval_arm_args"][:2] == ["--arm", "ckpt50=/bucket/adapter/ckpt50"])
    step("4 prefilter", ok, "skips a scheduled checkpoint whose last-5-logged-step mean logp < -1.0; ckpt-50 always arm 1; the guard-stop checkpoint is never an arm; no survivors -> exit 3, no eval")


def s5_earlystop():
    import eff_eval as EV
    def go(tag, guard_script=None):
        out = WORK / f"ev_{tag}"; real = E.collapse_guard
        if guard_script is not None:
            import itertools; it = itertools.cycle(guard_script)   # repeats: dev_pick re-checks every generated arm in the same order
            def fake(arm, ref, n, floor_frac=0.2):
                trip = next(it)
                return {"checks": {"cwf": not trip, "success_floor": not trip, "empty_le_10pct": True, "median_finished_len_ge_300": True}, "trip_stop": trip, "pass": not trip, "cwf": 0.5, "ref_cwf": 0.6, "success": 20, "n": n}
            E.collapse_guard = fake
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = EV.main(["--dry-run", "--mode", "retry30", "--early-stop", "--seeds", "430000-430029", "--ref", "ckpt50", "--arm", "ckpt50=/x/0", "--arm", "c20=/x/20", "--arm", "c40=/x/40", "--arm", "c60=/x/60", "--out", str(out)])
        finally: E.collapse_guard = real
        lines = [l for l in buf.getvalue().splitlines() if "guard" in l or "EARLY" in l]
        summ = json.loads((out / "summary.json").read_text()); rec = json.loads((out / "records.json").read_text()); log = json.loads((out / "log.json").read_text())
        return rc, lines, summ, {k: len(v) for k, v in rec.items()}, [(c["arm"], c["chunk"]) for c in log["chunks"]]
    rc, lines, summ, recn, order = go("real_fake_records")
    print("   (a) a REAL trip on fake records (nothing parses, success 0 < 6/30):"); [print("     ", l[:230]) for l in lines]
    print("      records per arm:", recn, "| generation order:", order)
    ok1 = rc == 0 and summ["early_stop"]["arm"] == "c20" and recn == {"ckpt50": 30, "c20": 30, "c40": 0, "c60": 0} and summ["dev_pick"]["stop"] and E.RETRY_DEV_SEEDS[0] == 430000 and len(E.RETRY_DEV_SEEDS) == 30
    rc, lines, summ, recn, order = go("trip2", [False, True]); print("   (b) scripted guards [pass, TRIP]: stopped at", summ["early_stop"]["arm"], "records", recn, "pick", summ["dev_pick"].get("pick"))
    ok2 = summ["early_stop"]["arm"] == "c40" and recn == {"ckpt50": 30, "c20": 30, "c40": 30, "c60": 0} and summ["dev_pick"]["stop"]
    rc, lines, summ, recn, order = go("notrip", [False]); print("   (c) scripted guards [pass, pass, pass] (cycled): early_stop", summ["early_stop"], "records", recn, "dev_pick", {k: summ["dev_pick"].get(k) for k in ("stop", "pick")})
    ok3 = summ["early_stop"] == {"arm": None} and recn == {"ckpt50": 30, "c20": 30, "c40": 30, "c60": 30} and summ["dev_pick"]["stop"] is False
    try:
        EV.main(["--dry-run", "--mode", "retry30", "--seeds", "20000-20029", "--arm", "ckpt50=/x", "--out", str(WORK / "ev_bad")]); ok4 = False
    except AssertionError as ex: ok4 = "fresh block" in str(ex); print("   (d) non-fresh seeds refused:", str(ex)[:90])
    step("5 early stop", ok1 and ok2 and ok3 and ok4, "ckpt-50 first (PEFT default) then c20, c40, c60 arm-major; guard checked after each candidate arm; first trip stops (later arms never generated); records.json + log.json rewritten after every batch; seeds must lie in 430000-430029")


def s6_jobspec():
    import eff_launch as L, guard, argparse as AP
    sha = "0" * 40
    for k in ("retry-train", "retry-eval"):
        tag, fl, t, argv = L.build_argv(k, sha, ["--arm", "ckpt50=/bucket/adapter/ckpt50", "--arm", "c20=/bucket/out/eff/eff-retry-train_JOBID/ckpt/checkpoint-20"] if k == "retry-eval" else [])
        print(f"   {k}: flavor {fl}, timeout {t} s, cap USD " + format(guard.job_cap_usd(fl, t), ".4f")); print("     argv:", " ".join(argv))
    caps = {k: guard.job_cap_usd("h200", L.PRESETS[k][3]) for k in ("retry-train", "retry-eval")}
    ns = lambda p, launch, conf: AP.Namespace(preset=p, code_sha=sha, args="", tag_suffix="", offline=False, launch=launch, autorecharge_off_confirmed=conf)
    reader = lambda: {"balance_usd": 98.2493, "balances": []}
    msgs = []; out = msgs.append
    st = guard.load_state(L.STATE, E.CAP_USD)
    L.load_state = lambda: json.loads(json.dumps(st))
    rc_dry = L.launch(ns("retry-train", False, "Jerry retry approval (dry run, fake)"), runner=None, reader=reader, out=out)
    rc_ref = L.launch(ns("retry-train", True, "Jerry 2026-12-08 23:50 UK via parent; spend approval 2026-12-09 'Training shot + evidence, cap 110 dollars'"), runner=None, reader=reader, out=out)
    print("   launcher (live balance faked at 98.2493): " + " | ".join(m[:200] for m in msgs if m.startswith(("floor check", "DRY", "REFUSED"))))
    def with_open(cap):
        s2 = json.loads(json.dumps(st)); guard.record_launch(s2, "eff-fake-open", "fakejob", "h200", 1, cap, 98.2493)
        L.load_state = lambda: json.loads(json.dumps(s2)); m = []
        r = L.launch(ns("retry-eval", False, "Jerry retry approval (dry run, fake)"), runner=None, reader=reader, out=m.append); return r, [x[:200] for x in m if x.startswith(("floor check", "REFUSED", "DRY"))]
    r_a, m_a = with_open(46.0); r_b, m_b = with_open(47.0)
    print("   open cap 46.00 + retry-eval cap 5.08 vs floor 46.67:", r_a, m_a); print("   open cap 47.00 + retry-eval cap 5.08 vs floor 46.67:", r_b, m_b)
    pk = WORK / "pack"; rc, so, se = run([str(HERE / "eff_pack.py"), "--out", str(pk), "--allow-dirty"])
    need = ["round2/hf_jobs/eff/eff_retry.py", "round2/hf_jobs/eff/configs/eff-retry-a2.yaml", "round2/pivot/grpo/logp_guard.py", "round2/pivot/grpo/grpo_callbacks.py"]
    present = all(any(pk.rglob("code/*/" + n)) for n in need) or all(any(pk.rglob(n)) for n in need)
    print(f"   local pack (no upload): rc {rc}, retry files present {present}; last line:", (so.strip().splitlines() or ["-"])[-1][:160])
    ok = (abs(caps["retry-train"] - 2.5833) < 0.01 and abs(caps["retry-eval"] - 5.0833) < 0.01 and rc_dry == 0 and rc_ref == 3 and any("retry" in m and "REFUSED" in m for m in msgs)
          and r_a == 0 and r_b == 3 and rc == 0 and present and L.PRESETS["retry-train"][3] == 1800 and L.PRESETS["retry-eval"][3] == 3600)
    step("6 job spec", ok, f"train 1800 s cap USD {caps['retry-train']:.2f}, eval 3600 s cap USD {caps['retry-eval']:.2f}; launcher refuses without a retry approval and when open caps push balance below the 46.67 floor; pack contains the retry files")


if __name__ == "__main__":
    g = s1_groups(); s2_config(g); s3_guard(); s4_prefilter(); s5_earlystop(); s6_jobspec()
    print("EFF_RETRY_DRYRUN_OK" if ok_all else "EFF_RETRY_DRYRUN_FAIL"); sys.exit(0 if ok_all else 1)

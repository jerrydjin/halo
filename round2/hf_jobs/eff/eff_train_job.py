#!/usr/bin/env python3
"""Efficiency shot, stage 3 (prereg section 2.3), run INSIDE an HF job on public.ecr.aws/whitecircle/halo:hopper-1.3.0:
  1. check the raw rows / meta against eff_groups_raw_expect.json (sha256, rows, steps; refuse if the builder said stop);
  2. pre-render them with the stock renderer + equivalence check (build_a2_groups.stock_render: Halo's render_offline_grpo_row, Mini tokenizer);
  3. config: --config with max_steps = expect.steps (or --max-steps), output_dir under --out (mirrored to the bucket by sync_run.py);
     resume: checkpoint-* dirs found under --resume-from (a previous run's mirrored ckpt dir) are copied in and resume_from_checkpoint=true;
  4. forced_stop_train/fs_stage.run_fs (fs_offline_grpo.py wrapper, init adapter = ckpt-50, health gate eff_health_gate.yaml, deadline stop);
  5. the efficiency health verdict: grpo_health_verdict with max 80 s/step (32 groups), 120 GiB, min_steps min(20, steps).
--smoke-resume N: run to step N first, then a second run_fs call resumes to max_steps (the smoke's resume test).
--plan-only: steps 1 and 3 without rendering or training (CPU dry run).
RETRY (round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md): --prerendered DIR (eff_retry_groups.jsonl + eff_retry_expect.json built on the box by eff_retry.py) replaces
steps 1-2 (sha256 / row / EOS-string check, no render); --logp-guard-floor F --logp-guard-window W export EFF_LOGP_GUARD_* so grpo_callbacks installs logp_guard
(rolling mean token log-prob < F over W logged steps -> stop + save + clean exit, LOGP_GUARD_HIT); afterwards retry_prefilter.json lists the checkpoints that
pass the pre-filter (--prefilter-floor, same window) with the eval arm arguments."""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; CODE = HERE.parents[2]; PIVOT = CODE / "round2" / "pivot"
FS = PIVOT / "forced_stop_train"
sys.path[:0] = [str(HERE), str(PIVOT / "grpo_a2"), str(FS), str(PIVOT / "grpo"), str(PIVOT / "modal")]
MAX_S, MAX_GIB = 80.0, 120.0


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def check_inputs(raw, meta, expect):
    exp = json.loads(Path(expect).read_text())
    rep = {"expect": exp, "raw_sha256": sha256_file(raw), "meta_sha256": sha256_file(meta), "rows": sum(1 for _ in open(raw))}
    errs = []
    if rep["raw_sha256"] != exp["raw_sha256"]: errs.append("raw sha256 mismatch")
    if rep["meta_sha256"] != exp["meta_sha256"]: errs.append("meta sha256 mismatch")
    if rep["rows"] != exp["rows"]: errs.append("row count mismatch")
    if exp.get("stop"): errs.append("builder plan says STOP (fewer than 32 x 200 rows)")
    rep["errors"] = errs; rep["ok"] = not errs
    return rep


def find_checkpoints(d):
    p = Path(d) if d else None
    if not p or not p.is_dir(): return []
    cks = [c for c in p.glob("checkpoint-*") if c.is_dir() and (c / "adapter_config.json").is_file() and (c / "trainer_state.json").is_file()]
    return sorted(cks, key=lambda c: int(c.name.split("-")[1]))


def write_config(src, dst, max_steps, resume):
    import yaml
    c = yaml.safe_load(Path(src).read_text())
    c["max_steps"] = int(max_steps)
    if resume: c["resume_from_checkpoint"] = True
    Path(dst).write_text(yaml.safe_dump(c, sort_keys=False)); return c


def repo_root():
    for c in (os.environ.get("PIVOT_REPO_ROOT"), "/workspace", str(CODE)):
        if c and (Path(c) / "scripts/training/grpo/offline.py").is_file(): return c
    raise FileNotFoundError("scripts/training/grpo/offline.py not found")


SMOKE_IGNORED = ("no loss-down and no logp-gap-up trend", "only ")


def health(out_dir, steps, smoke=False):
    """grpo_health_verdict at 80 s/step / 120 GiB / min_steps min(20, steps). Smoke (2 + 2 steps): the trend and min-steps reasons are
    reported but do not fail it (too few steps to show a trend); finite loss, s/step and memory still do."""
    import grpo_callbacks as C
    mp = Path(out_dir) / "grpo_metrics.json"
    met = json.loads(mp.read_text()) if mp.is_file() else {}
    if not met: return {"ok": False, "reasons": ["no metrics"]}
    h = C.grpo_health_verdict(met, max_s=MAX_S, max_gib=MAX_GIB, min_steps=min(20, steps))
    if smoke:
        h["smoke_ignored"] = [r for r in h["reasons"] if r.startswith(SMOKE_IGNORED)]
        h["reasons"] = [r for r in h["reasons"] if not r.startswith(SMOKE_IGNORED)]; h["ok"] = not h["reasons"]
    return h


def train_once(a, launch, data, cfg_src, max_steps, init_adapter, tag):
    import fs_stage as S
    if a.logp_guard_floor is not None:
        os.environ["EFF_LOGP_GUARD_FLOOR"] = str(a.logp_guard_floor); os.environ["EFF_LOGP_GUARD_WINDOW"] = str(a.logp_guard_window)
    ck = Path(a.out) / "ckpt"; ck.mkdir(parents=True, exist_ok=True)
    resume = bool(find_checkpoints(ck))
    cfg = Path(a.out) / f"config_{tag}.yaml"; write_config(cfg_src, cfg, max_steps, resume)
    root = repo_root(); os.environ["PIVOT_REPO_ROOT"] = root
    res = S.run_fs(launch, a.timeout_s, a.timeout_s - 60, data=str(data), cfg_src=str(cfg), cfg_dst=str(Path(a.out) / f"run_{tag}.yaml"),
                   out_dir=str(Path(a.out) / f"train_{tag}"), ckpt=str(ck), wrapper=str(FS / "fs_offline_grpo.py"), volume=None,
                   gate_cfg=str(HERE / "configs" / "eff_health_gate.yaml"), cwd=root, init_adapter=init_adapter)
    res["resumed"] = resume
    res["eff_health"] = health(Path(a.out) / f"train_{tag}", max_steps, smoke=bool(a.smoke_resume))
    rc_ok = res.get("rc") == 0 and res.get("adapter") and not res.get("deadline_kill") and bool(res.get("init_adapter_line"))
    hit = Path(a.out) / f"train_{tag}" / "LOGP_GUARD_HIT"
    res["logp_guard_hit"] = json.loads(hit.read_text()) if hit.is_file() else None
    res["eff_verdict"] = ("GATE_ABORT" if res.get("rc") == 2 else "LOGP_GUARD_STOP" if rc_ok and res["logp_guard_hit"] else
                          "TRAINED_HEALTHY" if rc_ok and res["eff_health"]["ok"] else "TRAINED_UNHEALTHY" if rc_ok else "FAILED")
    (Path(a.out) / f"result_{tag}.json").write_text(json.dumps(res, indent=1))
    return res


def retry_prefilter(out, window, floor):
    """eff_retry.prefilter_report over out/train_main/grpo_metrics.json and the checkpoint dirs under out/ckpt (+ the guard record, if any)."""
    import eff_retry as R
    met = Path(out) / "train_main" / "grpo_metrics.json"; logs = json.loads(met.read_text()).get("logs", []) if met.is_file() else []
    rep = R.prefilter_report(logs, [int(c.name.split("-")[1]) for c in find_checkpoints(Path(out) / "ckpt")], os.environ.get("EFF_OUT_REMOTE", "<OUT_REMOTE>"), window, floor)
    hit = Path(out) / "train_main" / "LOGP_GUARD_HIT"
    rep["logp_guard_hit"] = json.loads(hit.read_text()) if hit.is_file() else None
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-dir", default=None, help="dir with eff_groups_raw.jsonl, eff_groups_meta.jsonl, eff_groups_raw_expect.json")
    ap.add_argument("--prerendered", default=None, help="retry: dir with eff_retry_groups.jsonl + eff_retry_expect.json (already rendered; no render step)")
    ap.add_argument("--logp-guard-floor", type=float, default=None); ap.add_argument("--logp-guard-window", type=int, default=5)
    ap.add_argument("--prefilter-floor", type=float, default=None)
    ap.add_argument("--config", default=str(HERE / "configs" / "eff-grpo-from-ckpt50.yaml"))
    ap.add_argument("--adapter", default="/bucket/adapter/ckpt50"); ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--timeout-s", type=int, required=True); ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume-from", default=None, help="a previous run's mirrored ckpt dir (bucket) to resume from")
    ap.add_argument("--smoke-resume", type=int, default=None); ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    launch = float(os.environ.get("EFF_JOB_START") or time.time())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assert bool(a.groups_dir) != bool(a.prerendered), "exactly one of --groups-dir / --prerendered"
    if a.prerendered:
        import eff_retry as R
        g = Path(a.prerendered); chk = R.check_retry_inputs(g / "eff_retry_groups.jsonl", g / "eff_retry_expect.json")
    else:
        g = Path(a.groups_dir); chk = check_inputs(g / "eff_groups_raw.jsonl", g / "eff_groups_meta.jsonl", g / "eff_groups_raw_expect.json")
    steps = a.max_steps or chk["expect"]["steps"]
    plan = {"inputs": chk, "max_steps": steps, "config": a.config, "resume_from": a.resume_from,
            "resume_checkpoints": [c.name for c in find_checkpoints(a.resume_from)], "smoke_resume": a.smoke_resume}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    if not chk["ok"]:
        print("EFF_TRAIN REFUSED", chk["errors"]); return 2
    if a.plan_only:
        import yaml
        c = write_config(a.config, out / "config_plan.yaml", steps, bool(plan["resume_checkpoints"]))
        print("EFF_TRAIN_PLAN_OK", json.dumps({"rows": chk["rows"], "max_steps": steps, "grad_accum": c["gradient_accumulation_steps"], "lr": c["learning_rate"],
                                               "rows_needed": steps * c["gradient_accumulation_steps"], "save_steps": c["save_steps"]}))
        return 0
    work = Path("/tmp/effwork"); work.mkdir(parents=True, exist_ok=True)
    init = work / "ckpt50"
    if not init.is_dir(): shutil.copytree(a.adapter, init)
    if plan["resume_checkpoints"]:
        for c in find_checkpoints(a.resume_from): shutil.copytree(c, out / "ckpt" / c.name, dirs_exist_ok=True)
    if a.prerendered:
        data = out / "data" / "eff_groups.jsonl"; data.parent.mkdir(exist_ok=True); shutil.copyfile(g / "eff_retry_groups.jsonl", data)
        (out / "render.json").write_text(json.dumps({"ok": True, "prerendered": True, "sha256": sha256_file(data), "rows": chk["rows"]}, indent=1))
    else:
        import build_a2_groups as BA
        rows = [json.loads(l) for l in open(g / "eff_groups_raw.jsonl")]; meta = [json.loads(l) for l in open(g / "eff_groups_meta.jsonl")]
        t0 = time.time(); pre, eq = BA.stock_render(rows, meta)
        data = out / "data" / "eff_groups.jsonl"; data.parent.mkdir(exist_ok=True); BA.write_jsonl(data, pre)
        rend = {"ok": bool(eq["ok"]), "secs": round(time.time() - t0, 1), "sha256": sha256_file(data), "rows": len(pre),
                "equivalence": {k: eq.get(k) for k in ("ok", "n", "max_prompt_tokens", "max_completion_tokens") if k in eq}}
        (out / "render.json").write_text(json.dumps(rend, indent=1))
        if not eq["ok"]:
            print("EFF_TRAIN STOP_render_equivalence", eq); return 3
    results = {}
    if a.smoke_resume:
        results["part1"] = train_once(a, launch, data, a.config, a.smoke_resume, str(init), "part1")
        if results["part1"]["eff_verdict"] == "FAILED":
            print("EFF_TRAIN part1 FAILED"); return 4
    results["main"] = train_once(a, launch, data, a.config, steps, str(init), "main")
    summ = {k: {"verdict": v.get("verdict"), "eff_verdict": v["eff_verdict"], "resumed": v["resumed"], "adapter": v.get("adapter"),
                "health": {x: v["eff_health"].get(x) for x in ("ok", "reasons", "mean_s_per_step", "peak_mem_gib", "n_logged_steps")}} for k, v in results.items()}
    (out / "EFF_TRAIN_SUMMARY.json").write_text(json.dumps(summ, indent=1))
    print("EFF_TRAIN", json.dumps(summ))
    if a.prefilter_floor is not None:
        pf = retry_prefilter(out, a.logp_guard_window, a.prefilter_floor); (out / "retry_prefilter.json").write_text(json.dumps(pf, indent=1))
        print("EFF_RETRY_PREFILTER", json.dumps({"pass": pf["eval_arm_names"], "skipped": pf["skipped"], "guard_hit": bool(pf["logp_guard_hit"])}))
    return 0 if results["main"]["eff_verdict"] in ("TRAINED_HEALTHY", "LOGP_GUARD_STOP") else 5


if __name__ == "__main__":
    sys.exit(main())

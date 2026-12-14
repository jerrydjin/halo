"""Probe / sampling stage body (vLLM). Importable and CPU-testable: `start_server` and `base_url` can be injected (the local test injects a fake
completions server; the container uses launch_vllm). No Modal import here."""
import json, os, sys, threading, time
from pathlib import Path
import pivot_modal_lib as L


def run_stage(cfg, launch, volume=None, start_server=None, base_url=None, out_root="/mnt/halo/pivot", tokdir=None, exit_fn=None):
    t_fn = time.time(); name = cfg["name"]
    deadline_end = min(launch + cfg["dl"] - 12, t_fn + cfg["fn_timeout"] - 12)
    out = Path(out_root) / name; out.mkdir(parents=True, exist_ok=True)
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    import pivot_sample as ps, pivot_items as pi, pivot_filter as pf
    res = {"stage": name, "boot_s_since_launch": round(t_fn - launch, 1), "cfg": {k: v for k, v in cfg.items()}}
    proc = logf = None
    try:
        url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
        if start_server is None: proc, logf = L.launch_vllm(str(out / "vllm.log"))
        else: proc, logf = start_server(str(out / "vllm.log"))
        ready = L.wait_ready(proc, url, min(launch + cfg["p0_s"], deadline_end)); res["server_ready_since_launch"] = round(time.time() - launch, 1) if ready else None
        res["P0_server_ready"] = ready
        if not ready:
            res.update(verdict="STOP_P0_server_not_ready", vllm_log_tail=L.tail(str(out / "vllm.log"), 60), proc_rc=(proc.poll() if proc else None))
            (out / "result.json").write_text(json.dumps(res, indent=1)); return res
        rend = ps.Renderer(tokdir or str(Path(__file__).resolve().parent.parent / "tok")); cl = ps.Client(url)
        chk = cl.complete(rend.ids("Say hi."), 1, max_tokens=8); res["first_completion"] = {k: chk[k] for k in ("finish_reason", "n_tokens")}
        if chk["finish_reason"] == "error":
            res.update(verdict="STOP_P0_first_completion_failed", vllm_log_tail=L.tail(str(out / "vllm.log"), 60), err=chk.get("error"))
            (out / "result.json").write_text(json.dumps(res, indent=1)); return res
        items = pi.build_pool(cfg["pool"], cfg["n_items"]); by_id = {i["id"]: i for i in items}
        sp = out / "samples.jsonl"; fp = out / "full.jsonl"; sp.touch(); fp.touch()
        rc = pf.RunningCount(); stop_ev = threading.Event()
        if cfg.get("preseed"):                                       # probe records already count toward the 300 (declared in the prereg)
            pp = Path(out_root) / cfg["preseed"] / "samples.jsonl"
            if pp.exists():
                g = {}
                for l in pp.read_text().splitlines():
                    r = json.loads(l); g.setdefault(r["id"], []).append(r)
                pitems = {i["id"]: i for i in pi.build_pool("probe", 40)}
                for iid, rs in g.items():
                    if iid in pitems and len(rs) == cfg["k"]: rc.add(pitems[iid], rs)
                res["preseeded_counted"] = rc.counted()
        sdl = deadline_end - 30
        def on_item(it, rs, stop):
            rc.add(it, rs)
            if cfg.get("adaptive") and rc.met(): stop.set()
        box = {}
        n_full = cfg["n_full"]
        if cfg.get("full_gate_from"):                                # sampling includes FULL only if the probe's P6 allowed it
            try: n_full = cfg["n_full"] if json.loads((Path(out_root) / cfg["full_gate_from"] / "result.json").read_text())["gates"]["P6_full_task_info"]["include_full_in_sampling"] else 0
            except Exception: n_full = 0
        res["n_full_used"] = n_full
        def do_full():
            ft = pi.full_targets(cfg["full_pool"], n_full) if cfg.get("full_pool") and n_full else []
            if ft: box["full"] = ps.sample_full(ft, cfg["k"], cl, rend, ps.Sink(str(fp)), concurrency=cfg["concurrency"] // 2, deadline=sdl)
        th = threading.Thread(target=do_full); th.start()
        t0 = time.time()
        stats = ps.sample_items(items, cfg["k"], cl, rend, ps.Sink(str(sp)), concurrency=cfg["concurrency"], deadline=sdl, on_item=on_item, stop_event=stop_ev)
        th.join(max(1.0, sdl - time.time())); stats["full"] = box.get("full")
        res["sampling"] = {k: v for k, v in stats.items() if k != "progress"}; res["progress"] = stats["progress"]; res["counted_running"] = rc.counted()
        # merged filter (probe + sample records when preseeded)
        recs = sp.read_text().splitlines(); frecs = fp.read_text().splitlines(); allitems = dict(by_id)
        if cfg.get("preseed"):
            pp = Path(out_root) / cfg["preseed"]
            recs = (pp / "samples.jsonl").read_text().splitlines() + recs if (pp / "samples.jsonl").exists() else recs
            frecs = ((pp / "full.jsonl").read_text().splitlines() if (pp / "full.jsonl").exists() else []) + frecs
            allitems.update({i["id"]: i for i in pi.build_pool("probe", 40)})
        filt = out / "filtered"; filt.mkdir(exist_ok=True)
        (filt / "merged_samples.jsonl").write_text("\n".join(recs) + "\n"); (filt / "merged_full.jsonl").write_text("\n".join(frecs) + ("\n" if frecs else ""))
        rep = pf.filter_file(str(filt / "merged_samples.jsonl"), allitems, str(filt), full_path=str(filt / "merged_full.jsonl"))
        inf_recs = [json.loads(l) for l in recs if json.loads(l)["stratum"] in pf.INFORMATIVE]
        stats["mean_tokens_informative"] = round(sum(r["n_tokens"] for r in inf_recs) / max(1, len(inf_recs)), 1)
        res["totals"] = rep["totals"]; res["by_stratum"] = rep["by_stratum"]; res["full_report"] = rep["full"]; res["mean_tokens_informative"] = stats["mean_tokens_informative"]
        if rep["totals"]["stop_rule_300_met"]: (filt / "STOP_RULE_OK").write_text("accepted_total_counted=%d\n" % rep["totals"]["accepted_total_counted"])
        if name == "probe":
            res["gates"] = L.probe_gates(rep, stats, True, rep["full"], pf.projection); res["verdict"] = "GO" if res["gates"]["GO"] else "STOP"
        else:
            res["contamination"] = pf.contamination_check(str(filt / "sft_pivot.jsonl"))
            res["verdict"] = "STOP_RULE_1_MET_TRAINING_ALLOWED" if rep["totals"]["stop_rule_300_met"] else "STOP_RULE_1_NOT_MET_DO_NOT_TRAIN"
        res["deadline_hit"] = bool(stats.get("stopped_by_deadline")); res["since_launch_s"] = round(time.time() - launch, 1)
        (out / "result.json").write_text(json.dumps(res, indent=1)); return res
    finally:
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try: proc.wait(10)
                except Exception: proc.kill()
        except Exception: pass
        if logf: logf.close()
        guard.close()


class _DummyProc:
    def poll(self): return None
    def terminate(self): pass
    def wait(self, t=None): pass


def stage_twin(stage, stages, tokdir, out_root, port, n_items=8):
    """Run the REAL run_stage body for `stage` against the local fake completions server.
    For `sample`, first writes a probe tree so the preseed, full_gate_from and contamination_check branches run
    (the S1 crash was in contamination_check; a probe-only twin would not have caught it)."""
    import json, time
    from pathlib import Path
    import pivot_sample as ps, pivot_items as pi
    rend = ps.Renderer(tokdir)
    srv = ps._fake_server(rend, pi.build_pool("probe", n_items) + pi.build_pool("main", n_items), port)
    start = lambda p: (_DummyProc(), open(p, "w"))
    url = f"http://127.0.0.1:{port}"
    def run(cfg):
        return run_stage(cfg, time.time(), start_server=start, base_url=url, out_root=out_root, tokdir=tokdir, exit_fn=lambda c: None)
    try:
        small = dict(n_items=n_items, n_full=0, concurrency=8, p0_s=30, fn_timeout=170, dl=170, k=4)
        if stage == "probe":
            r = run(dict(stages["probe"], **small, pool="probe", preseed=None))
            return {"ok": bool(r.get("P0_server_ready") and r["sampling"]["requests"] == n_items * 4 and "gates" in r),
                    "path": "probe", "requests": r["sampling"]["requests"], "has_gates": "gates" in r, "verdict": r.get("verdict")}
        pcfg = dict(stages["probe"], **small, pool="probe", preseed=None)
        run(pcfg)
        res_p = Path(out_root) / "probe" / "result.json"
        res = json.loads(res_p.read_text()); res.setdefault("gates", {}).setdefault("P6_full_task_info", {})["include_full_in_sampling"] = True
        res_p.write_text(json.dumps(res))
        r = run(dict(stages["sample"], **small, pool="main", preseed="probe", full_gate_from="probe", adaptive=True))
        return {"ok": bool(r.get("P0_server_ready") and "contamination" in r and r["sampling"]["requests"] == n_items * 4),
                "path": "sample", "requests": r["sampling"]["requests"], "has_contamination": "contamination" in r,
                "contamination": r.get("contamination"), "preseeded_counted": r.get("preseeded_counted"),
                "verdict": r.get("verdict"), "has_gates": "gates" in r}
    except Exception:
        import traceback
        return {"ok": False, "path": stage, "error": traceback.format_exc()[-800:]}
    finally:
        srv.shutdown()

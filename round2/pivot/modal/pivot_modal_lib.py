"""Container-side helpers for the pivot stages (importable on CPU; nothing here talks to Modal or a GPU unless a function is called).
House rules honoured by the callers: hard-coded timeouts, in-container deadline = launch + DL - 12, in-container watchdog thread that
os._exit(2)s at deadline+5, periodic volume.commit(), no retries.  vLLM is started as a subprocess; the sampling client is pivot_sample."""
import json, os, subprocess, sys, threading, time, urllib.request
CODE = "/code"                        # container layout: /code/{interp,hcr,ladder,round2/pivot,...}
VLLM_PORT = 8000
VLLM_CMD = ["vllm", "serve", "thinkingmachines/Inkling-2-Mini", "--revision", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            "--host", "127.0.0.1", "--port", str(VLLM_PORT), "--max-model-len", "8192", "--max-num-seqs", "128",
            "--gpu-memory-utilization", "0.90", "--served-model-name", "thinkingmachines/Inkling-2-Mini"]
# no --reasoning-parser (we want raw text), no DSpark speculator (fewer moving parts; its Hopper kernels are unverified).
ADAPT_CPU_PATHS = [f"{CODE}/interp", f"{CODE}/ladder", f"{CODE}/round2", f"{CODE}/round2/pivot", f"{CODE}/hcr"]


class Guard:
    """periodic volume.commit + hard in-container watchdog."""
    def __init__(self, volume, deadline_end, grace=5.0, exit_fn=None):
        self.stop = threading.Event(); self.vol = volume; self.deadline_end = deadline_end; self.grace = grace; self.exit_fn = exit_fn or os._exit

    def commit(self):
        try:
            if self.vol is not None: self.vol.commit()
        except Exception as e: print("[pivot] commit failed", type(e).__name__, flush=True)

    def start(self):
        def loop():
            while not self.stop.wait(15): self.commit()
        def dog():
            while not self.stop.wait(2):
                if time.time() >= self.deadline_end + self.grace:
                    print("[pivot] in-container watchdog: deadline exceeded, exiting", flush=True); self.commit(); self.exit_fn(2)
        threading.Thread(target=loop, daemon=True).start(); threading.Thread(target=dog, daemon=True).start(); return self

    def close(self): self.stop.set(); self.commit()


def launch_vllm(log_path):
    f = open(log_path, "w"); return subprocess.Popen(VLLM_CMD, stdout=f, stderr=subprocess.STDOUT), f


def wait_ready(proc, base_url, until, poll=3.0):
    """True when /v1/models answers; False if the server died or `until` (epoch s) passed."""
    while time.time() < until:
        if proc is not None and proc.poll() is not None: return False
        try:
            with urllib.request.urlopen(base_url + "/v1/models", timeout=5) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(poll)
    return False


def tail(path, n=60):
    try: return open(path, errors="replace").read().splitlines()[-n:]
    except Exception: return []


def steady_rate(progress, total_tokens, wall_s):
    """measured decode throughput (tok/s): tokens between 20% and 80% of the cumulative-token series; falls back to overall."""
    pts = [(t, c) for t, c in progress if c > 0]
    if len(pts) >= 5 and total_tokens > 0:
        lo = next((p for p in pts if p[1] >= 0.2 * total_tokens), None); hi = next((p for p in reversed(pts) if p[1] <= 0.8 * total_tokens), None)
        if lo and hi and hi[0] > lo[0]: return round((hi[1] - lo[1]) / (hi[0] - lo[0]), 1), "steady_20_80"
    return round(total_tokens / max(1e-9, wall_s), 1), "overall"


def probe_gates(rep, stats, p0_ok, fullrep, projection_fn):
    """Pure function (unit-tested). rep = pivot_filter YIELD_REPORT dict; stats = sample_items stats."""
    g = {"P0_server_ready": bool(p0_ok)}
    l2 = [rep["by_stratum"][s] for s in ("L2-full", "L2-mid") if s in rep["by_stratum"]]
    ns = sum(b["samples"] for b in l2); fin = sum(b["correct_when_finished"][1] for b in l2); ok = sum(b["correct_when_finished"][0] for b in l2)
    g["P1_fidelity"] = {"L2_samples": ns, "L2_finish_rate": round(fin / max(1, ns), 3), "L2_correct_when_finished": [ok, fin], "errors": stats.get("errors", 0),
                        "pass": ns > 0 and fin / ns >= 0.75 and fin > 0 and ok / fin >= 0.75 and stats.get("errors", 0) <= max(1, 0.02 * stats.get("requests", 1))}
    R, how = steady_rate(stats.get("progress", []), stats.get("completion_tokens", 0), stats.get("wall_s", 1))
    g["P2_throughput"] = {"tok_per_s": R, "basis": how, "pass": R >= 1000.0}
    inf = rep["totals"]; y = inf["informative_item_yield"]; sel = inf["informative_selected_len"]
    tok_inf = [b for s, b in rep["by_stratum"].items() if s in ("L3-full", "L3-mid", "L3-mini", "L1-full")]
    n_acc_items = sum(b["items_accepted"] for b in tok_inf)
    mean_tok = stats.get("mean_tokens_informative") or 1900.0
    proj = projection_fn(max(y, 1e-6), mean_tok, max(R, 1.0))
    g["P3_yield_cost"] = {"informative_item_yield": y, "wilson95": inf["informative_item_yield_wilson"], "accepted_items": n_acc_items,
                          "mean_tokens_per_informative_row": mean_tok, "projection_to_240_informative": proj,
                          "pass": n_acc_items >= 3 and proj["items"] <= 2400 and proj["cost_usd"] <= 12.0}
    med = sel.get("median") if sel.get("n") else None
    g["P4_concision"] = {"median_selected_len": med, "n": sel.get("n", 0), "pass": med is not None and med <= 1700}
    g["P5_correlation_info"] = {s: b["candidates_per_item_hist"] for s, b in rep["by_stratum"].items() if s in ("L3-full", "L3-mid", "L3-mini", "L1-full")}
    if fullrep:
        g["P6_full_task_info"] = {"trajectories": fullrep["trajectories"], "candidates": fullrep["candidates"], "include_full_in_sampling": fullrep["candidates"] >= 2}
    g["GO"] = all([g["P0_server_ready"], g["P1_fidelity"]["pass"], g["P2_throughput"]["pass"], g["P3_yield_cost"]["pass"], g["P4_concision"]["pass"]])
    return g


def preflight_report(imports, extra_paths=(), vol="/mnt/halo"):
    """CPU preflight body shared by every stage file. Reports, never raises: interpreter, PATH python, imports (with versions), volume mount,
    GPU absence. ok = all imports import and the volume is mounted."""
    import importlib, shutil
    rep = {"python": sys.version.split()[0], "executable": sys.executable, "which_python": shutil.which("python"), "which_python3": shutil.which("python3"),
           "which_vllm": shutil.which("vllm"), "imports": {}, "paths": {}}
    for m in imports:
        try:
            mod = importlib.import_module(m); rep["imports"][m] = str(getattr(mod, "__version__", "ok"))
        except Exception as e:
            rep["imports"][m] = "FAIL " + repr(e)[:160]
    rep["volume_mounted"] = os.path.isdir(vol) and os.access(vol, os.R_OK)
    try: rep["volume_top"] = sorted(os.listdir(vol))[:12]
    except Exception as e: rep["volume_top"] = repr(e)[:100]
    hub = os.path.join(vol, "hf", "hub")
    try: rep["hf_hub_models"] = sorted(d for d in os.listdir(hub) if d.startswith("models--"))[:12]
    except Exception as e: rep["hf_hub_models"] = repr(e)[:100]
    for p in extra_paths: rep["paths"][p] = os.path.exists(p)
    try:
        import torch; rep["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as e: rep["cuda_available"] = "torch import failed: " + repr(e)[:80]
    rep["ok"] = all(not str(v).startswith("FAIL") for v in rep["imports"].values()) and rep["volume_mounted"] and all(rep["paths"].values())
    return rep


def vllm_cli_has_flags(flags, timeout=50):
    """Every flag we pass to `vllm serve` must be accepted by the installed vLLM (CPU only, no model). Tries, in order: the real parser parsing our exact argv,
    then the help text (`--help=all`, `--help`). Reports diagnostics either way."""
    diag = {}
    argv = [a for a in VLLM_CMD[2:]]
    code = ("import sys\n"
            "try:\n from vllm.utils.argparse_utils import FlexibleArgumentParser\n"
            "except Exception:\n from vllm.utils import FlexibleArgumentParser\n"
            "from vllm.entrypoints.openai.cli_args import make_arg_parser\n"
            "p = make_arg_parser(FlexibleArgumentParser(prog='vllm serve'))\n"
            "a = p.parse_args(%r)\nprint('PARSED_OK', a.model_tag if hasattr(a, 'model_tag') else a.model)\n" % (argv,))
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        diag["parser_rc"] = r.returncode; diag["parser_tail"] = (r.stdout + r.stderr)[-400:]
        if r.returncode == 0 and "PARSED_OK" in r.stdout: return {"ok": True, "method": "real_parser", "diag": diag}
    except Exception as e:
        diag["parser_error"] = repr(e)[:160]
    for h in ("--help=all", "--help"):
        try:
            out = subprocess.run(["vllm", "serve", h], capture_output=True, text=True, timeout=timeout); txt = out.stdout + out.stderr
            missing = [f for f in flags if f not in txt]; diag[h] = {"chars": len(txt), "missing": missing, "head": txt[:200]}
            if not missing: return {"ok": True, "method": h, "diag": diag}
        except Exception as e:
            diag[h] = {"error": repr(e)[:160]}
    # CPU boxes cannot import vllm._C (libcuda is injected only into GPU containers), so the CLI itself cannot run here. Fallback: every flag must exist as an identifier
    # (flag.replace('-', '_')) in the installed vllm package source. Weaker than a real parse; the GPU run's P0 gate remains the final check.
    try:
        import importlib.util
        root = os.path.dirname(importlib.util.find_spec("vllm").origin); found = static_flag_grep(flags, root); diag["static_missing"] = found
        return {"ok": not found, "method": "static_source_grep", "diag": diag}
    except Exception as e:
        diag["static_error"] = repr(e)[:160]; return {"ok": False, "diag": diag}


def static_flag_grep(flags, root):
    """Return flags whose identifier form does not appear in any .py file under root."""
    want = {f: f.lstrip("-").replace("-", "_") for f in flags if f.startswith("--")}; left = dict(want)
    for dp, _, fs in os.walk(root):
        for fn in fs:
            if fn.endswith(".py") and left:
                try: txt = open(os.path.join(dp, fn), errors="ignore").read()
                except OSError: continue
                for f in [f for f, ident in left.items() if ident in txt or f in txt]: left.pop(f)
        if not left: break
    return sorted(left)

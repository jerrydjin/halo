"""Forced-stop PILOT stage body (vLLM, token-id prompts). Importable and CPU-testable: `start_server` / `base_url` can be injected (a fake completions server is used in the CPU
preflight). No Modal import here. Sampling only: raw samples + vLLM metrics are written to disk; scoring happens on CPU afterwards (pilot_analyze.py).
Per trace (a chain): for each cut (required 1800, 1600 first; optional 1400, 1200, 1000 only while the projected finish is comfortable):
  prompt_ids = prompt_ids + [200001, 200008] + body_ids[:cut] + [200010, 200001, 200004]; one WARM sample first (fills the prefix cache), then the other 3 siblings concurrently.
Concurrency is bounded by the KV cache (112k tokens in S0/S1): PARALLEL chains x ~3.7k tokens."""
import json, os, sys, threading, time, urllib.request, urllib.error, hashlib, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pivot_modal_lib as L

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
HEADER = [200001, 200008]; TRIPLE = [200010, 200001, 200004]
K = 4; MAX_TOKENS = 64; TEMP = 1.0; TOP_P = 1.0


def seed_for(tid, cut, k):
    return int(hashlib.sha256(f"forced-pilot|{tid}|{cut}|{k}".encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


def build_ids(tr, nominal):
    c = next(x for x in tr["cuts"] if x["nominal"] == nominal)
    return tr["prompt_ids"] + HEADER + tr["body_ids"][:c["cut"]] + TRIPLE, c


class Client:
    def __init__(self, base_url, timeout=240, retries=1):
        self.url = base_url.rstrip("/") + "/v1/completions"; self.timeout = timeout; self.retries = retries

    def complete(self, ids, seed):
        body = json.dumps({"model": MODEL_ID, "prompt": ids, "max_tokens": MAX_TOKENS, "temperature": TEMP, "top_p": TOP_P, "seed": int(seed), "skip_special_tokens": False, "stream": False}).encode()
        last = None
        for a in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r: o = json.loads(r.read())
                c = o["choices"][0]
                return {"text": c["text"], "n_tokens": int(o["usage"]["completion_tokens"]), "finish_reason": c["finish_reason"], "finished": c["finish_reason"] == "stop", "prompt_tokens": int(o["usage"]["prompt_tokens"])}
            except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last = e; time.sleep(1.0 + a)
        return {"text": "", "n_tokens": 0, "finish_reason": "error", "finished": False, "prompt_tokens": 0, "error": repr(last)[:200]}


def scrape_metrics(base_url):
    """selected vllm Prometheus counters/gauges, labels kept in the key; {} on failure"""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=4) as r: txt = r.read().decode(errors="replace")
    except Exception: return {}
    keep = ("vllm:prompt_tokens", "vllm:generation_tokens", "vllm:prefix_cache", "vllm:num_requests", "vllm:kv_cache_usage", "vllm:request_success", "vllm:num_preemptions")
    out = {}
    for ln in txt.splitlines():
        if ln.startswith("#") or not ln.startswith(keep): continue
        try: k, v = ln.rsplit(" ", 1); out[k] = float(v)
        except ValueError: pass
    return out


class Sink:
    def __init__(self, path): self.f = open(path, "a", buffering=1); self.lock = threading.Lock(); self.n = 0
    def write(self, rec):
        with self.lock: self.f.write(json.dumps(rec) + "\n"); self.f.flush(); self.n += 1


def run_pilot(cfg, launch, data_path, volume=None, start_server=None, base_url=None, out_root="/mnt/halo/pivot/forced_pilot", exit_fn=None, log=print):
    t_fn = time.time(); deadline_end = min(launch + cfg["dl"] - 12, t_fn + cfg["fn_timeout"] - 12)
    out = Path(out_root); out.mkdir(parents=True, exist_ok=True)
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    res = {"stage": "forced_pilot", "boot_s_since_launch": round(t_fn - launch, 1), "cfg": cfg, "deadline_end_since_launch": round(deadline_end - launch, 1)}
    proc = logf = None; stop_metrics = threading.Event()
    try:
        D = json.load(open(data_path)); traces = D["traces"]; res["data_meta"] = D["meta"]; res["n_traces"] = len(traces)
        url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
        if start_server is None: proc, logf = L.launch_vllm(str(out / "vllm.log"))
        else: proc, logf = start_server(str(out / "vllm.log"))
        ready = L.wait_ready(proc, url, min(launch + cfg["p0_s"], deadline_end)); res["P0_server_ready"] = ready; res["server_ready_since_launch"] = round(time.time() - launch, 1) if ready else None
        if not ready:
            res.update(verdict="STOP_P0_server_not_ready", vllm_log_tail=L.tail(str(out / "vllm.log"), 60), proc_rc=(proc.poll() if proc else None)); (out / "result.json").write_text(json.dumps(res, indent=1)); return res
        cl = Client(url)
        chk = cl.complete(traces[0]["prompt_ids"][:64], 1); res["first_completion"] = {k: chk.get(k) for k in ("finish_reason", "n_tokens", "error")}
        if chk["finish_reason"] == "error":
            res.update(verdict="STOP_P0_first_completion_failed", vllm_log_tail=L.tail(str(out / "vllm.log"), 60)); (out / "result.json").write_text(json.dumps(res, indent=1)); return res
        sink = Sink(str(out / "samples.jsonl")); msink = Sink(str(out / "metrics_series.jsonl")); csink = Sink(str(out / "chains.jsonl"))
        t0 = time.time(); res["sampling_start_since_launch"] = round(t0 - launch, 1); sampling_end = deadline_end - 20
        def mloop():
            while not stop_metrics.wait(cfg.get("metrics_every_s", 3.0)):
                m = scrape_metrics(url)
                if m: msink.write({"t": round(time.time() - t0, 2), "m": m})
        threading.Thread(target=mloop, daemon=True).start()
        queue = collections.deque(traces); qlock = threading.Lock(); state = {"started": 0, "done": 0, "skipped_ext": 0, "optional_off_from": None}; recent = collections.deque(maxlen=24); P = cfg["parallel"]
        n_total = len(traces); sibling_pool = ThreadPoolExecutor(max_workers=3 * P + 2)
        def optional_ok(remaining):
            """comfortable = projected time for everything still queued, WITH optional cuts, is <= 70% of the time left"""
            if len(recent) < min(P, 8): return True
            m = sum(w for w, _ in recent) / len(recent); had_opt = sum(1 for _, o in recent if o) / len(recent); m_opt = m * (1.0 if had_opt >= 0.5 else 1.3)
            return remaining * m_opt / P <= 0.7 * (sampling_end - time.time())
        def ext_ok(remaining_ext):
            if len(recent) < min(P, 8): return True
            m = sum(w for w, _ in recent) / len(recent); return remaining_ext * m / P <= 0.8 * (sampling_end - time.time())
        def do_cut(tr, nominal, cnt_box):
            ids, c = build_ids(tr, nominal); recs = []
            def one(k):
                s = seed_for(tr["tid"], nominal, k); t_s = time.time() - t0; r = cl.complete(ids, s); t_e = time.time() - t0
                rec = {"tid": tr["tid"], "id": tr["id"], "j": tr["j"], "stratum": tr["stratum"], "seed": tr["seed"], "group": tr["group"], "nominal": nominal, "cut": c["cut"], "k": k, "req_seed": s,
                       "req_prompt_len": len(ids), "t_start": round(t_s, 2), "t_end": round(t_e, 2), **r}
                sink.write(rec); return rec
            recs.append(one(0))                                     # warm sample: populates the prefix cache for the 3 siblings
            futs = [sibling_pool.submit(one, k) for k in range(1, K)]; recs += [f.result() for f in futs]
            cnt_box["err"] += sum(1 for r in recs if r["finish_reason"] == "error")
        def worker():
            while True:
                with qlock:
                    if time.time() > sampling_end: state["stopped_by_deadline"] = True; return
                    if not queue: return
                    tr = queue.popleft(); state["started"] += 1; remaining = len(queue)
                    if tr["group"] == "ext":
                        rem_ext = 1 + sum(1 for t in queue if t["group"] == "ext")
                        if not ext_ok(rem_ext): state["skipped_ext"] += 1 + sum(1 for t in queue if t["group"] == "ext"); queue.clear(); state["ext_skipped_at_trace"] = state["started"]; return
                    opt_on = optional_ok(remaining + 1)
                    if not opt_on and state["optional_off_from"] is None: state["optional_off_from"] = state["started"]
                t_c = time.time(); box = {"err": 0}; ran = []
                for nominal in [c["nominal"] for c in tr["cuts"] if c["required"]] + ([c["nominal"] for c in tr["cuts"] if not c["required"]] if opt_on else []):
                    if time.time() > sampling_end: break
                    do_cut(tr, nominal, box); ran.append(nominal)
                w = time.time() - t_c
                with qlock: recent.append((w, bool(opt_on))); state["done"] += 1
                csink.write({"tid": tr["tid"], "group": tr["group"], "cuts_run": ran, "optional_on": bool(opt_on), "wall_s": round(w, 2), "errors": box["err"], "t_end": round(time.time() - t0, 1)})
        threads = [threading.Thread(target=worker) for _ in range(P)]
        for th in threads: th.start()
        for th in threads: th.join()
        stop_metrics.set(); sibling_pool.shutdown(wait=True); m_end = scrape_metrics(url)
        wall = time.time() - t0; res.update(sampling_wall_s=round(wall, 1), samples_written=sink.n, state=dict(state), final_metrics=m_end, since_launch_s=round(time.time() - launch, 1), deadline_hit=bool(state.get("stopped_by_deadline")),
                                           verdict="DONE" if not state.get("stopped_by_deadline") else "STOPPED_BY_DEADLINE")
    except Exception as e:
        res["verdict"] = "EXCEPTION"; res["exception"] = repr(e)[:400]
    finally:
        stop_metrics.set()
        try:
            if proc is not None: proc.terminate()
        except Exception: pass
        guard.close()
        try: (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        except Exception: pass
    return res

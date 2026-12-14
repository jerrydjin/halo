#!/usr/bin/env python3
"""Pivot sampling client: base Inkling-2-Mini via a vLLM OpenAI-compatible server (/v1/completions with prompt TOKEN IDS).
No model is loaded here. CPU-only modes: --dryrun (render prompts with the Mini tokenizer/chat template, count tokens, write
DRYRUN_PROMPTS.md) and --selftest (client + filter against a local FAKE completions server on 127.0.0.1; no model, no external network).

Sampling parameters (frozen in the preregistration): temperature 0.7, top_p 1.0, max_tokens 2048 (ladder/full-task single turn),
reasoning_effort 0.1 chat-template kwarg (same as the ladder runs), skip_special_tokens=false so the raw text has the same
<|message_model|><|content_thinking|>...<|content_text|>...<|end_message|><|content_model_end_sampling|> structure the HF path decodes
(split_resp and the ladder scorers read this). Per-request seed = 10*item_seed + j (ladder items; j=0..k-1), 100*seed + 10*j + round (FULL), recorded in every record.
finished := finish_reason == 'stop' (the server stopped on EOS).  A deadline (epoch seconds) stops submission; finished
requests are already on disk (jsonl, flushed per record)."""
import argparse, concurrent.futures as cf, json, os, sys, threading, time, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ST, "interp"), os.path.join(ST, "ladder"), os.path.join(ST, "round2")]
EFFORT = 0.1
TEMP, TOP_P, MAXTOK, K = 0.7, 1.0, 2048, 4
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"


class Renderer:
    def __init__(self, tokdir):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokdir)

    def text(self, messages):
        msgs = messages if isinstance(messages, list) else [{"role": "user", "content": messages}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=EFFORT)

    def ids(self, messages):
        return self.tok(self.text(messages), add_special_tokens=False)["input_ids"]


class Client:
    def __init__(self, base_url, model=MODEL_ID, timeout=1200, retries=2):
        self.url = base_url.rstrip("/") + "/v1/completions"; self.model = model; self.timeout = timeout; self.retries = retries

    def complete(self, prompt_ids, seed, max_tokens=MAXTOK, temperature=TEMP, top_p=TOP_P):
        body = json.dumps({"model": self.model, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": temperature,
                           "top_p": top_p, "seed": int(seed), "skip_special_tokens": False, "stream": False}).encode()
        last = None
        for a in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r: o = json.loads(r.read())
                c = o["choices"][0]
                return {"text": c["text"], "n_tokens": int(o["usage"]["completion_tokens"]), "finish_reason": c["finish_reason"],
                        "finished": c["finish_reason"] == "stop", "prompt_tokens": int(o["usage"]["prompt_tokens"])}
            except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last = e; time.sleep(1.0 + a)
        return {"text": "", "n_tokens": 0, "finish_reason": "error", "finished": False, "prompt_tokens": 0, "error": repr(last)[:200]}


class Sink:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1); self.lock = threading.Lock(); self.n = 0

    def write(self, rec):
        with self.lock: self.f.write(json.dumps(rec) + "\n"); self.f.flush(); self.n += 1


def sample_items(items, k, client, rend, sink, concurrency=128, deadline=None, log=print, on_item=None, stop_event=None):
    """k samples per ladder item with `concurrency` worker threads pulling (item, j) in submission order (all k requests of an item
    adjacent). on_item(item, recs) is called when the last of an item's k requests returns; it may set stop_event (adaptive stop:
    no NEW requests are started, in-flight ones finish). Records flush to disk as they complete.
    stats['progress'] = [(seconds, cumulative completion tokens)] every ~15 s: the measured throughput series."""
    t0 = time.time(); stop = stop_event or threading.Event()
    st = {"requests": 0, "completion_tokens": 0, "errors": 0, "items_done": 0, "stopped_by_deadline": False, "stopped_by_rule": False, "progress": []}
    lock = threading.Lock(); feed = ((it, j) for it in items for j in range(k)); pending = {}; ids_cache = {}; done_flag = threading.Event()

    def next_job():
        with lock:
            if stop.is_set(): st["stopped_by_rule"] = True; return None
            if deadline and time.time() > deadline: st["stopped_by_deadline"] = True; return None
            try: it, j = next(feed)
            except StopIteration: return None
            if it["id"] not in ids_cache: ids_cache[it["id"]] = rend.ids(it["prompt"])
            return it, j, ids_cache[it["id"]]

    def worker():
        while True:
            job = next_job()
            if job is None: return
            it, j, ids = job
            r = client.complete(ids, 10 * it["seed"] + j)
            rec = {"id": it["id"], "stratum": it["stratum"], "seed": it["seed"], "j": j, "req_seed": 10 * it["seed"] + j, "prompt_tokens": len(ids), **r}
            sink.write(rec)
            with lock:
                st["requests"] += 1; st["completion_tokens"] += r["n_tokens"]; st["errors"] += r["finish_reason"] == "error"
                pending.setdefault(it["id"], []).append(rec)
                fin = len(pending[it["id"]]) == k
                if fin:
                    st["items_done"] += 1
                    if on_item: on_item(it, pending.pop(it["id"]), stop)
                if st["requests"] % 200 == 0:
                    log(f"[sample] {st['requests']} requests, {st['items_done']} items, {time.time() - t0:.0f}s, {st['completion_tokens'] / max(1, time.time() - t0):.0f} tok/s")

    def monitor():
        while not done_flag.wait(15):
            with lock: st["progress"].append((round(time.time() - t0, 1), st["completion_tokens"]))
    threading.Thread(target=monitor, daemon=True).start()
    ths = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in ths: t.start()
    for t in ths: t.join()
    done_flag.set()
    st["wall_s"] = round(time.time() - t0, 1); st["tok_per_s"] = round(st["completion_tokens"] / max(1e-9, st["wall_s"]), 1)
    return st


def sample_full(targets, k, client, rend, sink, concurrency=128, deadline=None, rounds=4, limit=24, log=print, cap=2048):
    """Multi-turn FULL task via interp/loop.run with a vLLM-backed gen(). k independent trajectories per target."""
    from loop import run
    exp = [dict(t, _j=j) for (t, g) in targets for j in range(k)]
    stats = {"completion_tokens": 0, "requests": 0}; lock = threading.Lock(); t0 = time.time()

    def gen(msgs_list, max_new, metas):
        def one(args):
            msgs, (t, env, rnd) = args
            if deadline and time.time() > deadline: return ("", 0, False)
            r = client.complete(rend.ids(msgs), 100 * t["seed"] + 10 * t["_j"] + rnd, max_tokens=max_new)
            with lock: stats["completion_tokens"] += r["n_tokens"]; stats["requests"] += 1
            return (r["text"], r["n_tokens"], r["finished"])
        with cf.ThreadPoolExecutor(concurrency) as ex:
            return list(ex.map(one, zip(msgs_list, metas)))
    recs = run(exp, gen, lambda r, n: cap, log=log, rounds=rounds, limit=limit)
    for t, r in zip(exp, recs):
        r["j"] = t["_j"]; r["id"] = f"pv-FULL-{t['seed']}"; r["stratum"] = "FULL"; sink.write(r)
    stats["wall_s"] = round(time.time() - t0, 1)
    return stats


def dryrun(tokdir, out):
    import pivot_items as pi
    from iprotocol import first_prompt
    rend = Renderer(tokdir); lines = ["# Pivot dry run (CPU only, no model, no network)", "",
        f"Tokenizer/template: `{tokdir}` (Mini revision {MODEL_REVISION}); chat-template kwarg reasoning_effort={EFFORT}.",
        f"Sampling parameters that WOULD be sent: temperature {TEMP}, top_p {TOP_P}, max_tokens {MAXTOK}, k {K}, skip_special_tokens=false, per-request seed 10*item_seed+j.", "",
        "| stratum | seed | id | prompt tokens (rendered, incl. effort system line) | request seeds |", "|---|---|---|---|---|"]
    shown = []
    for stratum in pi.STRATA:
        two = [(s, i) for i, s in enumerate(pi.seeds("probe")) if pi.SCHEDULE[i % 40] == stratum][:2]
        for s, _ in two:
            it = pi.build_item(s, stratum); ids = rend.ids(it["prompt"])
            lines.append(f"| {stratum} | {s} | {it['id']} | {len(ids)} | {[10 * s + j for j in range(K)]} |")
            shown.append((it, ids))
    t, g = pi.full_targets("probe_full", 2)[0]
    fp = first_prompt(t, 24, 4); fids = rend.ids(fp)
    lines.append(f"| FULL (multi-turn, round 0) | {t['seed']} | pv-FULL-{t['seed']} | {len(fids)} | {[100 * t['seed'] + 10 * j for j in range(K)]} (+round 0-4) |")
    lines += ["", "## Rendered text of two items (head 700 chars + tail 300 chars)", ""]
    for it, ids in (shown[0], shown[6]):
        txt = rend.text(it["prompt"])
        lines += [f"### {it['id']} ({len(ids)} tokens)", "```", txt[:700] + "\n...\n" + txt[-300:], "```", ""]
    lines += ["The generation prompt ends with `<|end_message|>`; the model itself emits `<|message_model|><|content_thinking|>...` (same as the HF eval path).", ""]
    open(out, "w").write("\n".join(lines)); print("\n".join(lines[:16])); print("wrote", out)


# ---- local fake server for --selftest (no model) -----------------------------------------------------------------------------------
def _fake_server(rend, items, port):
    import http.server, socketserver, hashlib
    from ladder_score import gold_text, corrupt_text
    by_prompt = {it["prompt"]: it for it in items}
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            o = b'{"data": []}'; self.send_response(200); self.send_header("Content-Length", str(len(o))); self.end_headers(); self.wfile.write(o)
        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            txt = rend.tok.decode(b["prompt"], skip_special_tokens=False)
            it = next((v for p, v in by_prompt.items() if p in txt), None)
            seed = b["seed"]; j = seed % 10
            if it is None: out, fr = "<|message_model|><|content_thinking|>x<|end_message|>", "length"
            elif j == 3: out, fr = gold_text(it)[:200], "length"                       # truncated sample
            elif j == 2: out, fr = (corrupt_text(it, "wrong_gate") or corrupt_text(it, "wrong_feature")), "stop"             # finished but wrong
            else: out, fr = gold_text(it), "stop"
            n = len(rend.tok(out, add_special_tokens=False)["input_ids"]) + (3 * j)
            o = json.dumps({"choices": [{"text": out, "finish_reason": fr}], "usage": {"completion_tokens": n, "prompt_tokens": len(b["prompt"])}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(o))); self.end_headers(); self.wfile.write(o)
    class S(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
    srv = S(("127.0.0.1", port), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv


def selftest(tokdir, tmp):
    import pivot_items as pi, pivot_filter as pf
    rend = Renderer(tokdir); items = pi.build_pool("probe", 40); os.makedirs(tmp, exist_ok=True)
    out = os.path.join(tmp, "samples.jsonl"); open(out, "w").close()
    srv = _fake_server(rend, items + pi.build_pool("main", 400), 18765); cl = Client("http://127.0.0.1:18765")
    st = sample_items(items, K, cl, rend, Sink(out), concurrency=8); print("sampling stats:", {k: v for k, v in st.items() if k != "progress"})
    assert st["requests"] == 160 and st["errors"] == 0 and st["items_done"] == 40, st
    # adaptive stop: target 10 counted accepted -> must stop early, keep all in-flight items, never exceed target by more than the in-flight window
    rc = pf.RunningCount(target=10); out2 = os.path.join(tmp, "samples_adaptive.jsonl"); open(out2, "w").close()
    st2 = sample_items(pi.build_pool("main", 400), K, cl, rend, Sink(out2), concurrency=8,
                       on_item=lambda it, rs, stop: (rc.add(it, rs), rc.met() and stop.set()))
    print("adaptive:", {k: v for k, v in st2.items() if k != "progress"}, "counted", rc.counted())
    assert st2["stopped_by_rule"] and 10 <= rc.counted() <= 10 + 8 and st2["items_done"] < 400, (st2, rc.counted())
    # deadline: a deadline in the past starts nothing
    st3 = sample_items(items, K, cl, rend, Sink(os.path.join(tmp, "x.jsonl")), concurrency=4, deadline=time.time() - 1)
    assert st3["requests"] == 0 and st3["stopped_by_deadline"]
    rep = pf.filter_file(out, {it["id"]: it for it in items}, tmp)
    print(json.dumps(rep["by_stratum"], indent=1)[:900]); srv.shutdown()
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dryrun", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tok", default=os.path.join(HERE, "tok")); ap.add_argument("--out", default=os.path.join(HERE, "DRYRUN_PROMPTS.md"))
    a = ap.parse_args()
    if a.dryrun: dryrun(a.tok, a.out)
    elif a.selftest: selftest(a.tok, "/tmp/pivot_selftest")

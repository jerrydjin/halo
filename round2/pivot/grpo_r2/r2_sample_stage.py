"""Round-2 on-policy GRPO sampler: Inkling-2-Mini + ckpt50 on vLLM, either as a LoRA beside the base or as merged weights (merge_adapter.py) served alone
under the same name. Smoke (base vs adapter or merged vs the recorded base log-probs, end-of-thinking, HF agreement, throughput) and sampling bodies.
Pure Python, importable on CPU, no Modal import: `start_server` / `base_url` can be injected (the twins inject a local fake completions server).
The smoke first scores one fixed sequence (hf_ref.json "score") under base and adapter with prompt_logprobs: an adapter vLLM loads but ignores
gives identical per-token log-probs (check `lora_logprobs_differ`); compare_lp.py sets those against the HF/peft scores of hf_score_stage.py.
Records written by run_sample keep the S1 schema that round2/pivot/grpo/build_grpo_dataset.py consumes."""
import hashlib, http.server, json, math, os, re, socketserver, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
sys.path[:0] = [str(PIVOT), str(PIVOT / "modal")]
import pivot_modal_lib as L
import pivot_sample as ps

CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
LORA_NAME = "ckpt50"
MERGED_NAME = LORA_NAME                               # the merged server answers to the adapter's name, so every request body is unchanged
BASE_NAME = "thinkingmachines/Inkling-2-Mini"
MSG_MODEL, CONTENT_TEXT, EOS_MARK, CONTENT_THINKING, END_MSG = (
    "<|message_model|>", "<|content_text|>", "<|content_model_end_sampling|>", "<|content_thinking|>", "<|end_message|>")
END_OF_THINKING = END_MSG + MSG_MODEL + CONTENT_TEXT
S1_RECORD_KEYS = frozenset({"id", "stratum", "seed", "j", "req_seed", "prompt_tokens", "text", "n_tokens", "finish_reason", "finished"})
DEFAULT_TOKDIR = str(PIVOT / "tok")
SAMPLE_TEMPERATURE, SAMPLE_TOP_P, SAMPLE_MAX_TOKENS = 1.0, 1.0, 2048
SAMPLING_PARAMS = {"temperature": SAMPLE_TEMPERATURE, "top_p": SAMPLE_TOP_P, "max_tokens": SAMPLE_MAX_TOKENS, "reasoning_effort": ps.EFFORT}
LP_DIFF_EPS = 1e-3                                    # a per-token |lora - base| log-prob gap above this counts as the adapter acting
REQUEST_TIMEOUT_S = 600.0
REQUEST_MIN_LEFT_S = 10                               # a smoke request is skipped with less than this left before the deadline
SCORE_TIMEOUT_MIN_S = 120.0                           # per-token scoring of a ~2.8k-token sequence: floor of its timeout, capped by the deadline
LEGACY_BASE_KEYS = ("vllm_base_lp_128", "vllm_base_lp")   # vLLM base log-probs an older hf_ref.json recorded for a 128-token continuation
THROUGHPUT_MIN_LEFT_S, THROUGHPUT_MAX_S, THROUGHPUT_CONCURRENCY = 45, 90, 8
DEADLINE_WRITE_LEAD_S = 8                             # the checkpoint writer's last result.json lands this long before deadline_end (watchdog: +5 s)
_clock = time.time                                    # the merged smoke reads time through this (tests drive a fake clock)


class SampleClient(ps.Client):
    """pivot_sample.Client with the round-2 sampling parameters as defaults: sample_items calls complete(ids, seed), which on the
    parent class would sample at pivot_sample.TEMP (0.7). `max_tokens` is the per-request cap of every call (kind a2sample: 4096)."""
    def __init__(self, base_url, max_tokens=SAMPLE_MAX_TOKENS, **kw):
        super().__init__(base_url, **kw); self.max_tokens = int(max_tokens)

    def complete(self, prompt_ids, seed, max_tokens=None, temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P):
        return super().complete(prompt_ids, seed, max_tokens=self.max_tokens if max_tokens is None else max_tokens, temperature=temperature, top_p=top_p)


def vllm_max_model_len(cmd=None):
    """The --max-model-len value of a vLLM command (default L.VLLM_CMD)."""
    cmd = list(L.VLLM_CMD if cmd is None else cmd)
    return int(cmd[cmd.index("--max-model-len") + 1])


def fit_report(prompt_lens, max_tokens, max_model_len):
    """Pure. ok iff the longest prompt plus max_tokens fits the server's context, so no request can be cut by the context instead of the cap."""
    worst = max(prompt_lens) if prompt_lens else 0
    return {"n_prompts": len(prompt_lens), "max_prompt_tokens": worst, "max_tokens": int(max_tokens), "max_model_len": int(max_model_len),
            "headroom": int(max_model_len) - worst - int(max_tokens), "ok": bool(prompt_lens) and worst + int(max_tokens) <= int(max_model_len)}


def vllm_lora_cmd(lora_path=CKPT50, enforce_eager=False):
    """L.VLLM_CMD plus the LoRA flags; returns a new list (L.VLLM_CMD is never mutated)."""
    cmd = list(L.VLLM_CMD) + ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1", "--lora-modules", f"{LORA_NAME}={lora_path}"]
    return cmd + ["--enforce-eager"] if enforce_eager else cmd


def launch_vllm_lora(log_path, enforce_eager, lora_path=CKPT50):
    f = open(log_path, "w")
    return subprocess.Popen(vllm_lora_cmd(lora_path=lora_path, enforce_eager=enforce_eager), stdout=f, stderr=subprocess.STDOUT), f


def vllm_merged_cmd(model_path, port=L.VLLM_PORT, enforce_eager=True):
    """`vllm serve <model_path>` with L.VLLM_CMD's host / max-model-len / max-num-seqs / gpu-memory-utilization flags, --port `port`, no LoRA flags,
    no --revision (a local directory) and --served-model-name MERGED_NAME. L.VLLM_CMD is never mutated."""
    base, out, i = list(L.VLLM_CMD), [], 3
    assert base[:2] == ["vllm", "serve"], base[:2]
    while i < len(base):
        flag, val = base[i], base[i + 1]
        if flag not in ("--revision", "--served-model-name"): out += [flag, str(port) if flag == "--port" else val]
        i += 2
    cmd = ["vllm", "serve", str(model_path)] + out + ["--served-model-name", MERGED_NAME]
    return cmd + ["--enforce-eager"] if enforce_eager else cmd


def launch_vllm_merged(log_path, enforce_eager, model_path):
    f = open(log_path, "w")
    return subprocess.Popen(vllm_merged_cmd(model_path, enforce_eager=enforce_eager), stdout=f, stderr=subprocess.STDOUT), f


def request_timeout(left, n_after, default=REQUEST_TIMEOUT_S):
    """Pure. Timeout for one smoke request with `left` s to the deadline and `n_after` requests still planned after it: min(default, left - 5),
    further cut so each later request keeps REQUEST_MIN_LEFT_S; one slow request then cannot starve the rest. At least 1 s."""
    return max(1.0, min(float(default), left - 5 - REQUEST_MIN_LEFT_S * n_after))


def score_timeout(left, n_after, floor=SCORE_TIMEOUT_MIN_S):
    """Pure. Timeout for one per-token scoring request: request_timeout(left, n_after), raised to `floor` (a long prompt with prompt_logprobs
    must not be cut short by the later requests' reserve) but never past left - 5. At least 1 s."""
    return max(1.0, min(left - 5, max(float(floor), request_timeout(left, n_after))))


def complete(url, model, prompt_ids, seed, max_tokens, temperature, top_p=1.0, logprobs=None, timeout=600):
    """One /v1/completions request on token ids; never raises (any failure -> finish_reason 'error').
    With `logprobs`, adds the first generated token's top logprobs ([token, logprob], best first) and the first 4 generated token strings."""
    body = {"model": model, "prompt": list(prompt_ids), "max_tokens": int(max_tokens), "temperature": float(temperature), "top_p": float(top_p),
            "seed": int(seed), "skip_special_tokens": False, "stream": False}
    if logprobs is not None: body["logprobs"] = int(logprobs)
    try:
        req = urllib.request.Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r: o = json.loads(r.read())
        c = o["choices"][0]
        out = {"text": c["text"], "n_tokens": int(o["usage"]["completion_tokens"]), "finish_reason": c["finish_reason"],
               "finished": c["finish_reason"] == "stop"}
        if logprobs is not None:
            lp = c.get("logprobs") or {}
            top = (lp.get("top_logprobs") or [None])[0] or {}
            out["top_logprobs"] = [[t, float(v)] for t, v in sorted(top.items(), key=lambda kv: -kv[1])]
            out["first_tokens"] = list((lp.get("tokens") or [])[:4])
        return out
    except Exception as e:
        detail = ""
        if isinstance(e, urllib.error.HTTPError):
            try: detail = " " + e.read().decode(errors="replace")[:300]
            except Exception: pass
        return {"text": "", "n_tokens": 0, "finish_reason": "error", "finished": False, "error": (repr(e) + detail)[:400]}


def _entry_logprob(entry, tok):
    """The log-prob of token `tok` in one prompt_logprobs entry ({token id (str or int): {"logprob": x, ...} or x}); None when absent."""
    if not isinstance(entry, dict): return None
    v = entry.get(str(tok), entry.get(tok))
    if isinstance(v, dict): v = v.get("logprob")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def score_logprobs(url, model, prompt_ids, cont_ids, timeout=600):
    """Per-token log-probs of cont_ids after prompt_ids under `model`: one /v1/completions request with prompt = prompt_ids + cont_ids,
    max_tokens 1, temperature 0, prompt_logprobs 0 (vLLM extra). Returns {"lp": [len(cont_ids) floats]} or {"lp": None, "error": reason};
    never raises."""
    seq = list(prompt_ids) + list(cont_ids); n_p = len(prompt_ids)
    body = {"model": model, "prompt": seq, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "skip_special_tokens": False, "stream": False}
    try:
        req = urllib.request.Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r: o = json.loads(r.read())
    except Exception as e:
        detail = ""
        if isinstance(e, urllib.error.HTTPError):
            try: detail = " " + e.read().decode(errors="replace")[:300]
            except Exception: pass
        return {"lp": None, "error": ("request failed: " + repr(e) + detail)[:400]}
    try: pl = o["choices"][0].get("prompt_logprobs")
    except Exception as e: return {"lp": None, "error": f"malformed response: {e!r}"[:400]}
    if not isinstance(pl, list): return {"lp": None, "error": "prompt_logprobs missing from the response (server ignored the parameter?)"}
    if len(pl) != len(seq): return {"lp": None, "error": f"prompt_logprobs has {len(pl)} entries for a {len(seq)}-token prompt"}
    lp = [_entry_logprob(pl[n_p + j], t) for j, t in enumerate(cont_ids)]
    miss = [j for j, v in enumerate(lp) if v is None]
    if miss: return {"lp": None, "error": f"no log-prob for the actual token at {len(miss)} continuation positions (first {miss[:5]})"}
    return {"lp": lp}


def lp_diff_stats(a, b, eps=LP_DIFF_EPS):
    """Pure. mean / max |a - b| and the count of positions with |a - b| > eps, for two equal-length float lists."""
    d = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return {"n": len(d), "mean_abs_diff": sum(d) / len(d) if d else None, "max_abs_diff": max(d) if d else None, "n_gt_eps": sum(x > eps for x in d)}


def lora_logprobs_check(score):
    """Pure. score = smoke_result["score"] or None. Passes when both scorings returned len(cont_ids) log-probs and their mean |diff| > 1e-3."""
    if not score: return {"pass": False, "reason": "no score sequence (hf_ref.json has no 'score')"}
    errs = {m: score.get(f"{m}_error") for m in ("base", "lora") if score.get(f"{m}_error")}
    if errs: return {"pass": False, "reason": "scoring failed: " + "; ".join(f"{m}: {e}" for m, e in errs.items())}
    b, lo, n = score.get("vllm_base_lp"), score.get("vllm_lora_lp"), score.get("n_cont")
    if b is None or lo is None: return {"pass": False, "reason": "scoring not run (deadline or not reached)"}
    if len(b) != n or len(lo) != n: return {"pass": False, "reason": f"expected {n} log-probs per model, got base {len(b)} lora {len(lo)}"}
    st = lp_diff_stats(lo, b); ok = bool(n and st["mean_abs_diff"] > LP_DIFF_EPS)
    return {"pass": ok, **st, **({} if ok else {"reason": f"mean |lora - base| <= {LP_DIFF_EPS}: the adapter is loaded but not applied (ignored)"})}


def _ready(proc, url, until):
    """L.wait_ready, plus one probe when `until` has already passed (a live server is still reported ready)."""
    if L.wait_ready(proc, url, until): return True
    if proc is not None and proc.poll() is not None: return False
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as r: return r.status == 200
    except Exception: return False


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def _stop_server(proc, logf):
    try:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try: proc.wait(10)
            except Exception: proc.kill()
    except Exception: pass
    if logf: logf.close()


def answer_part(text):
    i = text.rfind(CONTENT_TEXT)
    return None if i < 0 else text[i + len(CONTENT_TEXT):]


def sample_features(r):
    ans = answer_part(r["text"])
    return {"finish_reason": r["finish_reason"], "n_tokens": r["n_tokens"], "finished": r["finished"],
            "has_end_of_thinking": END_OF_THINKING in r["text"], "answer_has_claim": ans is not None and "CLAIM" in ans,
            "ends_with_eos_marker": r["text"].endswith(EOS_MARK), **({"error": r["error"]} if "error" in r else {})}


def _ok(r): return r is not None and r.get("finish_reason") != "error"


def merged_reference(ref_score):
    """Pure. The base log-probs a merged smoke sets its merged log-probs against, from hf_ref.json "score": {"ref_base_lp", "ref_base_source",
    "ref_skip_reason"}. "hf_base_lp" when present (any length: merged_lp_check fails a mismatch); else the first LEGACY_BASE_KEYS list whose
    length equals len(cont_ids); else no reference, with the reason the check is skipped."""
    n = len(ref_score.get("cont_ids") or [])
    if isinstance(ref_score.get("hf_base_lp"), list):
        return {"ref_base_lp": ref_score["hf_base_lp"], "ref_base_source": "hf_base_lp", "ref_skip_reason": None}
    seen = {k: len(ref_score[k]) for k in LEGACY_BASE_KEYS if isinstance(ref_score.get(k), list)}
    for k, n_k in seen.items():
        if n_k == n: return {"ref_base_lp": ref_score[k], "ref_base_source": k, "ref_skip_reason": None}
    why = (f"hf_ref.json score has no hf_base_lp, and its legacy base log-probs ({seen}) do not cover the {n}-token continuation" if seen
           else "hf_ref.json score has neither hf_base_lp nor a legacy vllm_base_lp list")
    return {"ref_base_lp": None, "ref_base_source": None, "ref_skip_reason": why}


def merged_lp_check(score):
    """Pure. score = a merged smoke's "score" ({vllm_merged_lp, n_cont} plus merged_reference's keys). Passes when merged and reference hold n_cont
    log-probs and mean |merged - reference| > LP_DIFF_EPS: merged weights identical to the base would give the base's log-probs. With no usable
    reference (ref_skip_reason) the check is skipped: pass True, skipped True, the reason recorded."""
    if not score: return {"pass": False, "reason": "no score sequence (hf_ref.json has no 'score')"}
    if score.get("merged_error"): return {"pass": False, "reason": "scoring failed: merged: " + score["merged_error"]}
    m, b, n, src = score.get("vllm_merged_lp"), score.get("ref_base_lp"), score.get("n_cont"), score.get("ref_base_source")
    if b is None:
        why = score.get("ref_skip_reason")
        return {"pass": True, "skipped": True, "reason": why} if why else {"pass": False, "reason": "no reference base log-probs recorded"}
    if m is None: return {"pass": False, "reason": "scoring not run (deadline or not reached)", "ref_base_source": src}
    if len(m) != n or len(b) != n:
        return {"pass": False, "reason": f"expected {n} log-probs, got merged {len(m)} reference base ({src}) {len(b)}", "ref_base_source": src}
    st = lp_diff_stats(m, b); ok = bool(n and st["mean_abs_diff"] > LP_DIFF_EPS)
    return {"pass": ok, "ref_base_source": src, **st,
            **({} if ok else {"reason": f"mean |merged - {src}| <= {LP_DIFF_EPS}: the served weights act like the base"})}


def smoke_checks(per_prompt, hf_ref, score=None, merged=False):
    """Pure. per_prompt = {id: {"greedy": {"base": complete-dict, "lora": complete-dict}, "sample": sample_features-dict}}; hf_ref = {id: {finished, n_tokens}};
    score = the smoke's "score" record (see lora_logprobs_check). merged=True: greedy holds only {"merged": ...}, and adapter_differs plus
    lora_logprobs_differ (base vs adapter on one server) are replaced by merged_lp_differs (merged_lp_check)."""
    diffs, sane, eot = {}, {}, {}
    for pid, p in per_prompt.items():
        g = p.get("greedy", {}); b, lo = g.get("base"), g.get("lora")
        if _ok(b) and _ok(lo):
            tb, tl = (b.get("top_logprobs") or [[None, None]])[0], (lo.get("top_logprobs") or [[None, None]])[0]
            lp_diff = abs(tb[1] - tl[1]) if tb[1] is not None and tl[1] is not None else None
            diffs[pid] = {"text_differs": b["text"] != lo["text"], "top1_differs": tb[0] != tl[0], "top1_logprob_diff": lp_diff}
            diffs[pid]["differs"] = bool(diffs[pid]["text_differs"] or diffs[pid]["top1_differs"] or (lp_diff is not None and lp_diff > 1e-3))
        for name, r in g.items():
            if r is not None: sane[f"{pid}/{name}"] = _ok(r) and list(r.get("first_tokens") or [])[:2] == [MSG_MODEL, CONTENT_THINKING]
        s = p.get("sample")
        if s is not None and s.get("finished"): eot[pid] = bool(s["has_end_of_thinking"] and s["finish_reason"] == "stop")
    hf = {}
    for pid, ref in (hf_ref or {}).items():
        s = per_prompt.get(pid, {}).get("sample")
        if not s or s.get("finish_reason") == "error":
            hf[pid] = {"agree": False, "reason": "no sample"}; continue
        same = bool(s["finished"]) == bool(ref["finished"]); dn = abs(int(s["n_tokens"]) - int(ref["n_tokens"]))
        hf[pid] = {"agree": same or dn <= 600, "same_finished": same, "abs_dn": dn, "vllm": [s["finished"], s["n_tokens"]], "hf": [ref["finished"], ref["n_tokens"]]}
    n_agree, need = sum(v["agree"] for v in hf.values()), math.ceil(2 * len(hf) / 3)
    c = {} if merged else {"adapter_differs": {"pass": any(d["differs"] for d in diffs.values()), "per_prompt": diffs}}
    c.update({"first_tokens_sane": {"pass": bool(sane) and all(sane.values()), "per_request": sane},
              # a finished sample is required: with none, the end-of-thinking path was never exercised
              "end_of_thinking_handled": {"pass": bool(eot) and all(eot.values()), "n_finished": len(eot), "per_prompt": eot},
              "hf_consistent": {"pass": bool(hf) and n_agree >= need, "agree": n_agree, "need": need, "per_prompt": hf}})
    if merged: c["merged_lp_differs"] = merged_lp_check(score)
    else: c["lora_logprobs_differ"] = lora_logprobs_check(score)
    c["ok"] = all(v["pass"] for v in c.values())
    return c


def throughput_probe(url, prompt_ids, budget_s, concurrency=THROUGHPUT_CONCURRENCY):
    """`concurrency` sampled requests at once (T 1.0, top_p 1.0, max_tokens 2048, seeds 5000 + i, prompts cycled), each with timeout budget_s;
    waits at most budget_s + 5 s. A request still running then counts as started, not finished, and adds no tokens. Never raises."""
    rs, t0 = [None] * concurrency, time.time()

    def one(i):
        rs[i] = complete(url, MERGED_NAME, prompt_ids[i % len(prompt_ids)], 5000 + i, SAMPLE_MAX_TOKENS, SAMPLE_TEMPERATURE, SAMPLE_TOP_P,
                         timeout=budget_s)
    ths = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(concurrency)]
    for t in ths: t.start()
    for t in ths: t.join(max(0.0, t0 + budget_s + 5 - time.time()))
    wall = time.time() - t0
    done = [r for r in rs if r is not None and r["finish_reason"] != "error"]
    toks = sum(r["n_tokens"] for r in done)
    return {"n_started": concurrency, "n_finished": len(done), "completion_tokens": toks, "wall_s": round(wall, 2),
            "tok_per_s": round(toks / wall, 1) if wall > 0 else None, "budget_s": round(budget_s, 1),
            "finish_reasons": _count("running" if r is None else r["finish_reason"] for r in rs)}


def run_smoke(launch, fn_timeout, dl, volume, prompts, hf_ref, out_dir, start_server=None, base_url=None, tokdir=None, exit_fn=None, score=None,
              lora_path=CKPT50, adapter_conversion=None, merged_path=None):
    """First the per-token scoring of `score` ({id, prompt_ids, cont_ids}) under base and ckpt50, then base vs ckpt50 greedy probes and one T=1
    adapter sample per prompt; smoke_result.json is flushed after every request. vLLM serves the adapter at `lora_path`; `adapter_conversion`
    (convert_adapter.convert's report) is recorded as is. With `merged_path`, run_smoke_merged instead."""
    if merged_path is not None:
        return run_smoke_merged(launch, fn_timeout, dl, volume, prompts, hf_ref, out_dir, merged_path, start_server=start_server, base_url=base_url,
                                tokdir=tokdir, exit_fn=exit_fn, score=score, adapter_conversion=adapter_conversion)
    t_fn = time.time()
    deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); logp = out / "vllm.log"; rp = out / "smoke_result.json"
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    res = {"kind": "smoke", "boot_s_since_launch": round(t_fn - launch, 1), "deadline_end": deadline_end, "requests": 0, "skipped": [], "per_prompt": {},
           "lora_path": lora_path, **({"adapter_conversion": adapter_conversion} if adapter_conversion is not None else {})}
    per = res["per_prompt"]; proc = logf = None
    if score:
        res["score"] = {"id": score.get("id"), "n_prompt": len(score["prompt_ids"]), "n_cont": len(score["cont_ids"]), "vllm_base_lp": None, "vllm_lora_lp": None}

    def flush():
        res["checks"] = smoke_checks(per, hf_ref, res.get("score")); res["ok"] = res["checks"]["ok"]; res["since_launch_s"] = round(time.time() - launch, 1)
        _write_json(rp, res)
    try:
        url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
        proc, logf = start_server(str(logp)) if start_server else launch_vllm_lora(str(logp), enforce_eager=True, lora_path=lora_path)
        ready = _ready(proc, url, deadline_end - 40)
        res["server_ready_since_launch"] = round(time.time() - launch, 1) if ready else None
        if not ready:
            res.update(verdict="STOP_server_not_ready", proc_rc=proc.poll() if proc else None)
        else:
            n_planned = (2 if score else 0) + 3 * len(prompts)
            for i, (key, model) in enumerate((("base", BASE_NAME), ("lora", LORA_NAME)) if score else ()):
                left = deadline_end - time.time()
                if left < REQUEST_MIN_LEFT_S:
                    res["skipped"].append(f"score/{key}"); continue
                s = score_logprobs(url, model, score["prompt_ids"], score["cont_ids"], timeout=score_timeout(left, n_planned - i - 1))
                res["requests"] += 1
                res["score"][f"vllm_{key}_lp"] = s["lp"]
                if "error" in s: res["score"][f"{key}_error"] = s["error"]
                flush()
            rend = ps.Renderer(tokdir or DEFAULT_TOKDIR)
            plan = []
            for i, p in enumerate(prompts):
                ids = rend.ids(p["prompt"]); per[p["id"]] = {"prompt_tokens": len(ids), "greedy": {}}
                plan += [(p["id"], ids, "greedy", "base", BASE_NAME, dict(seed=0, max_tokens=48, temperature=0.0, logprobs=5)),
                         (p["id"], ids, "greedy", "lora", LORA_NAME, dict(seed=0, max_tokens=48, temperature=0.0, logprobs=5)),
                         (p["id"], ids, "sample", None, LORA_NAME, dict(seed=1000 + i, max_tokens=2048, temperature=1.0, top_p=1.0))]
            for j, (pid, ids, what, name, model, kw) in enumerate(plan):
                left = deadline_end - time.time()
                if left < REQUEST_MIN_LEFT_S:
                    res["skipped"].append(f"{pid}/{what}/{name or 'lora'}"); continue
                r = complete(url, model, ids, timeout=request_timeout(left, len(plan) - j - 1), **kw); res["requests"] += 1
                if what == "greedy": per[pid]["greedy"][name] = r
                else: per[pid]["sample"] = sample_features(r)
                flush()
            res["verdict"] = "DONE" if not res["skipped"] else "DEADLINE_SKIPPED"
        flush()
        if not res["ok"]: res["vllm_log_tail"] = L.tail(str(logp), 60); _write_json(rp, res)
        return res
    finally:
        _stop_server(proc, logf); guard.close()


def run_smoke_merged(launch, fn_timeout, dl, volume, prompts, hf_ref, out_dir, merged_path, start_server=None, base_url=None, tokdir=None,
                     exit_fn=None, score=None, adapter_conversion=None):
    """Merged-weights smoke: vLLM serves `merged_path` as MERGED_NAME only (no base model on the server). (a) scores `score` under ckpt50
    (score["vllm_merged_lp"], set against merged_reference(score): hf_ref.json's hf_base_lp, else a legacy base list of the same length); (b) per prompt one greedy probe, then one T=1 sample
    each, with the smoke checks minus adapter_differs plus merged_lp_differs; (c) with >= THROUGHPUT_MIN_LEFT_S left, throughput_probe for
    min(left - 20, THROUGHPUT_MAX_S) s into result["throughput"] (never part of ok). Every request's timeout is request_timeout(left, n_after),
    the scoring request's score_timeout(left, n_after)."""
    t_fn = _clock()
    deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); logp = out / "vllm.log"; rp = out / "smoke_result.json"
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    res = {"kind": "smoke", "mode": "merged", "merged_path": str(merged_path), "boot_s_since_launch": round(t_fn - launch, 1), "deadline_end": deadline_end,
           "requests": 0, "skipped": [], "per_prompt": {}, **({"adapter_conversion": adapter_conversion} if adapter_conversion is not None else {})}
    per = res["per_prompt"]; proc = logf = None
    if score:
        res["score"] = {"id": score.get("id"), "n_prompt": len(score["prompt_ids"]), "n_cont": len(score["cont_ids"]), "vllm_merged_lp": None,
                        **merged_reference(score)}

    def flush():
        res["checks"] = smoke_checks(per, hf_ref, res.get("score"), merged=True); res["ok"] = res["checks"]["ok"]
        res["since_launch_s"] = round(_clock() - launch, 1); _write_json(rp, res)
    try:
        url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
        proc, logf = start_server(str(logp)) if start_server else launch_vllm_merged(str(logp), enforce_eager=True, model_path=merged_path)
        ready = _ready(proc, url, deadline_end - 40)
        res["server_ready_since_launch"] = round(_clock() - launch, 1) if ready else None
        if not ready:
            res.update(verdict="STOP_server_not_ready", proc_rc=proc.poll() if proc else None)
        else:
            rend = ps.Renderer(tokdir or DEFAULT_TOKDIR); ids = {}
            for p in prompts:
                ids[p["id"]] = rend.ids(p["prompt"]); per[p["id"]] = {"prompt_tokens": len(ids[p["id"]]), "greedy": {}}
            # greedy probes are short and go first; the long T=1 samples follow
            plan = ([("score", None, None)] if score else []) + [("greedy", p["id"], dict(seed=0, max_tokens=48, temperature=0.0, logprobs=5))
                                                                  for p in prompts]
            plan += [("sample", p["id"], dict(seed=1000 + i, max_tokens=2048, temperature=1.0, top_p=1.0)) for i, p in enumerate(prompts)]
            for j, (what, pid, kw) in enumerate(plan):
                left = deadline_end - _clock()
                if left < REQUEST_MIN_LEFT_S:
                    res["skipped"].append("score/merged" if what == "score" else f"{pid}/{what}/merged"); continue
                to = (score_timeout if what == "score" else request_timeout)(left, len(plan) - j - 1)
                if what == "score":
                    s = score_logprobs(url, MERGED_NAME, score["prompt_ids"], score["cont_ids"], timeout=to)
                    res["score"]["vllm_merged_lp"] = s["lp"]
                    if "error" in s: res["score"]["merged_error"] = s["error"]
                else:
                    r = complete(url, MERGED_NAME, ids[pid], timeout=to, **kw)
                    if what == "greedy": per[pid]["greedy"]["merged"] = r
                    else: per[pid]["sample"] = sample_features(r)
                res["requests"] += 1; flush()
            left = deadline_end - _clock()
            if left >= THROUGHPUT_MIN_LEFT_S and ids:
                res["throughput"] = throughput_probe(url, list(ids.values()), min(left - 20, THROUGHPUT_MAX_S))
            else:
                res["throughput"] = {"skipped": f"{left:.0f} s left < {THROUGHPUT_MIN_LEFT_S} s" if ids else "no prompts"}
            res["verdict"] = "DONE" if not res["skipped"] else "DEADLINE_SKIPPED"
        flush()
        if not res["ok"]: res["vllm_log_tail"] = L.tail(str(logp), 60); _write_json(rp, res)
        return res
    finally:
        _stop_server(proc, logf); guard.close()


def read_seeds(path):
    """r2_seeds.json -> its items list. Raises ValueError when the stored sha256 is not sha256(json.dumps(items))."""
    d = json.loads(Path(path).read_text())
    got = hashlib.sha256(json.dumps(d["items"]).encode()).hexdigest()
    if got != d.get("sha256"): raise ValueError(f"r2_seeds sha256 mismatch: stored {d.get('sha256')} computed {got}; regenerate the seeds file")
    return d["items"]


def build_seed_items(seed_items):
    import pivot_items as pi
    return [pi.build_item(int(s["seed"]), s["stratum"]) for s in seed_items]


def sample_summary(records, items, k):
    """Pure. Per-run counts from the written records."""
    by_id, strata = {}, {}
    for r in records: by_id.setdefault(r["id"], []).append(r)
    ok = [r for r in records if r["finish_reason"] != "error"]
    for it in items:
        s = strata.setdefault(it["stratum"], {"items": 0, "records": 0, "finished": 0, "errors": 0, "complete_items": 0})
        rs = by_id.get(it["id"], []); s["items"] += 1; s["records"] += len(rs); s["complete_items"] += len(rs) == k
        s["finished"] += sum(r["finished"] for r in rs); s["errors"] += sum(r["finish_reason"] == "error" for r in rs)
    return {"records": len(records), "finished": sum(r["finished"] for r in records), "finish_reason_counts": _count(r["finish_reason"] for r in records),
            "mean_n_tokens": round(sum(r["n_tokens"] for r in ok) / len(ok), 1) if ok else None,
            "complete_items": sum(len(by_id.get(it["id"], [])) == k for it in items), "per_stratum": strata,
            "schema_ok": all(set(r) == S1_RECORD_KEYS for r in ok)}


def _count(xs):
    c = {}
    for x in xs: c[x] = c.get(x, 0) + 1
    return c


def read_records(path):
    """samples.jsonl -> records; a line still being written (no closing brace yet) is skipped."""
    out = []
    for l in Path(path).read_text().splitlines():
        try: out.append(json.loads(l))
        except ValueError: pass
    return out


class CheckpointWriter:
    """Every `every_s` seconds: result.json with verdict RUNNING and the counts of the records on disk so far, then volume.commit(); once at
    deadline_end - DEADLINE_WRITE_LEAD_S: verdict DEADLINE_PARTIAL (in-flight requests may still be running), then commit. stop() joins the thread
    before the caller writes the final result.json."""
    def __init__(self, volume, every_s, deadline_end, write, clock=time.time):
        self.vol, self.every, self.deadline_end, self.write, self.clock = volume, float(every_s), deadline_end, write, clock
        self.stop_evt = threading.Event(); self.writes = []; self.thread = None

    def _commit(self):
        try:
            if self.vol is not None: self.vol.commit()
        except Exception as e: print("[r2] checkpoint commit failed", type(e).__name__, flush=True)

    def tick(self, verdict):
        self.write(verdict); self._commit(); self.writes.append((round(self.clock(), 1), verdict))

    def _loop(self):
        last = self.clock()
        while not self.stop_evt.wait(1.0):
            now = self.clock()
            if now >= self.deadline_end - DEADLINE_WRITE_LEAD_S: self.tick("DEADLINE_PARTIAL"); return
            if now - last >= self.every: self.tick("RUNNING"); last = now

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True); self.thread.start(); return self

    def stop(self):
        self.stop_evt.set()
        if self.thread is not None: self.thread.join()


def run_sample(launch, fn_timeout, dl, volume, items, k, out_dir, concurrency=128, model=LORA_NAME, start_server=None, base_url=None,
               tokdir=None, exit_fn=None, p0_s=420, lora_path=CKPT50, adapter_conversion=None, merged_path=None, kind="sample",
               max_tokens=SAMPLE_MAX_TOKENS, max_model_len=None, checkpoint_every_s=None):
    """k samples per item from `model` via pivot_sample.sample_items into out_dir/samples.jsonl; writes out_dir/result.json. vLLM serves the
    adapter at `lora_path`, or with `merged_path` the merged weights as MERGED_NAME (== LORA_NAME, so `model` is unchanged); `adapter_conversion`
    is recorded as is. Every request carries `max_tokens`. With `max_model_len`, every prompt is rendered first and the run stops
    (STOP_context_overflow) before the server starts unless the longest prompt + max_tokens fits. With `checkpoint_every_s`, a CheckpointWriter
    keeps a partial result.json and commits the volume while sampling runs."""
    t_fn = time.time()
    deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); logp = out / "vllm.log"; sp = out / "samples.jsonl"; rp = out / "result.json"
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    res = {"kind": kind, "model": model, "n_items": len(items), "k": k, "sampling_params": dict(SAMPLING_PARAMS, max_tokens=int(max_tokens)),
           "boot_s_since_launch": round(t_fn - launch, 1), "deadline_end": deadline_end,
           **({"mode": "merged", "merged_path": str(merged_path)} if merged_path is not None else {"mode": "lora", "lora_path": lora_path}),
           **({"adapter_conversion": adapter_conversion} if adapter_conversion is not None else {})}
    proc = logf = ckw = rend = None
    try:
        if sp.exists() and sp.stat().st_size: sp.rename(out / f"samples.prev-{int(t_fn)}.jsonl"); res["moved_previous_samples"] = True
        sp.touch()
        if max_model_len is not None:
            rend = ps.Renderer(tokdir or DEFAULT_TOKDIR)
            res["context_fit"] = fit_report([len(rend.ids(it["prompt"])) for it in items], max_tokens, max_model_len)
            if not res["context_fit"]["ok"]:
                res.update(verdict="STOP_context_overflow", requests=0, errors=0, deadline_hit=False); _write_json(rp, res); return res
        url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
        if start_server: proc, logf = start_server(str(logp))
        elif merged_path is not None: proc, logf = launch_vllm_merged(str(logp), enforce_eager=False, model_path=merged_path)
        else: proc, logf = launch_vllm_lora(str(logp), enforce_eager=False, lora_path=lora_path)
        ready = _ready(proc, url, min(launch + p0_s, deadline_end - 40))
        res["server_ready_since_launch"] = round(time.time() - launch, 1) if ready else None
        if not ready:
            res.update(verdict="STOP_server_not_ready", requests=0, errors=0, deadline_hit=False, proc_rc=proc.poll() if proc else None,
                       vllm_log_tail=L.tail(str(logp), 60))
            _write_json(rp, res); return res
        cl = SampleClient(url, model=model, max_tokens=max_tokens)
        if checkpoint_every_s:
            def partial(verdict):
                _write_json(rp, {**res, "verdict": verdict, "since_launch_s": round(time.time() - launch, 1), **sample_summary(read_records(sp), items, k)})
            ckw = CheckpointWriter(volume, checkpoint_every_s, deadline_end, partial).start()
        st = ps.sample_items(items, k, cl, rend or ps.Renderer(tokdir or DEFAULT_TOKDIR), ps.Sink(str(sp)), concurrency=concurrency, deadline=deadline_end - 30)
        if ckw is not None: ckw.stop(); res["checkpoint_writes"] = len(ckw.writes)
        recs = [json.loads(l) for l in sp.read_text().splitlines() if l.strip()]
        rate, basis = L.steady_rate(st["progress"], st["completion_tokens"], st["wall_s"])
        res.update(requests=st["requests"], errors=st["errors"], completion_tokens=st["completion_tokens"], wall_s=st["wall_s"],
                   throughput={"tok_per_s": rate, "basis": basis}, deadline_hit=bool(st["stopped_by_deadline"]), progress=st["progress"],
                   **sample_summary(recs, items, k))
        res["verdict"] = "DEADLINE_HIT" if res["deadline_hit"] else "DONE"
        res["since_launch_s"] = round(time.time() - launch, 1)
        _write_json(rp, res); return res
    finally:
        if ckw is not None: ckw.stop()
        _stop_server(proc, logf); guard.close()


# ---- local fake OpenAI-completions server (twins and tests; no model) ---------------------------------------------------------------------
_TOK_RE = re.compile(r"<\|[a-z_]+\|>|[^<\s]+|\s+|<")


def fake_tokens(text): return _TOK_RE.findall(text)


def fake_generation(model, seed, temperature):
    """Mini-format text for (model, seed). Sampled seeds with seed % 5 == 1 give the never-closing (truncated) variant."""
    label = {BASE_NAME: "base", LORA_NAME: "ckpt50"}[model]
    if temperature > 0 and seed % 5 == 1:
        return MSG_MODEL + CONTENT_THINKING + f"{label} keeps thinking " + "and more " * 3000
    think = f"{label} thinking seed {seed} " + "step " * (5 + seed % 7)
    return (MSG_MODEL + CONTENT_THINKING + think + END_OF_THINKING + f"CLAIM\n{label} answer {seed}" + END_MSG + EOS_MARK)


def fake_prompt_logprobs(model, seq):
    """vLLM-shaped prompt_logprobs for `seq`: None at position 0, then {str(id): {"logprob", "rank"}} with a second (top-1) key at odd positions.
    The adapter shifts every log-prob by -0.02, so base and ckpt50 differ by 0.02 at every position."""
    shift = -0.02 if model == LORA_NAME else 0.0
    out = [None]
    for i, t in enumerate(seq[1:], 1):
        e = {str(t): {"logprob": -0.5 - 0.1 * (i % 7) + shift, "rank": 2 if i % 2 else 1, "decoded_token": "x"}}
        if i % 2: e[str(t + 1)] = {"logprob": -0.05, "rank": 1, "decoded_token": "y"}
        out.append(e)
    return out


def fake_server(port, merged=False, delay=None):
    """Honours model (base vs ckpt50 text and logprobs), logprobs, prompt_logprobs, max_tokens (cut -> 'length') and seed. Unknown model -> HTTP 404.
    merged=True: ckpt50 is the only served name (the base name -> 404), as on a server of merged weights. delay(body) -> seconds to sleep
    before answering. Every POST body is appended to the returned server's `bodies` list."""
    served = (LORA_NAME,) if merged else (BASE_NAME, LORA_NAME)
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, obj):
            o = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Length", str(len(o))); self.end_headers(); self.wfile.write(o)

        def do_GET(self): self._send(200, {"data": [{"id": m} for m in served]})

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); self.server.bodies.append(b)
            if b.get("model") not in served: return self._send(404, {"error": {"message": f"model {b.get('model')} does not exist"}})
            if delay is not None and delay(b): time.sleep(delay(b))
            toks = fake_tokens(fake_generation(b["model"], int(b.get("seed", 0)), float(b.get("temperature", 1.0))))
            mt = int(b.get("max_tokens", 16)); fr = "stop" if len(toks) <= mt else "length"; toks = toks[:mt]
            ch = {"text": "".join(toks), "finish_reason": fr}
            if b.get("logprobs") is not None:
                top1 = -0.05 if b["model"] == LORA_NAME else -0.10
                ch["logprobs"] = {"tokens": toks, "token_logprobs": [top1] * len(toks),
                                  "top_logprobs": [{t: top1, **{f"alt{a}": top1 - 2.0 - a for a in range(int(b["logprobs"]) - 1)}} for t in toks]}
            if b.get("prompt_logprobs") is not None: ch["prompt_logprobs"] = fake_prompt_logprobs(b["model"], b["prompt"])
            self._send(200, {"choices": [ch], "usage": {"completion_tokens": len(toks), "prompt_tokens": len(b["prompt"])}})

    class S(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True
    srv = S(("127.0.0.1", port), H); srv.bodies = []; threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv


class _DummyProc:
    def poll(self): return None
    def terminate(self): pass
    def wait(self, t=None): pass


def _twin_start(p): return _DummyProc(), open(p, "w")


def twin_score(n_cont=16, n_prompt=40, merged=False):
    """A fake hf_ref.json "score" of any length. merged=True adds the HF base log-probs a real one records ("hf_base_lp"), here the fake
    server's base values."""
    sc = {"id": "twin-score", "prompt_ids": list(range(1, n_prompt + 1)), "cont_ids": [500 + i for i in range(n_cont)]}
    if merged:
        pl = fake_prompt_logprobs(BASE_NAME, sc["prompt_ids"] + sc["cont_ids"])[n_prompt:]
        sc["hf_base_lp"] = [e[str(t)]["logprob"] for e, t in zip(pl, sc["cont_ids"], strict=True)]
    return sc


TWIN_SCORE, TWIN_SCORE_MERGED = twin_score(), twin_score(merged=True)
TWIN_PROMPTS = [{"id": f"twin-{i}", "prompt": f"Twin smoke prompt {i}: name the feature and state a CLAIM."} for i in range(3)]


def stage_twin_smoke(tokdir, port, out_dir=None, merged=False, n_cont=16):
    """The REAL run_smoke body against fake_server (scoring an n_cont-token continuation included). Prompt seeds 1000..1002: 1001 is the truncated
    variant, so both finish paths run. merged=True: the merged body against a server that serves ckpt50 only; 7 requests plus the throughput probe."""
    import tempfile
    srv = fake_server(port, merged=merged); out = out_dir or tempfile.mkdtemp(prefix="r2_twin_smoke_")
    try:
        hf = {"twin-0": {"finished": True, "n_tokens": 40}, "twin-1": {"finished": False, "n_tokens": 2048}, "twin-2": {"finished": True, "n_tokens": 900}}
        r = run_smoke(time.time(), 170, 158, None, TWIN_PROMPTS, hf, out, start_server=_twin_start, base_url=f"http://127.0.0.1:{port}",
                      tokdir=tokdir, exit_fn=lambda c: None, score=twin_score(n_cont, merged=merged),
                      merged_path="/twin/merged" if merged else None)
        c = r["checks"]; tp = r.get("throughput") or {}
        ok = bool(r["ok"] and r["requests"] == (7 if merged else 11) and not r["skipped"] and Path(out, "smoke_result.json").is_file()
                  and len((r.get("score") or {}).get("vllm_merged_lp" if merged else "vllm_lora_lp") or []) == n_cont
                  and not c.get("merged_lp_differs", {}).get("skipped"))
        if merged:
            ok = bool(ok and tp.get("n_started") == tp.get("n_finished") == THROUGHPUT_CONCURRENCY and all(b["model"] == MERGED_NAME for b in srv.bodies))
        return {"ok": ok, "requests": r["requests"], "checks": {k: v["pass"] for k, v in c.items() if k != "ok"}, "verdict": r.get("verdict"), "out": out,
                **({"throughput": tp} if merged else {})}
    except Exception:
        import traceback
        return {"ok": False, "error": traceback.format_exc()[-800:]}
    finally:
        srv.shutdown()


def twin_items(n_items):
    strata = ["L3-full", "L3-mid", "L3-mini", "L1-full"]
    return [{"id": f"pv-{strata[i % 4]}-{300000 + i}", "stratum": strata[i % 4], "seed": 300000 + i, "prompt": f"Twin item {i}: state a CLAIM."}
            for i in range(n_items)]


def stage_twin_sample(tokdir, port, n_items=6, k=2, out_dir=None, merged=False, max_tokens=SAMPLE_MAX_TOKENS, **run_kw):
    """The REAL run_sample body against fake_server: every record has the S1 schema and every item gets all k records, and every request body
    carries `max_tokens`. merged=True: the server serves ckpt50 only and run_sample runs with a merged_path. run_kw goes to run_sample
    (kind, max_model_len, checkpoint_every_s)."""
    import tempfile
    srv = fake_server(port, merged=merged); out = out_dir or tempfile.mkdtemp(prefix="r2_twin_sample_")
    try:
        r = run_sample(time.time(), 600, 588, None, twin_items(n_items), k, out, concurrency=4, start_server=_twin_start,
                       base_url=f"http://127.0.0.1:{port}", tokdir=tokdir, exit_fn=lambda c: None, p0_s=30,
                       merged_path="/twin/merged" if merged else None, max_tokens=max_tokens, **run_kw)
        params_ok = len(srv.bodies) == n_items * k and all((b["temperature"], b["top_p"], b["max_tokens"]) == (SAMPLE_TEMPERATURE, SAMPLE_TOP_P, max_tokens)
                                                          for b in srv.bodies)
        return {"ok": bool(params_ok and r.get("verdict") == "DONE" and r["requests"] == n_items * k and r["errors"] == 0 and r["schema_ok"]
                           and r["complete_items"] == n_items and Path(out, "result.json").is_file()),
                "requests": r.get("requests"), "complete_items": r.get("complete_items"), "schema_ok": r.get("schema_ok"),
                "finish_reason_counts": r.get("finish_reason_counts"), "sampling_params_sent": params_ok, "verdict": r.get("verdict"), "out": out}
    except Exception:
        import traceback
        return {"ok": False, "error": traceback.format_exc()[-800:]}
    finally:
        srv.shutdown()

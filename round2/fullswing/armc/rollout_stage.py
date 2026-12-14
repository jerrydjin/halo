"""Arm C FULL multi-turn rollouts on vLLM (CLOUD_SPEC_ARM_C.md Part 2; prereg PREREG_ARM_C_CURRICULUM_20261208T1715Z.md section 3.2 and 3.5).
A loop.run gen backed by a vLLM OpenAI server serving MERGED weights (r2_sample_stage.vllm_merged_cmd / complete): prompts are rendered by
eval_interp.HFBackend.render (the judged HF path, reasoning effort 0.1) and tokenized as eval_interp tokenizes them; token ids are sent.
Modes: trunk (one official episode per seed), branch (k = 4 next turns at every trunk state, each rolled out to the end; the prefix is
replayed through loop.run with the trunk's own turn texts), levdev (trunk only, two merged dirs in sequence, one server each).
Pure Python, CPU-importable, no modal import; `start_server` / `base_url` / `renderer` can be injected (the twin uses r2's fake server)."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "competition" / "interp_env", REPO / "round2" / "pivot", REPO / "round2" / "pivot" / "modal", REPO / "round2" / "pivot" / "grpo_r2",
           REPO / "round2" / "fullcap"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))
import eval_interp as EV            # noqa: E402  the judged render path (imports toy / loop / iprotocol / scorer from interp_env)
import eval_metrics as M            # noqa: E402
import fullcap_lib as FL            # noqa: E402  RATE, OVERHEAD_USD, GUARD_MARGIN_USD
import pivot_modal_lib as L         # noqa: E402  Guard, VLLM_PORT, tail
import r2_sample_stage as R         # noqa: E402  vllm_merged_cmd, complete, _ready, _stop_server, MERGED_NAME, sampling literals
from loop import run as run_loop    # noqa: E402
from toy import make_target         # noqa: E402

# ---- literals (pinned by test_rollout_stage.py) --------------------------------------------------------------------------------------------
EFFORT = 0.1                                            # eval_interp --effort of the judged protocol
TEMPERATURE, TOP_P, MAX_TOKENS = R.SAMPLE_TEMPERATURE, R.SAMPLE_TOP_P, R.SAMPLE_MAX_TOKENS   # 1.0, 1.0, 2048 per turn
OFFICIAL, C0_EASY = (4, 24), (6, 36)                    # (rounds, limit); C0-easy only for stage 1 (prereg section 1)
K_BRANCH = 4
STAGES = (1, 2, 3)
MAX_MODEL_LEN = 16384                                   # > any FULL transcript + 2,048; L.VLLM_CMD's 8,192 could cut a late turn
CONCURRENCY = 128                                       # == L.VLLM_CMD --max-num-seqs
REQUEST_TIMEOUT_S = 600.0
REQUEST_MIN_LEFT_S = 10.0
RATE = FL.RATE
GUARD_USD = FL.GUARD_MARGIN_USD + FL.OVERHEAD_USD       # $0.36: the guard trips at (cap - 0.36) / rate, as full_eval_lib
MODES = {"rollout": {"t_fn": 1300, "cap_usd": 1.98, "gpu": "H200", "subdirs": ("trunk", "branch")},
         "levdev": {"t_fn": 900, "cap_usd": 1.42, "gpu": "H200", "subdirs": ("levdev",)}}
OUT_ROOT = "/mnt/halo/fullswing/armc"
PI1_MERGED = "/mnt/halo/pivot/r2_merged/ckpt50"
PI1_MERGE_SHA = "493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a"   # converted ckpt-50 adapter (MERGE_DONE.json)
ALLOWED_MERGED = (PI1_MERGED,) + tuple(f"{OUT_ROOT}/merged_s{s}" for s in STAGES)
LEVDEV_LABELS = ("cur", "new")                          # pi_s, pi_{s+1}
TAG, FORCED, BRANCH = "_armc_tag", "_armc_forced", "_armc_branch"   # extra keys on loop.run target dicts (tools / iprotocol ignore them)
FATAL_EVENTS = ("error", "over_context", "deadline")


def require_mode(mode):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; allowed {sorted(MODES)}")
    return MODES[mode]


def worst_case_usd(mode):
    return (require_mode(mode)["t_fn"] + 100) * RATE


def guard_trip_s(mode):
    """Seconds after the body starts at which no new request is sent: (cap - $0.36) / rate."""
    return (require_mode(mode)["cap_usd"] - GUARD_USD) / RATE


def est_spend(elapsed_s):
    return elapsed_s * RATE + FL.OVERHEAD_USD


def out_dir(stage, sub, out_root=OUT_ROOT):
    return Path(out_root) / f"s{stage}" / sub


def require_protocol(stage, rounds, limit):
    if (rounds, limit) == OFFICIAL or ((rounds, limit) == C0_EASY and stage == 1):
        return rounds, limit
    raise ValueError(f"protocol ({rounds}, {limit}) refused for stage {stage}: official {OFFICIAL}, C0-easy {C0_EASY} only at stage 1")


def require_merged(path, sha):
    """The merged dir must be one of ALLOWED_MERGED, and pi_1 must carry the pinned ckpt-50 sha. Returns (path, sha) or raises."""
    if str(path).rstrip("/") not in ALLOWED_MERGED:
        raise ValueError(f"merged dir {path} is not one of {ALLOWED_MERGED}")
    if len(sha or "") != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("--expect-merge-sha must be the 64-hex adapter sha256 MERGE_DONE.json records")
    if str(path).rstrip("/") == PI1_MERGED and sha != PI1_MERGE_SHA:
        raise ValueError(f"pi_1 ({PI1_MERGED}) is merged from adapter {PI1_MERGE_SHA[:8]}..., not {sha[:8]}...")
    return str(path).rstrip("/"), sha


def merged_report(path, sha):
    """modal_r2_sample.merged_dir_report(path, sha). That module builds a Modal image at import whenever modal is importable, so it is
    imported with modal hidden (inside a Modal container modal is always present)."""
    saved = sys.modules.get("modal", ...)
    sys.modules["modal"] = None
    try:
        mod = importlib.import_module("modal_r2_sample")
    finally:
        if saved is ...:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = saved
    return mod.merged_dir_report(path, sha)


# ---- rendering -----------------------------------------------------------------------------------------------------------------------------
class EvalRenderer:
    """eval_interp.HFBackend.render (apply_chat_template of the processor, else the tokenizer, add_generation_prompt, reasoning_effort) and
    eval_interp's tokenization (add_special_tokens=False) on a tokenizer, without a model."""

    def __init__(self, tok, processor=None, effort=EFFORT):
        self.tok, self.processor, self.kw = tok, processor, {"reasoning_effort": effort}

    @classmethod
    def from_dir(cls, tokdir, effort=EFFORT):
        from transformers import AutoTokenizer  # noqa: PLC0415 - absent on the launcher host
        return cls(AutoTokenizer.from_pretrained(str(tokdir)), effort=effort)

    def text(self, msgs):
        return EV.HFBackend.render(self, msgs)

    def ids(self, msgs):
        return list(self.tok(self.text(msgs), add_special_tokens=False)["input_ids"])


def hf_batch_ids(tok, texts):
    """eval_interp.HFBackend._generate's tokenization: one left-padded batch, pad = eos when unset; returns each row without its pads."""
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    enc = tok(list(texts), padding=True, add_special_tokens=False)
    return [[t for t, m in zip(ids, mask) if m] for ids, mask in zip(enc["input_ids"], enc["attention_mask"])]


# ---- the loop.run gen ----------------------------------------------------------------------------------------------------------------------
def request_seed(tag, rnd):
    return int.from_bytes(hashlib.sha256(f"{tag}|{rnd}".encode()).digest()[:4], "big")


def hf_text(r):
    """vLLM drops the EOS string when it stops on EOS; the HF path decodes it (skip_special_tokens=False). A 'stop' text without the marker
    gets it appended, so turn texts have eval_interp's form. -> (text, appended)."""
    if r.get("finish_reason") == "stop" and not r["text"].endswith(R.EOS_MARK):
        return r["text"] + R.EOS_MARK, True
    return r["text"], False


class VllmGen:
    """gen(msgs_list, max_new, metas) for loop.run: one /v1/completions request per live row on token ids, T 1.0, top_p 1.0, max_tokens =
    min(max_new, MAX_MODEL_LEN - prompt length), seed request_seed(tag, round). A target carrying FORCED texts replays them for its first
    rounds without a request. Failures never raise: the row gets ("", 0, False) and an event (error / over_context / deadline) under its tag."""

    def __init__(self, url, renderer, model=R.MERGED_NAME, deadline=None, concurrency=CONCURRENCY, max_model_len=MAX_MODEL_LEN, clock=time.time):
        self.url, self.rend, self.model, self.deadline, self.conc, self.mml, self.clock = url, renderer, model, deadline, concurrency, max_model_len, clock
        self.stats = {"requests": 0, "completion_tokens": 0, "prompt_tokens": 0, "errors": 0, "eos_appended": 0, "context_capped": 0,
                      "over_context": 0, "deadline_skipped": 0, "replayed_turns": 0}
        self.events = {}

    def _event(self, tag, rnd, kind, **kw):
        self.events.setdefault(tag, []).append({"round": rnd, "event": kind, **kw})

    def _one(self, msgs, target, rnd, max_new):
        tag = target[TAG]; forced = target.get(FORCED) or []
        if rnd < len(forced):
            self.stats["replayed_turns"] += 1
            return tuple(forced[rnd])
        ids = self.rend.ids(msgs)
        budget = min(int(max_new), self.mml - len(ids))
        if budget < 1:
            self.stats["over_context"] += 1; self._event(tag, rnd, "over_context", prompt_tokens=len(ids))
            return "", 0, False
        if budget < max_new:
            self.stats["context_capped"] += 1; self._event(tag, rnd, "context_capped", max_tokens=budget)
        timeout = REQUEST_TIMEOUT_S
        if self.deadline is not None:
            left = self.deadline - self.clock()
            if left < REQUEST_MIN_LEFT_S:
                self.stats["deadline_skipped"] += 1; self._event(tag, rnd, "deadline")
                return "", 0, False
            timeout = max(1.0, min(REQUEST_TIMEOUT_S, left - 5))
        r = R.complete(self.url, self.model, ids, request_seed(tag, rnd), budget, TEMPERATURE, TOP_P, timeout=timeout)
        self.stats["requests"] += 1
        if r["finish_reason"] == "error":
            self.stats["errors"] += 1; self._event(tag, rnd, "error", detail=r.get("error", "")[:200])
            return "", 0, False
        text, appended = hf_text(r)
        self.stats["eos_appended"] += appended; self.stats["completion_tokens"] += r["n_tokens"]; self.stats["prompt_tokens"] += len(ids)
        return text, int(r["n_tokens"]), bool(r["finished"])

    def __call__(self, msgs_list, max_new, metas):
        with cf.ThreadPoolExecutor(max_workers=max(1, min(self.conc, len(msgs_list)))) as ex:
            futs = [ex.submit(self._one, m, t, rnd, max_new) for m, (t, _env, rnd) in zip(msgs_list, metas)]
            return [f.result() for f in futs]


def _tagged(target, tag, **extra):
    return {**target, TAG: tag, **extra}


def _annotate(recs, targets, gen):
    for r, t in zip(recs, targets, strict=True):
        ev = gen.events.get(t[TAG], [])
        r["armc"] = {"tag": t[TAG], "events": ev, "complete": not any(e["event"] in FATAL_EVENTS for e in ev), **(t.get(BRANCH) or {})}
    return recs


def run_trunk(gen, seeds, rounds, limit, label, log=print, on_round=None):
    """One episode per seed, loop.run as eval_interp calls it (cap MAX_TOKENS every round)."""
    targets = [_tagged(make_target(int(s))[0], f"{label}|trunk|{int(s)}") for s in seeds]
    recs = run_loop(targets, gen, lambda r, n: MAX_TOKENS, log=log, rounds=rounds, limit=limit, on_round=on_round)
    return _annotate(recs, targets, gen)


def branch_targets(trunk_recs, label, k=K_BRANCH):
    """For every complete trunk record and every trunk state r (the prefix before assistant turn r, r < number of trunk turns): k targets
    that replay the trunk's turns 0..r-1 and sample from turn r on."""
    out = []
    for tr in trunk_recs:
        if not (tr.get("armc") or {}).get("complete"):
            continue
        t = make_target(int(tr["seed"]))[0]
        forced_all = [(x["text"], x["n_tokens"], x["finished"]) for x in tr["turns"]]
        for r in range(len(tr["turns"])):
            for j in range(k):
                out.append(_tagged(t, f"{label}|branch|{tr['seed']}|r{r}|j{j}", **{FORCED: forced_all[:r],
                                   BRANCH: {"trunk_tag": tr["armc"]["tag"], "trunk_seed": int(tr["seed"]), "state_round": r, "j": j}}))
    return out


def check_prefix(rec, trunk_by_seed):
    """True when the branch record's messages before its sampled turn equal the trunk's state prefix (user, assistant, ..., user)."""
    r = rec["armc"]["state_round"]; tr = trunk_by_seed[rec["armc"]["trunk_seed"]]
    n = 2 * r + 1
    return len(rec["msgs"]) >= n and rec["msgs"][:n] == tr["msgs"][:n] and [x["text"] for x in rec["turns"][:r]] == [x["text"] for x in tr["turns"][:r]]


def run_branch(gen, trunk_recs, rounds, limit, label, k=K_BRANCH, log=print, on_round=None):
    targets = branch_targets(trunk_recs, label, k)
    if not targets:
        return []
    recs = _annotate(run_loop(targets, gen, lambda r, n: MAX_TOKENS, log=log, rounds=rounds, limit=limit, on_round=on_round), targets, gen)
    by_seed = {int(t["seed"]): t for t in trunk_recs}
    for rec in recs:
        rec["armc"]["prefix_ok"] = check_prefix(rec, by_seed)
    return recs


def records_summary(recs):
    """Counts for result.json; scorer buckets over the complete records."""
    done = [r for r in recs if r["armc"]["complete"]]
    s = {"episodes": len(recs), "complete": len(done), "turns": sum(len(r["turns"]) for r in recs),
         "turn_tokens": sum(t["n_tokens"] for r in recs for t in r["turns"]),
         "finals": sum(r["final"] is not None for r in recs), "claims": sum(bool(r["final"] and r["final"]["claim"]) for r in recs)}
    if done:
        rs = M.repeat_summary(done)
        s.update(solved=rs["solved"], buckets=rs["buckets"], claims_components_right=rs["claims_components_right"],
                 claims_gate_right=rs["claims_gate_right"], unfinished_turns=rs["unfinished_turns"])
    if recs and "prefix_ok" in recs[0]["armc"]:
        s["prefix_ok"] = sum(r["armc"]["prefix_ok"] for r in recs)
    return s


# ---- server + bodies -----------------------------------------------------------------------------------------------------------------------
def vllm_cmd(model_path, max_model_len=MAX_MODEL_LEN):
    """r2_sample_stage.vllm_merged_cmd (no eager: sampling, as run_sample) with --max-model-len replaced; a new list."""
    cmd = R.vllm_merged_cmd(model_path, enforce_eager=False)
    i = cmd.index("--max-model-len")
    return cmd[:i + 1] + [str(max_model_len)] + cmd[i + 2:]


def launch_vllm(log_path, model_path):
    f = open(log_path, "w")
    return subprocess.Popen(vllm_cmd(model_path), stdout=f, stderr=subprocess.STDOUT), f


def _write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj)); os.replace(tmp, path)


def _serve_and_run(merged_dir, url, start_server, logp, ready_until, work):
    """Start vLLM on merged_dir (or start_server), wait until ready_until, run work() -> (ready, result); the server is always stopped."""
    proc = logf = None
    try:
        proc, logf = start_server(str(logp)) if start_server else launch_vllm(str(logp), merged_dir)
        if not R._ready(proc, url, ready_until):
            return False, {"proc_rc": proc.poll() if proc else None, "vllm_log_tail": L.tail(str(logp), 60)}
        return True, work()
    finally:
        R._stop_server(proc, logf)


def _base_result(mode, stage, launch, t0, rounds, limit, seeds, extra):
    return {"mode": mode, "stage": stage, "launch": launch, "boot_s_since_launch": round(t0 - launch, 1), "protocol": {"rounds": rounds, "limit": limit,
            "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE, "top_p": TOP_P, "reasoning_effort": EFFORT, "max_model_len": MAX_MODEL_LEN},
            "spec": dict(require_mode(mode), subdirs=list(require_mode(mode)["subdirs"])), "guard_trip_s": round(guard_trip_s(mode), 1),
            "seeds": [int(s) for s in seeds], **extra}


def _finish(res, t0, clock, gen=None):
    res["wall_s"] = round(clock() - t0, 1); res["est_spend_usd"] = round(est_spend(clock() - t0), 4)
    if gen is not None:
        res["gen"] = dict(gen.stats)
    return res


def rollout_body(stage, seeds, merged_dir, expect_merge_sha, launch, *, rounds=OFFICIAL[0], limit=OFFICIAL[1], volume=None, out_root=OUT_ROOT,
                 tokdir=None, renderer=None, start_server=None, base_url=None, exit_fn=None, clock=time.time, merged_check=merged_report):
    """trunk then branch on one server of merged_dir. Writes <out_root>/s<stage>/{trunk,branch}/{records,result}.json; result.json is written
    before any request, after every round and last. No request is sent past the spend guard (guard_trip_s after the body starts)."""
    require_protocol(stage, rounds, limit)
    t0 = clock(); spec = MODES["rollout"]
    soft = t0 + guard_trip_s("rollout"); hard = min(launch + spec["t_fn"] - 12, soft + 60)
    dirs = {s: out_dir(stage, s, out_root) for s in spec["subdirs"]}
    res = {s: _base_result("rollout", stage, launch, t0, rounds, limit, seeds, {"sub": s, "merged_dir": merged_dir}) for s in dirs}
    flush = lambda s: _write(dirs[s] / "result.json", res[s])     # noqa: E731
    rep = merged_check(merged_dir, expect_merge_sha)
    for s in dirs:
        res[s]["merged"] = rep
    if not rep.get("ok"):
        for s in dirs:
            res[s]["verdict"] = "STOP_merged_missing"; flush(s)
        return res
    guard = L.Guard(volume, hard, exit_fn=exit_fn).start()
    url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
    try:
        for s in dirs:
            res[s]["verdict"] = "RUNNING"; flush(s)
        rend = renderer or EvalRenderer.from_dir(tokdir)
        gen = VllmGen(url, rend, deadline=soft, clock=clock)
        label = f"s{stage}"

        def work():
            def snap(sub):
                def on_round(rnd, recs):
                    res[sub]["rounds_done"] = rnd + 1; _finish(res[sub], t0, clock, gen); flush(sub)
                return on_round
            trunk = run_trunk(gen, seeds, rounds, limit, label, on_round=snap("trunk"))
            _write(dirs["trunk"] / "records.json", trunk)
            res["trunk"].update(summary=records_summary(trunk), verdict="DEADLINE_HIT" if gen.stats["deadline_skipped"] else "DONE")
            _finish(res["trunk"], t0, clock, gen); flush("trunk")
            branch = run_branch(gen, trunk, rounds, limit, label, on_round=snap("branch"))
            _write(dirs["branch"] / "records.json", branch)
            res["branch"].update(summary=records_summary(branch) if branch else {"episodes": 0}, k=K_BRANCH,
                                 verdict="DEADLINE_HIT" if gen.stats["deadline_skipped"] else "DONE")
            return True
        ready, out = _serve_and_run(merged_dir, url, start_server, dirs["trunk"] / "vllm.log", min(soft, launch + spec["t_fn"] - 40), work)
        if not ready:
            for s in dirs:
                res[s].update(verdict="STOP_server_not_ready", **out)
        for s in dirs:
            _finish(res[s], t0, clock, gen); flush(s)
        return res
    finally:
        guard.close()


def levdev_body(stage, seeds, merged, launch, *, rounds=OFFICIAL[0], limit=OFFICIAL[1], volume=None, out_root=OUT_ROOT, tokdir=None, renderer=None,
                start_server=None, base_url=None, exit_fn=None, clock=time.time, merged_check=merged_report):
    """merged = [(label, dir, sha)] for LEVDEV_LABELS in order (pi_s, then pi_{s+1}), one server each, trunk only. Both dirs are checked
    before any server starts. Each phase may send requests until its share of the time left to the spend guard (half, then the rest).
    Writes <out_root>/s<stage>/levdev/records.json ({label: records}) and result.json."""
    require_protocol(stage, rounds, limit)
    if [m[0] for m in merged] != list(LEVDEV_LABELS):
        raise ValueError(f"levdev needs merged dirs labelled {LEVDEV_LABELS}")
    t0 = clock(); spec = MODES["levdev"]
    soft = t0 + guard_trip_s("levdev"); hard = min(launch + spec["t_fn"] - 12, soft + 60)
    d = out_dir(stage, "levdev", out_root)
    res = _base_result("levdev", stage, launch, t0, rounds, limit, seeds, {"phases": {}})
    reps = {lab: merged_check(md, sha) for lab, md, sha in merged}
    res["merged"] = reps
    if not all(r.get("ok") for r in reps.values()):
        res["verdict"] = "STOP_merged_missing"; _write(d / "result.json", res)
        return res
    guard = L.Guard(volume, hard, exit_fn=exit_fn).start()
    url = base_url or f"http://127.0.0.1:{L.VLLM_PORT}"
    records = {}
    try:
        res["verdict"] = "RUNNING"; _write(d / "result.json", res)
        rend = renderer or EvalRenderer.from_dir(tokdir)
        for i, (lab, md, _sha) in enumerate(merged):
            now = clock(); ph_dl = now + (soft - now) / (len(merged) - i)
            gen = VllmGen(url, rend, deadline=ph_dl, clock=clock)
            ph = res["phases"][lab] = {"merged_dir": md, "phase_deadline_s": round(ph_dl - t0, 1)}

            def work(gen=gen, lab=lab):
                recs = run_trunk(gen, seeds, rounds, limit, f"s{stage}|levdev|{lab}")
                records[lab] = recs; _write(d / "records.json", records)
                return recs
            ready, out = _serve_and_run(md, url, start_server, d / f"vllm_{lab}.log", min(ph_dl, launch + spec["t_fn"] - 40), work)
            ph.update(ready=ready, gen=dict(gen.stats), **({"summary": records_summary(out)} if ready else out))
            ph["verdict"] = "STOP_server_not_ready" if not ready else ("DEADLINE_HIT" if gen.stats["deadline_skipped"] else "DONE")
            _finish(res, t0, clock); _write(d / "result.json", res)
        res["verdict"] = "DONE" if all(p["verdict"] == "DONE" for p in res["phases"].values()) else "INCOMPLETE"
        _finish(res, t0, clock); _write(d / "result.json", res)
        return res
    finally:
        guard.close()


# ---- CPU twin (preflight and tests): the REAL bodies against r2's fake completions server -----------------------------------------------------
def _twin_start(p):
    return R._DummyProc(), open(p, "w")


def stage_twin(port, renderer, out_root, seeds=(620001, 620004), mode="rollout"):
    """Runs rollout_body (or levdev_body) on R.fake_server(merged=True) with the merged check stubbed to ok. ok = every episode complete, every
    request carried the sampling literals, branch prefixes replay the trunk."""
    srv = R.fake_server(port, merged=True)
    ok_check = lambda p, s: {"ok": True, "state": "done", "path": p}      # noqa: E731
    kw = dict(renderer=renderer, start_server=_twin_start, base_url=f"http://127.0.0.1:{port}", exit_fn=lambda c: None, merged_check=ok_check,
              out_root=out_root)
    try:
        if mode == "rollout":
            res = rollout_body(1, list(seeds), PI1_MERGED, PI1_MERGE_SHA, time.time(), **kw)
            tr, br = (json.loads((out_dir(1, s, out_root) / "records.json").read_text()) for s in ("trunk", "branch"))
            recs = tr + br
            ok = (res["trunk"]["verdict"] == res["branch"]["verdict"] == "DONE" and all(r["armc"]["complete"] for r in recs)
                  and len(br) == K_BRANCH * sum(len(r["turns"]) for r in tr) and all(r["armc"]["prefix_ok"] for r in br))
        else:
            res = levdev_body(1, list(seeds), [(lab, PI1_MERGED, PI1_MERGE_SHA) for lab in LEVDEV_LABELS], time.time(), **kw)
            recs = [r for v in json.loads((out_dir(1, "levdev", out_root) / "records.json").read_text()).values() for r in v]
            ok = res["verdict"] == "DONE" and len(recs) == 2 * len(seeds) and all(r["armc"]["complete"] for r in recs)
        params = all((b["temperature"], b["top_p"], b["skip_special_tokens"]) == (TEMPERATURE, TOP_P, False) and b["max_tokens"] == MAX_TOKENS
                     and b["model"] == R.MERGED_NAME for b in srv.bodies)
        return {"ok": bool(ok and params and srv.bodies), "requests": len(srv.bodies), "params_ok": params, "episodes": len(recs)}
    finally:
        srv.shutdown()

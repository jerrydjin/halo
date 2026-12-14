"""Staged eval bodies (Transformers + PEFT, same load path as eval/run_eval.py). The pure parts (chunking, scoring, summaries) are CPU-testable
with a fake `generate`; GPU-only imports happen inside run_* functions.
E0/E1  L3-full (30 held-out items, seeds 20000-20029, the ladder prompts), cap 2048, stop_frac OFF, greedy (E0) or T=1.0 (E1), arms base/adapter in ONE load
       (base = PEFT disable_adapter(), exactly the base forward), 3 sampling seeds.
E2     FULL task (30 held-out targets 20000-20029), 4 tool rounds + claim, 2048 new tokens/turn, T=1.0, stop_frac 0.9 in tool rounds 0-3 (official behaviour),
       OFF in the final claim round; one (arm, seed) pass per launch.
E3     scripts/regress.py unchanged (NLL rise <= 3% and MMLU drop <= 2 pp)."""
import contextlib, json, math, os, sys, time
from pathlib import Path

MAX_BATCH, MEM_BUDGET = 30, 140e6
L3_SEEDS = list(range(20000, 20030))
CAP = 2048
CKPT = "/mnt/halo/checkpoints/interp-pivot-mini-lora"
CKPT_GRPO = "/mnt/halo/checkpoints/interp-pivot-grpo-lora"   # offline-GRPO adapter (stage e0g)


def chunk(lengths, budget=MEM_BUDGET, max_b=MAX_BATCH):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i]); out, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * lengths[i] ** 2 > budget or len(cur) >= max_b): out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    return out


def adapter_in(root):
    c = sorted(Path(root).rglob("adapter_config.json"), key=lambda x: x.stat().st_mtime); return str(c[-1].parent) if c else None


def l3_items():
    import build_ladder as bl
    its = []
    for s in L3_SEEDS:
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


def l3_pass(items, generate, lens_fn, arm, gen_seed, temp, deadline, log=print, effort=0.1):
    """one pass over the items for one arm. Returns per-item records (text, n_tokens, finished) in item order."""
    from contextlib import nullcontext
    ctx = generate.model.disable_adapter() if arm == "base" and hasattr(generate, "model") and hasattr(generate.model, "disable_adapter") else nullcontext()
    prompts = [it["prompt"] for it in items]; lens = [lens_fn(p) for p in prompts]; res = [("", 0, False)] * len(items); chunks = []
    with ctx:
        for ci, idx in enumerate(chunk(lens)):
            left = deadline - time.time() - 3
            if left < 5: chunks.append({"chunk": ci, "skipped_deadline": len(idx)}); continue
            sp = {"temperature": temp, "top_p": 1.0, "max_new_tokens": CAP, "chat_template_kwargs": {"reasoning_effort": effort}, "max_time": left}   # NO stop_frac
            t0 = time.time(); out = generate([prompts[i] for i in idx], gen_seed * 100 + ci, sp)
            for i, o in zip(idx, out): res[i] = o
            chunks.append({"chunk": ci, "n": len(idx), "max_len": max(lens[i] for i in idx), "secs": round(time.time() - t0, 1), "finished": sum(1 for o in out if o[2])})
            log("[eval]", arm, gen_seed, chunks[-1])
    return res, chunks


def score_pass(items, res):
    from ladder_score import score_text
    from second_pass import second_pass
    rows = []
    for it, (text, n, fin) in zip(items, res):
        s = score_text(it, text, fin) if text else {"ok": False, "bucket": "skipped"}
        sp = second_pass(it, text) if text else {"applies": False}
        rows.append({"id": it["id"], "ok": bool(s["ok"]) and bool(fin), "finished": bool(fin), "n_tokens": n, "bucket": s["bucket"],
                     "second_pass": bool(sp.get("second_pass")) if sp.get("applies") else False})
    return rows


def pair_summary(base_rows, ad_rows):
    """paired per-item comparison pooled over seeds; rows are lists of lists (seed -> rows)."""
    from ladder_score import newcombe, wilson
    out = {}
    for name, rs in (("base", base_rows), ("adapter", ad_rows)):
        flat = [r for seed in rs for r in seed]
        out[name] = {"n": len(flat), "finished": sum(r["finished"] for r in flat), "ok": sum(r["ok"] for r in flat),
                     "finish_rate": round(sum(r["finished"] for r in flat) / max(1, len(flat)), 4),
                     "ok_rate": round(sum(r["ok"] for r in flat) / max(1, len(flat)), 4),
                     "ok_given_finished": [sum(r["ok"] for r in flat), sum(r["finished"] for r in flat)],
                     "median_tokens_finished": (sorted(r["n_tokens"] for r in flat if r["finished"])[sum(r["finished"] for r in flat) // 2] if any(r["finished"] for r in flat) else None),
                     "per_seed_finished": [sum(r["finished"] for r in seed) for seed in rs], "per_seed_ok": [sum(r["ok"] for r in seed) for seed in rs],
                     "wilson_finish": [round(x, 3) for x in wilson(sum(r["finished"] for r in flat), len(flat))]}
    if base_rows and ad_rows:
        b, a = out["base"], out["adapter"]
        out["finish_gain_pp"] = round(100 * (a["finish_rate"] - b["finish_rate"]), 1); out["ok_gain_pp"] = round(100 * (a["ok_rate"] - b["ok_rate"]), 1)
        _, lo, hi = newcombe(a["finished"], a["n"], b["finished"], b["n"]); out["finish_gain_newcombe95_pp"] = [round(100 * lo, 1), round(100 * hi, 1)]
        out["paired_finish"] = {"both": 0, "adapter_only": 0, "base_only": 0, "neither": 0}
        for sb, sa in zip(base_rows, ad_rows):
            for rb, ra in zip(sb, sa):
                out["paired_finish"][("both" if ra["finished"] else "base_only") if rb["finished"] else ("adapter_only" if ra["finished"] else "neither")] += 1
        out["verdict_finish_plus_15pp"] = out["finish_gain_pp"] >= 15.0
    return out


def run_l3(kind, arms, seeds, temp, launch, fn_timeout, dl, volume, out_root="/mnt/halo/pivot/eval", ckpt=None):
    """kind e0 (adapter only, greedy) or e1."""
    import run_eval
    t_fn = time.time(); deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_root) / kind; out.mkdir(parents=True, exist_ok=True); log = {"kind": kind, "boot_s_since_launch": round(t_fn - launch, 1), "passes": []}
    ad = adapter_in(ckpt or CKPT)
    if not ad: log["error"] = "no pivot adapter on the volume"; (out / "result.json").write_text(json.dumps(log)); volume.commit(); return log
    generate, tok = run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {"temperature": temp, "top_p": 1.0, "max_new_tokens": CAP,
                                           "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")
    log["load_done_since_launch"] = round(time.time() - launch, 1); log["adapter"] = ad
    lens_fn = lambda p: len(tok(generate.render(p, {"reasoning_effort": 0.1}), add_special_tokens=False)["input_ids"])
    items = l3_items(); rows = {a: [] for a in arms}; recs = {}
    for s in seeds:
        for arm in arms:
            res, chunks = l3_pass(items, generate, lens_fn, arm, s, temp, deadline, log=lambda *a: print(*a, flush=True))
            rows[arm].append(score_pass(items, res)); recs[f"{arm}_{s}"] = [{"id": it["id"], "text": t, "n_tokens": n, "finished": f} for it, (t, n, f) in zip(items, res)]
            log["passes"].append({"arm": arm, "seed": s, "chunks": chunks, "since_launch": round(time.time() - launch, 1)})
            (out / "records.json").write_text(json.dumps(recs)); (out / "result.json").write_text(json.dumps(log)); volume.commit()
    log["summary"] = pair_summary(rows.get("base", []), rows.get("adapter", [])) if "base" in arms else {"adapter": pair_summary([], rows["adapter"])["adapter"]}
    log["done"] = True; log["since_launch_s"] = round(time.time() - launch, 1)
    (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit(); return log


def run_full(arm, seed, launch, fn_timeout, dl, volume, out_root="/mnt/halo/pivot/eval"):
    import torch, run_eval
    from toy import make_target
    from loop import run as run_loop
    from scorer import score
    import r2_second_pass as r2
    t_fn = time.time(); deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_root) / f"e2_{arm}_{seed}"; out.mkdir(parents=True, exist_ok=True); log = {"kind": "e2", "arm": arm, "seed": seed, "rounds": [], "boot_s_since_launch": round(t_fn - launch, 1)}
    ad = adapter_in(CKPT) if arm == "adapter" else None
    if arm == "adapter" and not ad: log["error"] = "no pivot adapter"; (out / "result.json").write_text(json.dumps(log)); volume.commit(); return log
    generate, tok = run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": CAP,
                                           "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")
    log["load_done_since_launch"] = round(time.time() - launch, 1); log["adapter"] = ad
    targets = [make_target(s)[0] for s in L3_SEEDS]; failed = {"oom": False}

    def gen(msgs_list, max_new, metas):
        rnd = metas[0][2]; res = [("", 0, False)] * len(msgs_list)
        if failed["oom"]: return res
        lens = [len(tok(generate.render(m, {"reasoning_effort": 0.1}), add_special_tokens=False)["input_ids"]) for m in msgs_list]
        for ci, idx in enumerate(chunk(lens)):
            left = deadline - time.time() - 3
            sp = {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": max_new, "chat_template_kwargs": {"reasoning_effort": 0.1}, "max_time": max(1.0, left)}
            if rnd < 4: sp["stop_frac"] = 0.9
            t0 = time.time()
            try:
                if left < 2: raise TimeoutError
                o = generate([msgs_list[i] for i in idx], 100000 * seed + 1000 * rnd + ci, sp)
            except torch.OutOfMemoryError:
                failed["oom"] = True; log["oom"] = {"round": rnd, "chunk": ci}; torch.cuda.empty_cache(); return res
            except TimeoutError:
                log["rounds"].append({"round": rnd, "chunk": ci, "skipped_deadline": len(idx)}); continue
            for i, x in zip(idx, o): res[i] = x
            log["rounds"].append({"round": rnd, "chunk": ci, "n": len(idx), "max_len": max(lens[i] for i in idx), "secs": round(time.time() - t0, 1),
                                  "finished": sum(1 for x in o if x[2]), "since_launch": round(time.time() - launch, 1)})
            print("[eval]", log["rounds"][-1], flush=True)
        return res
    recs = run_loop(targets, gen, lambda r, n: CAP, log=lambda m: print(m, flush=True), rounds=4, limit=24,
                    on_round=lambda rnd, rr: (out / "records.json").write_text(json.dumps(rr)))
    (out / "records.json").write_text(json.dumps(recs))
    sc = [score(*make_target(r["seed"]), r) for r in recs]
    from collections import Counter
    log["buckets"] = dict(Counter(x["bucket"] for x in sc)); log["success"] = log["buckets"].get("success", 0); log["n"] = len(recs)
    log["final_turn_finished"] = sum(1 for r in recs if r["final"] and r["final"]["finished"])
    log["tokens_to_answer"] = [r2.tokens_to_answer(r) for r in recs]
    log["second_pass"] = sum(1 for r in recs if r2.second_pass(r).get("second_pass"))
    log["done"] = True; log["since_launch_s"] = round(time.time() - launch, 1); log["max_mem_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit(); return log


def run_regress(launch, fn_timeout, dl, volume, out_root="/mnt/halo/pivot/eval"):
    import run_eval, regress
    out = Path(out_root) / "e3"; out.mkdir(parents=True, exist_ok=True); ad = adapter_in(CKPT); log = {"kind": "e3", "adapter": ad}
    if not ad: log["error"] = "no pivot adapter"; (out / "result.json").write_text(json.dumps(log)); volume.commit(); return log
    generate, tok = run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 16,
                                           "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")
    log["regress"] = regress.run(generate, tok); log["done"] = True; (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit(); return log


def stage_twin():
    """Run the REAL L3 scoring / pairing path (the post-processing of E0/E1) with a fake generate. No model, no GPU."""
    import contextlib, time
    from ladder_score import gold_text
    class FakeModel:
        @contextlib.contextmanager
        def disable_adapter(self): yield
    its = l3_items(); by = {it["prompt"]: it for it in its}
    def make(ok):
        def gen(prompts, seed, sp):
            return [((gold_text(by[p]), 900, True) if ok else ("<|message_model|><|content_thinking|>" + "x" * 50, 2048, False)) for p in prompts]
        return type("G", (), {"model": FakeModel(), "__call__": lambda self, p, s, sp: gen(p, s, sp)})()
    lens = lambda p: max(1, len(p) // 4)
    base, _ = l3_pass(its, make(False), lens, "base", 0, 1.0, time.time() + 600, log=lambda *a: None)
    ad, _ = l3_pass(its, make(True), lens, "adapter", 0, 1.0, time.time() + 600, log=lambda *a: None)
    rb, ra = score_pass(its, base), score_pass(its, ad)
    s = pair_summary([rb], [ra])
    return {"ok": sum(r["ok"] for r in ra) == 30 and sum(r["finished"] for r in rb) == 0 and "verdict_finish_plus_15pp" in s,
            "adapter_ok": sum(r["ok"] for r in ra), "base_finished": sum(r["finished"] for r in rb),
            "finish_gain_pp": s.get("finish_gain_pp"), "verdict_finish_plus_15pp": s.get("verdict_finish_plus_15pp")}


def quant(xs, q):
    """Interpolating quantile (same rule as pivot_filter.quant)."""
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = int(__import__("math").floor(i)), int(__import__("math").ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize_effort(rows):
    """Per-effort summary used by the e0_effort probe. Median uses the E0 pair_summary rule (index n//2) for a like-for-like comparison; p90 uses the interpolating quantile, rounded to the nearest token."""
    from ladder_score import wilson
    n = len(rows)
    fin = sum(1 for r in rows if r["finished"])
    ok = sum(1 for r in rows if r["ok"])
    fin_toks = sorted(r["n_tokens"] for r in rows if r["finished"])
    # max_time cut: unfinished and short of the 2048 cap
    time_cut = sum(1 for r in rows if (not r["finished"]) and r["n_tokens"] < CAP)
    length_cut = sum(1 for r in rows if (not r["finished"]) and r["n_tokens"] >= CAP)
    p90 = quant(fin_toks, 0.9)
    return {
        "n": n, "finished": fin, "ok": ok,
        "finish_rate": round(fin / n, 4) if n else 0.0,
        "ok_rate": round(ok / n, 4) if n else 0.0,
        "ok_given_finished": [ok, fin],
        "ok_given_finished_rate": (round(ok / fin, 4) if fin else None),
        "wilson_finish": [round(x, 3) for x in wilson(fin, n)] if n else None,
        "wilson_ok": [round(x, 3) for x in wilson(ok, n)] if n else None,
        "wilson_ok_given_finished": ([round(x, 3) for x in wilson(ok, fin)] if fin else None),
        "median_tokens_finished": (fin_toks[fin // 2] if fin else None),
        "p90_tokens_finished": (int(round(p90)) if p90 is not None else None),
        "n_length_cut": length_cut, "n_time_cut": time_cut,
        "go_finished_ge_16": fin >= 16,
        "go_ok_given_finished_ge_70": (ok / fin >= 0.70) if fin else False,
        "go": (fin >= 16) and (ok / fin >= 0.70 if fin else False),
    }


def run_effort_probe(efforts, launch, fn_timeout, dl, volume, out_root="/mnt/halo/pivot/eval"):
    """Base Mini only (no adapter), greedy T=0, same 30 L3-full E0 items / seed 0 / 2048 cap.
    Efforts are run in order (0.2 then 0.1). Stops when the deadline leaves less than 15 s; partial results are committed.
    Before each pass, the first item is rendered and the effort line is checked."""
    import run_eval
    t_fn = time.time()
    deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_root) / "e0_effort"
    out.mkdir(parents=True, exist_ok=True)
    log = {"kind": "e0_effort", "arm": "base", "efforts": list(efforts), "boot_s_since_launch": round(t_fn - launch, 1),
           "passes": [], "summaries": {}, "render_check": [], "skipped": []}
    generate, tok = run_eval.load_generate(
        "thinkingmachines/Inkling-2-Mini", None,
        {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": CAP, "chat_template_kwargs": {"reasoning_effort": efforts[0]}},
        "eager")
    log["load_done_since_launch"] = round(time.time() - launch, 1)
    log["adapter"] = None
    items = l3_items()
    recs = {}

    def _effort_line(text):
        key = "Thinking effort level: "
        i = text.find(key)
        if i < 0:
            return None
        j = text.find("<|", i)
        return text[i:j if j > i else i + 40]

    for effort in efforts:
        left = deadline - time.time()
        if left < 15:
            log["skipped"].append({"effort": effort, "reason": "deadline", "left_s": round(left, 1)})
            break
        rendered = generate.render(items[0]["prompt"], {"reasoning_effort": effort})
        line = _effort_line(rendered)
        expect = f"Thinking effort level: {effort}"
        check = {"effort": effort, "ok": line == expect, "line": line, "id": items[0]["id"],
                 "n_prompt_tokens": len(tok(rendered, add_special_tokens=False)["input_ids"])}
        log["render_check"].append(check)
        print("[eval] render_check", check, flush=True)
        if not check["ok"]:
            log["error"] = f"effort {effort} did not reach the rendered prompt (got {line!r})"
            (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit(); return log
        lens_fn = lambda p, e=effort: len(tok(generate.render(p, {"reasoning_effort": e}), add_special_tokens=False)["input_ids"])
        res, chunks = l3_pass(items, generate, lens_fn, "base", 0, 0.0, deadline, log=lambda *a: print(*a, flush=True), effort=effort)
        rows = score_pass(items, res)
        recs[f"base_{effort}"] = [{"id": it["id"], "text": t, "n_tokens": n, "finished": f, "ok": rows[i]["ok"],
                                   "bucket": rows[i]["bucket"], "effort": effort}
                                  for i, (it, (t, n, f)) in enumerate(zip(items, res))]
        summ = summarize_effort(rows)
        log["passes"].append({"arm": "base", "effort": effort, "seed": 0, "chunks": chunks,
                              "since_launch": round(time.time() - launch, 1)})
        log["summaries"][str(effort)] = summ
        (out / "records.json").write_text(json.dumps(recs))
        (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit()
        print("[eval] summary", effort, summ, flush=True)
    log["done"] = True
    log["since_launch_s"] = round(time.time() - launch, 1)
    (out / "result.json").write_text(json.dumps(log, indent=1)); volume.commit()
    return log


def effort_twin():
    """CPU twin of run_effort_probe: fake generate, real L3 items, real scorer, real render-check hook (string inspect on FakeGen.render)."""
    import contextlib
    from ladder_score import gold_text
    its = l3_items()
    by = {it["prompt"]: it for it in its}
    calls = []

    class FakeTok:
        def __call__(self, text, add_special_tokens=False):
            t = text if isinstance(text, str) else json.dumps(text)
            return {"input_ids": list(range(max(1, len(t) // 4)))}

    class FakeGen:
        def render(self, p, kw):
            e = kw.get("reasoning_effort")
            return f"<|message_system|><|content_text|>Thinking effort level: {e}<|end_message|><|message_user|><|content_text|>{p if isinstance(p, str) else p}<|end_message|>"
        def __call__(self, prompts, seed, sp):
            calls.append({"n": len(prompts), "effort": (sp.get("chat_template_kwargs") or {}).get("reasoning_effort"),
                          "temperature": sp.get("temperature"), "max_new": sp.get("max_new_tokens")})
            e = (sp.get("chat_template_kwargs") or {}).get("reasoning_effort")
            # 0.2: finish with gold (so the twin is a go); 0.1: truncate
            out = []
            for p in prompts:
                it = by[p]
                if e == 0.2:
                    out.append((gold_text(it), 400, True))
                else:
                    out.append(("<|message_model|><|content_thinking|>" + "x" * 40, 2048, False))
            return out

    class Vol:
        def __init__(self): self.commits = 0
        def commit(self): self.commits += 1

    import sys, types, tempfile
    m = types.ModuleType("run_eval")
    gen, tok = FakeGen(), FakeTok()
    m.load_generate = lambda *a, **k: (gen, tok)
    prev = sys.modules.get("run_eval")
    sys.modules["run_eval"] = m
    try:
        work = tempfile.mkdtemp(prefix="pf_effort_twin_")
        log = run_effort_probe([0.2, 0.1], time.time(), 238, 226, Vol(), out_root=work)
    finally:
        if prev is not None:
            sys.modules["run_eval"] = prev
        else:
            sys.modules.pop("run_eval", None)
    s2, s1 = log["summaries"].get("0.2", {}), log["summaries"].get("0.1", {})
    ok = (log.get("done") and all(c["ok"] for c in log.get("render_check", []))
          and s2.get("finished") == 30 and s2.get("ok") == 30 and s2.get("go") is True
          and s1.get("finished") == 0 and s1.get("ok") == 0
          and [c["effort"] for c in calls] == [0.2, 0.1]
          and all(c["temperature"] == 0.0 and c["max_new"] == CAP for c in calls))
    return {"ok": ok, "summaries": log.get("summaries"), "render_check": log.get("render_check"),
            "calls": calls, "efforts": log.get("efforts")}


def e0g_twin():
    """CPU twin of the e0g entry: the REAL run_l3 body up to the adapter lookup (ckpt= plumbing, empty-checkpoint error path, E.CKPT_GRPO value), stub volume."""
    import tempfile, inspect
    class Vol:
        n = 0
        def commit(self): Vol.n += 1
    with tempfile.TemporaryDirectory() as td:
        r = run_l3("e0g", ["adapter", "base"], [0], 0.0, time.time(), 60, 48, Vol(), out_root=td, ckpt=os.path.join(td, "no_ckpt_here"))
        ok_err = r.get("error") == "no pivot adapter on the volume" and (Path(td) / "e0g" / "result.json").is_file() and Vol.n == 1
    return {"ok": bool(ok_err and "ckpt" in inspect.signature(run_l3).parameters and CKPT_GRPO.endswith("interp-pivot-grpo-lora") and CKPT_GRPO != CKPT),
            "error_path": ok_err, "ckpt_grpo": CKPT_GRPO}

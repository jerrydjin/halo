"""100-fresh-seed paired screen body: base vs GRPO checkpoint-50 adapter, L3-full, T=1.0, 1 sample per seed per arm, 2,048-token budget, effort 0.1, frozen scorer.
One model load; chunks of the 100 prompts (harness chunker, MAX_BATCH raised to 34 under the unchanged n*L^2 <= 140e6 rule) are run ARM-INTERLEAVED
(adapter chunk k, then base chunk k) so that a deadline cut still leaves a paired subset. Results are written and the volume committed after every chunk."""
import contextlib, hashlib, json, os, sys, time
from pathlib import Path
import pivot_stage_eval as E

SEEDS_PATH = "/code/screen_seeds.json"
EXPECT_SHA = "ac676ead666953a15085e8413789419b1738b421cca3672175912df51c262b29"      # sha256(json.dumps(seeds)), fresh_screen_seeds.json
ADAPTER = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
MAX_B = 34
OUT_ROOT = "/mnt/halo/pivot/eval"
TEMP = 1.0


def screen_items(path=SEEDS_PATH, expect_sha=EXPECT_SHA):
    import build_ladder as bl
    d = json.load(open(path)); seeds = d["seeds"]
    assert hashlib.sha256(json.dumps(seeds).encode()).hexdigest() == expect_sha, "seed list sha mismatch"
    assert seeds == list(range(400000, 400100)), "seed list is not 400000..400099"
    its = []
    for s in seeds:
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


def run_screen(launch, fn_timeout, dl, volume, items=None, adapter=ADAPTER, out_root=OUT_ROOT, kind="screen100", max_b=MAX_B, loader=None, log=print):
    t_fn = time.time(); deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_root) / kind; out.mkdir(parents=True, exist_ok=True)
    res = {"kind": kind, "boot_s_since_launch": round(t_fn - launch, 1), "chunks": [], "adapter": adapter, "temperature": TEMP, "max_b": max_b}
    def flush(): (out / "result.json").write_text(json.dumps(res, indent=1)); (out / "records.json").write_text(json.dumps(recs)); volume.commit()
    recs = {"adapter": {}, "base": {}}
    if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
        res["error"] = f"adapter missing: {adapter}"; flush(); return res
    items = items or screen_items()
    if loader is None:
        import run_eval
        loader = lambda ad: run_eval.load_generate("thinkingmachines/Inkling-2-Mini", ad, {"temperature": TEMP, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")
    generate, tok = loader(adapter)
    res["load_done_since_launch"] = round(time.time() - launch, 1)
    lens = [len(tok(generate.render(it["prompt"], {"reasoning_effort": 0.1}), add_special_tokens=False)["input_ids"]) for it in items]
    plan = E.chunk(lens, max_b=max_b); res["plan"] = [{"n": len(c), "max_len": max(lens[i] for i in c)} for c in plan]; log("[screen] plan", res["plan"])
    for ci, idx in enumerate(plan):
        for arm in ("adapter", "base"):
            left = deadline - time.time() - 3
            if left < 5: res["chunks"].append({"chunk": ci, "arm": arm, "skipped_deadline": len(idx)}); continue
            ctx = generate.model.disable_adapter() if arm == "base" else contextlib.nullcontext()
            sp = {"temperature": TEMP, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}, "max_time": left}   # NO stop_frac
            t0 = time.time()
            with ctx: outp = generate([items[i]["prompt"] for i in idx], 100 + ci, sp)          # same sampling seed for both arms of a chunk
            fin = sum(1 for o in outp if o[2]); tcut = sum(1 for o in outp if (not o[2]) and o[1] < E.CAP)
            for i, o in zip(idx, outp): recs[arm][items[i]["id"]] = {"id": items[i]["id"], "text": o[0], "n_tokens": o[1], "finished": o[2]}
            res["chunks"].append({"chunk": ci, "arm": arm, "n": len(idx), "max_len": max(lens[i] for i in idx), "secs": round(time.time() - t0, 1), "finished": fin, "time_cut": tcut, "since_launch": round(time.time() - launch, 1)})
            log("[screen]", res["chunks"][-1], flush=True); flush()
    res["done"] = not any("skipped_deadline" in c for c in res["chunks"]); res["since_launch_s"] = round(time.time() - launch, 1); flush(); return res


def screen_twin():
    """Run the REAL run_screen body with a fake loader/generate: multi-chunk interleaving, incremental writes, deadline skip, missing-adapter error. No model."""
    import tempfile
    from ladder_score import gold_text
    class FM:
        @contextlib.contextmanager
        def disable_adapter(self): yield
    its = E.l3_items(); by = {it["prompt"]: it for it in its}; calls = []
    class G:
        model = FM()
        def render(self, p, kw): return p
        def __call__(self, prompts, seed, sp):
            calls.append((len(prompts), seed, sp["temperature"], "stop_frac" in sp))
            return [((gold_text(by[p]), 900, True) if seed % 2 == 0 else ("<|message_model|><|content_thinking|>x", 2048, False)) for p in prompts]
    class V:
        n = 0
        def commit(self): V.n += 1
    tok = lambda s, add_special_tokens=False: {"input_ids": list(range(len(s) // 4))}
    out = {}
    with tempfile.TemporaryDirectory() as td:
        ad = os.path.join(td, "ad"); os.makedirs(ad); open(os.path.join(ad, "adapter_config.json"), "w").write("{}")
        r = run_screen(time.time(), 600, 588, V(), items=its, adapter=ad, out_root=td, max_b=10, loader=lambda a: (G(), tok), log=lambda *a, **k: None)
        rec = json.load(open(os.path.join(td, "screen100", "records.json")))
        out["interleaved_3x2_chunks"] = [(c["chunk"], c["arm"]) for c in r["chunks"]] == [(0, "adapter"), (0, "base"), (1, "adapter"), (1, "base"), (2, "adapter"), (2, "base")]
        out["records_30_each"] = len(rec["adapter"]) == 30 and len(rec["base"]) == 30 and r["done"] and V.n >= 6
        out["T1_no_stop_frac"] = all(c[2] == TEMP and not c[3] for c in calls)
        r2 = run_screen(time.time(), 600, 588, V(), items=its, adapter=os.path.join(td, "nope"), out_root=td, kind="x", loader=lambda a: (G(), tok), log=lambda *a, **k: None)
        out["missing_adapter_error"] = "adapter missing" in r2.get("error", "")
        r3 = run_screen(time.time(), 20, 8, V(), items=its, adapter=ad, out_root=td, kind="y", max_b=10, loader=lambda a: (G(), tok), log=lambda *a, **k: None)   # deadline already past
        out["deadline_skips"] = r3["done"] is False and all("skipped_deadline" in c for c in r3["chunks"])
    out["ok"] = all(out.values()); return out

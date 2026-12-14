#!/usr/bin/env python3
"""Efficiency shot evaluator (prereg sections 6-7), run INSIDE an HF job on public.ecr.aws/whitecircle/halo:hopper-1.3.0 (CPU twin: --dry-run).
One HF transformers + PEFT load of the pinned Inkling-2-Mini (competition/l3_eval's run_eval.load_generate, the judged serving path) with
several adapters: the first --arm is loaded as PEFT "default", the others with load_adapter(name); per chunk every arm generates with
the same sampling seed (100 + chunk + 1000 x --job-index), 2,048 new tokens, effort 0.1, T 1.0, top_p 1.0, chunks of <= 34 (l3_eval's plan).
Items: L3-full build_ladder.l3_item(seed, "full") for --seeds A-B (inclusive). Records per arm are written after every chunk.
Scoring: vendored analyze_screen.analyze(items, {"adapter": arm, "base": --ref}) for every arm != ref, plus eff_common's collapse guards
(--mode dev: dev_pick over the arms) or the win rule (--mode confirm; final verdict pooled over the 3 confirm jobs by eff_analyze.py).
    --arm ckpt50=/bucket/adapter/ckpt50 --arm c160=/bucket/out/.../ckpt/checkpoint-160 ... --ref ckpt50 --seeds 20000-20059 --mode dev"""
from __future__ import annotations
import argparse, contextlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; CODE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(CODE / "competition" / "l3_eval")]
import eff_common as E  # noqa: E402

BASE_MODEL, BASE_REVISION = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
EFFORT, MAX_B = 0.1, 34


def parse_seeds(s):
    a, b = s.split("-"); return list(range(int(a), int(b) + 1))


def sampling_params(cap):
    return {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": cap, "chat_template_kwargs": {"reasoning_effort": EFFORT}}


def build_items(mods, seeds):
    its = []
    for s in seeds:
        it = mods["build_ladder"].l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


class FakeGenerate:
    """CPU twin: deterministic fake completions (some with a correct-looking claim is not attempted; the scorer marks them unparsed)."""
    def __init__(self):
        self.model = self; self.active = "default"
    def set_adapter(self, name): self.active = name
    def load_adapter(self, path, adapter_name): return None
    def render(self, prompt, kw): return prompt
    def __call__(self, prompts, seed, sp):
        n = len(self.active)
        return [(f"thinking... no claim ({self.active})", 100 + 10 * n + i, i % 3 != 0) for i, _ in enumerate(prompts)]


def fake_tok(text, add_special_tokens=False):
    return {"input_ids": list(range(len(text) // 4))}


def load(arms, dry):
    if dry: return FakeGenerate(), fake_tok
    import vendor_path
    mods = vendor_path.load()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download
    base = snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=False)
    names = list(arms)
    generate, tok = mods["run_eval"].load_generate(base, arms[names[0]], sampling_params(mods["pivot_stage_eval"].CAP), "eager")
    for n in names[1:]: generate.model.load_adapter(arms[n], adapter_name=n)
    return generate, tok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=ADAPTER_DIR; the first one is PEFT 'default'")
    ap.add_argument("--ref", default="ckpt50"); ap.add_argument("--seeds", required=True); ap.add_argument("--job-index", type=int, default=0)
    ap.add_argument("--mode", choices=("dev", "confirm", "smoke", "retry30"), required=True); ap.add_argument("--out", default="/tmp/out")
    ap.add_argument("--early-stop", action="store_true", help="arm-major loop; stop at the first candidate arm whose collapse guard trips (retry)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    import vendor_path
    mods = vendor_path.load()
    arms = dict(x.split("=", 1) for x in a.arm)
    assert a.ref in arms, "--ref must be one of the arms"
    for n, p in arms.items():
        if not a.dry_run and not (Path(p) / "adapter_config.json").is_file(): raise SystemExit(f"error: arm {n}: {p} has no adapter_config.json")
    seeds = parse_seeds(a.seeds)
    if a.mode == "confirm": assert set(seeds) <= set(E.CONFIRM_SEEDS), "confirm seeds must lie in 420000-420299"
    if a.mode in ("dev", "smoke"): assert set(seeds) <= set(E.DEV_SEEDS), "dev/smoke seeds must lie in 20000-20059"
    if a.mode == "retry30": assert set(seeds) <= set(E.RETRY_DEV_SEEDS), "retry30 seeds must lie in the fresh block 430000-430029"
    if a.early_stop: assert list(arms)[0] == a.ref, "--early-stop needs the reference arm first (it is the PEFT default adapter and is generated first)"
    items = build_items(mods, seeds)
    generate, tok = load(arms, a.dry_run)
    cap = mods["pivot_stage_eval"].CAP
    lens = [len(tok(generate.render(it["prompt"], {"reasoning_effort": EFFORT}), add_special_tokens=False)["input_ids"]) for it in items]
    plan = mods["pivot_stage_eval"].chunk(lens, max_b=MAX_B)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = {"protocol": {"base": BASE_MODEL, "rev": BASE_REVISION, "arms": arms, "ref": a.ref, "seeds": a.seeds, "job_index": a.job_index, "cap": cap,
                        "sampling": sampling_params(cap), "chunks": [len(c) for c in plan], "mode": a.mode, "prereg": E.PREREG},
           "load_s": round(time.time() - t0, 1), "chunks": []}
    rec = {n: {} for n in arms}
    def gen(n, ci, idx):
        seed = 100 + ci + 1000 * a.job_index
        if not a.dry_run or hasattr(generate.model, "set_adapter"): generate.model.set_adapter("default" if n == list(arms)[0] else n)
        t = time.time()
        outp = generate([items[i]["prompt"] for i in idx], seed, sampling_params(cap))
        for i, o in zip(idx, outp):
            rec[n][items[i]["id"]] = {"id": items[i]["id"], "text": o[0], "n_tokens": o[1], "finished": o[2], "chunk": ci, "gen_seed": seed}
        e = {"chunk": ci, "arm": n, "seed": seed, "n": len(idx), "secs": round(time.time() - t, 1), "finished": sum(1 for o in outp if o[2])}
        log["chunks"].append(e); print("[eff-eval]", e, flush=True)
        (out / "records.json").write_text(json.dumps(rec)); (out / "log.json").write_text(json.dumps(log, indent=1))   # records written per batch
    stopped = None
    if not a.early_stop:
        for ci, idx in enumerate(plan):
            for n in arms: gen(n, ci, idx)
    else:
        blocks_live = {}
        for n in arms:
            for ci, idx in enumerate(plan): gen(n, ci, idx)
            if n == a.ref: continue
            s_ = mods["analyze_screen"].analyze(items, {"adapter": rec[n], "base": rec[a.ref]}); s_.pop("rows")
            g = E.collapse_guard(s_["arms"]["adapter"], s_["arms"]["base"], len(items))
            log.setdefault("early_stop_checks", []).append({"arm": n, "guard": g}); (out / "log.json").write_text(json.dumps(log, indent=1))
            print("[eff-eval] guard", n, json.dumps({"checks": g["checks"], "trip_stop": g["trip_stop"], "success": g["success"], "cwf": g["cwf"], "ref_cwf": g["ref_cwf"]}), flush=True)
            if g["trip_stop"]:
                stopped = {"arm": n, "guard": g, "not_generated": [x for x in arms if x not in rec or not rec[x]]}
                print("[eff-eval] EARLY STOP at", n, "not generated:", stopped["not_generated"], flush=True); break
    summary = {"protocol": log["protocol"], "per_arm": {}}
    blocks = {}
    for n in arms:
        if n == a.ref or len(rec[n]) < len(items): continue
        s = mods["analyze_screen"].analyze(items, {"adapter": rec[n], "base": rec[a.ref]})
        rows = s.pop("rows")
        summary["per_arm"][n] = s; blocks[n] = s["arms"]["adapter"]; blocks[a.ref] = s["arms"]["base"]
        if a.mode == "confirm":
            summary["per_arm"][n]["win_rule_this_job_only"] = E.win_verdict(dict(s, rows=rows))
    if a.mode in ("dev", "smoke", "retry30"):
        summary["dev_pick"] = E.dev_pick(blocks, ref_name=a.ref, n=len(items), slack=1 if a.mode == "retry30" else 3)
    if a.early_stop: summary["early_stop"] = stopped or {"arm": None}
    summary["arms"] = blocks
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("EFF_EVAL", json.dumps({"mode": a.mode, "arms": {k: {x: v[x] for x in ("success", "finished", "cwf_rate", "mean_tokens_all")} for k, v in blocks.items()},
                                  "dev_pick": {k: summary.get("dev_pick", {}).get(k) for k in ("stop", "pick", "reason")} if "dev_pick" in summary else None}))
    if a.dry_run: print("EFF_EVAL_DRYRUN_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

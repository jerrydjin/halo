#!/usr/bin/env python3
"""L3@2048 eval: base Inkling-2-Mini vs an adapter on the 100 L3-full screen items, with the harness of the ckpt-50 n=100 screen.

Usage:
    python3 competition/l3_eval/l3_eval.py --adapter <hf-id-or-dir> [--seeds 3] [--dry-run] [--out DIR] [--records PATH]

Protocol (the screen's, round2/pivot/modal/pivot_stage_screen.py run_screen):
  items      L3-full, item seeds 400000-400099 (seed list sha256 ac676ead...), built by the frozen build_ladder.l3_item
  sampling   2,048 new tokens, reasoning_effort 0.1, temperature 1.0, top_p 1.0, no stop_frac, 1 sample per item per arm per pass
  model      thinkingmachines/Inkling-2-Mini at a pinned revision, adapter loaded once (run_eval.load_generate, attn "eager")
  chunks     harness chunker (n*L^2 <= 140e6, max batch 34) -> 34/34/32
  order      per chunk: adapter arm, then base arm under PEFT disable_adapter()
  seeds      --seeds N runs N passes. The sampling seed of chunk c in pass k is (100 + c) + 1000*k, shared by both arms of the chunk,
             so pass 0 is exactly the screen (seeds 100, 101, 102).
  scorer     frozen ladder score_text + second_pass (pivot_stage_eval.score_pass), stats by the screen analyser (analyze_screen.analyze)

--dry-run (CPU, no model, no network) checks the vendored file shas, the seed list, the 100 items and the chunk plan, and re-scores the
committed screen records (--records) with the frozen scorer: adapter 46 finished / 35 success, base 29 / 24. Prints DRYRUN_OK or DRYRUN_FAIL.
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import vendor_path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
VENDOR_SHA_FILE = vendor_path.VENDOR / "VENDOR_SHA256.txt"
SEEDS_FILE = vendor_path.VENDOR / "screen_seeds.json"
DEFAULT_RECORDS = REPO / "round2/pivot/screen100/out/records.json"
DEFAULT_OUT = "/tmp/halo-l3-eval"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PLACEHOLDER_ADAPTER = "TODO-HF-ORG/TODO-ADAPTER-NAME"
SEED_LIST_SHA256 = "ac676ead666953a15085e8413789419b1738b421cca3672175912df51c262b29"
ITEM_SEEDS = list(range(400000, 400100))
EFFORT = 0.1
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_B = 34
PLAN_SIZES = [34, 34, 32]
SCREEN_PLAN_MAX_LEN = [1785, 1788, 1794]       # token lengths of the screen's chunks (round2/pivot/screen100/out/result.json)
SCREEN_EXPECT = {"adapter": {"finished": 46, "success": 35}, "base": {"finished": 29, "success": 24}}
ARMS = ("adapter", "base")


def sampling_seed(pass_idx, chunk_idx):
    """Generation seed for chunk `chunk_idx` of pass `pass_idx`; pass 0 is the screen's 100 + chunk_index."""
    return (100 + chunk_idx) + 1000 * pass_idx


def sampling_params(cap):
    """The screen's per-chunk sampling dict, without its Modal deadline (max_time never bound there: time_cut 0 in every chunk)."""
    return {"temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": cap, "chat_template_kwargs": {"reasoning_effort": EFFORT}}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_vendor():
    """Raises if a vendored file differs from the sha listed in VENDOR_SHA256.txt. Returns [(name, sha, source)]."""
    rows = []
    for line in VENDOR_SHA_FILE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        sha, name, source = line.split()
        got = sha256(vendor_path.VENDOR / name)
        if got != sha:
            raise RuntimeError(f"vendored {name} sha256 {got} != listed {sha} (source {source})")
        rows.append((name, sha, source))
    return rows


def build_items(mods):
    """The 100 L3-full screen items, through the frozen screen_items (checks the seed list sha and range)."""
    seeds = json.loads(SEEDS_FILE.read_text())["seeds"]
    if hashlib.sha256(json.dumps(seeds).encode()).hexdigest() != SEED_LIST_SHA256 or seeds != ITEM_SEEDS:
        raise RuntimeError("screen seed list does not match sha256 ac676ead... / 400000-400099")
    return mods["pivot_stage_screen"].screen_items(str(SEEDS_FILE), SEED_LIST_SHA256)


def chunk_plan(mods, lens):
    plan = mods["pivot_stage_eval"].chunk(lens, max_b=MAX_B)
    sizes = [len(c) for c in plan]
    if sizes != PLAN_SIZES:
        raise RuntimeError(f"chunk plan {sizes} != screen plan {PLAN_SIZES}")
    return plan


def protocol(n_passes, adapter):
    return {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "adapter": adapter, "items": "L3-full", "item_seeds": "400000-400099",
            "seed_list_sha256": SEED_LIST_SHA256, "n_items": len(ITEM_SEEDS), "passes": n_passes, "arms_per_chunk": list(ARMS),
            "base_arm": "PEFT disable_adapter()", "load": "run_eval.load_generate(base, adapter, sampling, 'eager'), once",
            "sampling": sampling_params(2048), "stop_frac": None, "max_b": MAX_B, "chunk_sizes": PLAN_SIZES,
            "sampling_seeds": {f"pass{k}": [sampling_seed(k, c) for c in range(len(PLAN_SIZES))] for k in range(n_passes)},
            "scorer": "frozen ladder score_text + second_pass; stats: analyze_screen.analyze"}


def score_records(mods, items, rec):
    """Score one pass of screen-format records {"adapter": {id: rec}, "base": {id: rec}} with the screen analyser."""
    return mods["analyze_screen"].analyze(items, rec)


def arm_counts(scored):
    return {arm: {"finished": scored["arms"][arm]["finished"], "success": scored["arms"][arm]["success"]} for arm in ARMS}


def pooled(mods, items, passes):
    """Analyse all passes as one paired sample: item k of pass p is a pair, ids prefixed with the pass index."""
    its, rec = [], {arm: {} for arm in ARMS}
    for p, r in enumerate(passes):
        for it in items:
            c = dict(it)
            c["id"] = f"pass{p}:{it['id']}"
            its.append(c)
            for arm in ARMS:
                rec[arm][c["id"]] = r[arm][it["id"]]
    return score_records(mods, its, rec)


def dry_run(args, mods):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("OK:   " if cond else "FAIL: ") + msg)
        ok = ok and bool(cond)

    rows = verify_vendor()
    check(True, f"{len(rows)} vendored files match VENDOR_SHA256.txt")
    for name, sha, src in rows:
        p = Path(src) if src.startswith("/") else REPO / src
        if p.is_file():          # the staging sources exist only on the box they were frozen on
            check(sha256(p) == sha, f"{name} byte-identical to its source {src}")
        else:
            print(f"skip: source {src} of {name} not on this host (listed sha {sha[:12]}...)")
    items = build_items(mods)
    check(len(items) == 100 and [it["id"] for it in items] == [f"L3-full-{s}" for s in ITEM_SEEDS], "100 L3-full items, ids L3-full-400000..400099")
    check(all(it["rung"] == "L3" and it["tier"] == "full" for it in items), "every item is rung L3, tier full")
    # The tokenizer is not loaded on CPU: a character proxy orders the items. The sizes 34/34/32 hold for any lengths below
    # sqrt(140e6 / 34) = 2029 tokens (the budget never binds); the screen's longest prompt was 1794 tokens.
    plan = mods["pivot_stage_eval"].chunk([len(it["prompt"]) // 4 for it in items], max_b=MAX_B)
    check([len(c) for c in plan] == PLAN_SIZES, f"chunk plan {[len(c) for c in plan]} == {PLAN_SIZES}")
    check(all(MAX_B * L * L <= mods["pivot_stage_eval"].MEM_BUDGET for L in SCREEN_PLAN_MAX_LEN), "memory budget does not bind at the screen's max lengths")
    check([sampling_seed(0, c) for c in range(3)] == [100, 101, 102], "pass 0 sampling seeds 100, 101, 102 (the screen)")
    if args.records:
        rp = Path(args.records)
        rec = json.loads(rp.read_text())
        scored = score_records(mods, items, rec)
        got = arm_counts(scored)
        print("rescored", rp, json.dumps(got))
        check(got == SCREEN_EXPECT, "finished/success adapter 46/35, base 29/24")
        committed = rp.parent / "SCREEN100_SCORED.json"
        if committed.is_file():
            check(json.dumps(scored, indent=1).encode() == committed.read_bytes(), f"rescored output byte-identical to {committed.name}")
    print("protocol:", json.dumps(protocol(args.seeds, args.adapter), indent=1))
    print("DRYRUN_OK" if ok else "DRYRUN_FAIL")
    return 0 if ok else 1


def run_passes(generate, items, plan, n_passes, cap, on_chunk):
    """The screen's generation loop (run_screen) repeated over passes: per chunk the adapter arm, then the base arm under
    disable_adapter(), both with sampling_seed(pass, chunk). Returns one screen-format record dict per pass."""
    passes = []
    for k in range(n_passes):
        rec = {arm: {} for arm in ARMS}
        passes.append(rec)
        for ci, idx in enumerate(plan):
            seed = sampling_seed(k, ci)
            for arm in ARMS:
                ctx = generate.model.disable_adapter() if arm == "base" else contextlib.nullcontext()
                t = time.time()
                with ctx:
                    outp = generate([items[i]["prompt"] for i in idx], seed, sampling_params(cap))
                for i, o in zip(idx, outp):
                    rec[arm][items[i]["id"]] = {"id": items[i]["id"], "text": o[0], "n_tokens": o[1], "finished": o[2], "chunk": ci, "gen_seed": seed}
                on_chunk(k, rec, {"pass": k, "chunk": ci, "arm": arm, "seed": seed, "n": len(idx),
                                  "secs": round(time.time() - t, 1), "finished": sum(1 for o in outp if o[2])})
    return passes


def resolve_adapter(adapter):
    """Returns a local adapter dir or a Hub id that has adapter_config.json; exits with a message otherwise."""
    if adapter == PLACEHOLDER_ADAPTER:
        raise SystemExit(f"error: --adapter is the placeholder {adapter!r}; pass the published adapter's Hub id or a local adapter dir")
    if os.path.isdir(adapter):
        if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
            raise SystemExit(f"error: adapter dir {adapter} has no adapter_config.json")
        return adapter
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", adapter):
        raise SystemExit(f"error: adapter {adapter!r} is neither a local dir nor a Hub id (org/name)")
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (GPU-run dependency, absent on a bare CPU host)
    try:
        hf_hub_download(adapter, "adapter_config.json", token=False)
    except Exception as e:  # any lookup failure means the adapter cannot be loaded
        raise SystemExit(f"error: adapter {adapter!r} not found on the Hub as a public repo with adapter_config.json ({type(e).__name__}: {e})") from e
    return adapter


def real_run(args, mods, adapter):
    verify_vendor()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"     # public model only; never send a stored token
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    base = snapshot_download(BASE_MODEL, revision=BASE_REVISION, token=False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = build_items(mods)
    cap = mods["pivot_stage_eval"].CAP
    t0 = time.time()
    generate, tok = mods["run_eval"].load_generate(base, adapter, sampling_params(cap), "eager")
    lens = [len(tok(generate.render(it["prompt"], {"reasoning_effort": EFFORT}), add_special_tokens=False)["input_ids"]) for it in items]
    plan = chunk_plan(mods, lens)
    max_lens = [max(lens[i] for i in c) for c in plan]
    if max_lens != SCREEN_PLAN_MAX_LEN:
        raise SystemExit(f"error: chunk max token lengths {max_lens} != screen {SCREEN_PLAN_MAX_LEN}: the tokenizer or template differs from the screen's")
    log = {"protocol": protocol(args.seeds, args.adapter), "base_snapshot": base, "load_s": round(time.time() - t0, 1), "chunks": []}

    def on_chunk(k, rec, entry):
        entry["max_len"] = max_lens[entry["chunk"]]
        log["chunks"].append(entry)
        print("[l3]", entry, flush=True)
        (out / f"pass{k}").mkdir(exist_ok=True)
        (out / f"pass{k}" / "records.json").write_text(json.dumps(rec))
        (out / "log.json").write_text(json.dumps(log, indent=1))

    passes = run_passes(generate, items, plan, args.seeds, cap, on_chunk)
    summary = {"protocol": log["protocol"], "per_pass": [], "pooled": None}
    for k, rec in enumerate(passes):
        s = score_records(mods, items, rec)
        (out / f"pass{k}" / "scored.json").write_text(json.dumps(s, indent=1))
        s.pop("rows")
        summary["per_pass"].append(s)
    pooled_s = pooled(mods, items, passes)
    pooled_s.pop("rows")
    summary["pooled"] = pooled_s
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for arm in ("base", "adapter"):
        a = pooled_s["arms"][arm]
        print(f"{arm}: success {a['success']}/{a['n']} wilson95 {a['success_wilson95']}  finished {a['finished']}/{a['n']}")
    print("paired success:", json.dumps(pooled_s["paired_success"]))
    for arm in ("base", "adapter"):
        a = pooled_s["arms"][arm]
        print(f"SCORE {arm} {a['success'] / a['n']:.4f}")
    print("wrote", out / "summary.json")
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="Hub id or local dir of the PEFT adapter")
    ap.add_argument("--seeds", type=int, default=3, help="number of sampling passes (default 3); pass 0 is the screen")
    ap.add_argument("--dry-run", action="store_true", help="CPU check only: no model, no network")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"output dir of a real run (default {DEFAULT_OUT})")
    ap.add_argument("--records", default=str(DEFAULT_RECORDS), help="screen-format records re-scored by --dry-run ('' to skip)")
    args = ap.parse_args(argv)
    if args.seeds < 1:
        ap.error("--seeds must be >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    adapter = None if args.dry_run else resolve_adapter(args.adapter)     # refuse before loading anything heavy
    mods = vendor_path.load()
    if args.dry_run:
        try:
            return dry_run(args, mods)
        except Exception as e:  # a failed precondition is a dry-run failure, reported as such
            print(f"FAIL: {type(e).__name__}: {e}")
            print("DRYRUN_FAIL")
            return 1
    return real_run(args, mods, adapter)


if __name__ == "__main__":
    sys.exit(main())

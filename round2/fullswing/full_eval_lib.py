"""Pure-Python side of the FULL swing eval launcher (CPU-importable, no modal import): the literal kind table, the exact eval_interp argv of
every block, adapter resolution and checks, the per-kind spend guard and the container body that runs the blocks as guarded subprocesses.
Reuses round2/fullcap/fullcap_lib.py (run_guarded, child_env, verify_adapter, collect_outputs, turn_token_table, file_sha256).
Every block runs the OFFICIAL competition/interp_env/eval_interp.py (screen, dagsample: through eval_interp_anyseed.py, which lifts only the held-out
seed-range check) with every protocol flag explicit; only --adapter, --arms, --target-seed-start/--n-targets and --out vary."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "fullcap", Path("/code")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import fullcap_lib as FL  # noqa: E402

RATE = FL.RATE
OVERHEAD_USD = FL.OVERHEAD_USD
GUARD_MARGIN_USD = FL.GUARD_MARGIN_USD
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
CKPT50_SHA = FL.ADAPTER_SHA256
SFT_ROOT = "/mnt/halo/checkpoints/interp-fullswing-sft-lora"
DAGGER_ROOT = "/mnt/halo/checkpoints/interp-fullswing-dagger-lora"
RUN_ROOT = "/mnt/halo/fullswing"
EVAL_SCRIPT = "/code/competition/interp_env/eval_interp.py"
LAUNCHER = "/code/eval_interp_anyseed.py"
# kind -> adapter, arms, seed blocks (start, n), function timeout T_FN (s), cap ($). Anything else is refused.
KINDS = {
    "dev30new": {"adapter": "ckpt50", "arms": "base,trained", "blocks": ((20060, 30),), "t_fn": 2000, "cap_usd": 2.97},
    "sftdev60": {"adapter": "sft", "arms": "trained", "blocks": ((20000, 30), (20060, 30)), "t_fn": 3300, "cap_usd": 4.81},
    "screen": {"adapter": "sft", "arms": "base,trained", "blocks": ((510000, 100),), "t_fn": 6500, "cap_usd": 9.34},
}
# Arm (b) (PREREG_FULLSWING_DAGGER, amendment 1). Caps are rounded up to the cent above (T_FN + 100) x RATE: 2.2624 -> 2.27, 4.242 -> 4.25.
# early_stop_min_success: after a block, the rest is skipped iff trained solved so far + seeds left < this (prereg section 4).
DAGGER_KINDS = {
    "dagsample": {"adapter": "ckpt50", "arms": "trained", "blocks": ((610013, 60),), "t_fn": 1500, "cap_usd": 2.27},
    "dagdev60": {"adapter": "dagger", "arms": "trained", "blocks": ((20000, 30), (20060, 30)), "t_fn": 2900, "cap_usd": 4.25,
                 "early_stop_min_success": 8},
}
ALL_KINDS = {**KINDS, **DAGGER_KINDS}
# Arm C (PREREG_ARM_C_CURRICULUM section 4): the final stage adapter, its root passed explicitly (--adapter-root) and one of ARMC_ROOTS.
# Kept out of ALL_KINDS so arms a/b's tables stay as they are; require_kind accepts both.
ARMC_ROOTS = tuple(f"/mnt/halo/checkpoints/interp-armc-s{s}-lora" for s in (1, 2, 3))
ARMC_KINDS = {
    "cdev60": {"adapter": "armc", "arms": "trained", "blocks": ((20000, 30), (20060, 30)), "t_fn": 2900, "cap_usd": 4.25},
}
LAUNCHER_KINDS = ("screen", "dagsample")      # seeds outside 20000-20099 go through eval_interp_anyseed.py
PROTOCOL_ARGV = ["--repeats", "1", "--seed", "0", "--rounds", "4", "--limit", "24", "--cap", "2048", "--temperature", "1.0", "--top-p", "1.0",
                 "--effort", "0.1", "--stop-frac", "0.9", "--attn", "eager", "--loader", "multimodal", "--deadline-s", "0", "--backend", "hf"]


def require_kind(kind):
    if kind in ALL_KINDS:
        return ALL_KINDS[kind]
    if kind in ARMC_KINDS:
        return ARMC_KINDS[kind]
    raise ValueError(f"unknown eval kind {kind!r}; allowed {sorted({**ALL_KINDS, **ARMC_KINDS})}")


def worst_case_usd(kind):
    return (require_kind(kind)["t_fn"] + 100) * RATE


def guard_trip_s(kind):
    """Seconds after which run_guarded stops the remaining blocks: (cap - margin - overhead) / rate, as fullcap does."""
    return (require_kind(kind)["cap_usd"] - GUARD_MARGIN_USD - OVERHEAD_USD) / RATE


def script_for(kind, eval_script=EVAL_SCRIPT, launcher=LAUNCHER):
    return launcher if kind in LAUNCHER_KINDS else eval_script


def build_eval_cmd(kind, adapter_dir, start, n, out_dir, eval_script=EVAL_SCRIPT, launcher=LAUNCHER):
    """Exact argv of one block. The (start, n) pair must be one of the kind's literal blocks."""
    spec = require_kind(kind)
    if (start, n) not in spec["blocks"]:
        raise ValueError(f"block ({start}, {n}) is not a block of kind {kind}: {spec['blocks']}")
    return [sys.executable, script_for(kind, eval_script, launcher), "--adapter", adapter_dir, "--arms", spec["arms"],
            "--target-seed-start", str(start), "--n-targets", str(n), *PROTOCOL_ARGV, "--out", out_dir]


def block_name(i, start):
    return f"block{i}_{start}"


# ---------------------------------------------------------------- adapters
def find_sft_adapter(root=SFT_ROOT):
    """Largest checkpoint-N under root with adapter_config.json + adapter_model.safetensors, else None."""
    best = None
    for d in (Path(root).glob("checkpoint-*") if Path(root).is_dir() else []):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m and (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file():
            if best is None or int(m.group(1)) > best[0]:
                best = (int(m.group(1)), d)
    return str(best[1]) if best else None


def resolve_adapter(kind, expect_sha="", sft_root=SFT_ROOT, ckpt50=CKPT50, dagger_root=DAGGER_ROOT, adapter_root="", armc_roots=ARMC_ROOTS):
    """-> report {dir, ok, errors, sha256, r, lora_alpha}. ckpt-50: pinned sha. SFT / dagger / armc: the largest checkpoint-N under its root,
    sha must equal expect_sha. armc: the root is adapter_root, refused unless it is one of armc_roots."""
    spec = require_kind(kind)
    if spec["adapter"] == "ckpt50":
        rep = FL.verify_adapter(ckpt50, CKPT50_SHA)
    else:
        if spec["adapter"] == "armc" and str(adapter_root) not in tuple(map(str, armc_roots)):
            return {"dir": None, "ok": False, "errors": [f"--adapter-root {adapter_root!r} is not one of {list(map(str, armc_roots))}"]}
        root = {"dagger": dagger_root, "armc": adapter_root}.get(spec["adapter"], sft_root)
        d = find_sft_adapter(root)
        if d is None:
            return {"dir": None, "ok": False, "errors": [f"no checkpoint-N adapter under {root}"]}
        if not expect_sha:
            rep = FL.verify_adapter(d, "")
            rep["errors"] = [e for e in rep["errors"] if "sha256" not in e] + ["no --expect-sha given (take it from the train result.json)"]
            rep["ok"] = False
            return rep
        rep = FL.verify_adapter(d, expect_sha)
    rep["kind_adapter"] = spec["adapter"]
    return rep


# ---------------------------------------------------------------- container body
def _commit(volume):
    if volume is None:
        return
    try:
        volume.commit()
    except Exception as e:  # noqa: BLE001 - a failed commit must not kill the run; the final commit retries
        print("[fullswing-eval] commit failed", type(e).__name__, flush=True)


def _commit_loop(volume, stop):
    while not stop.wait(30):
        _commit(volume)


def _write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def skip_rest_by_rule(spec, solved_so_far, seeds_left):
    """Prereg early stop: True iff the kind has a success floor and solved_so_far + seeds_left cannot reach it."""
    floor = spec.get("early_stop_min_success")
    return floor is not None and seeds_left > 0 and solved_so_far + seeds_left < floor


def eval_body(kind, launch, expect_sha="", *, volume=None, run_root=RUN_ROOT, sft_root=SFT_ROOT, ckpt50=CKPT50, eval_script=EVAL_SCRIPT,
              launcher=LAUNCHER, tmp_root="/tmp", clock=time.monotonic, dagger_root=DAGGER_ROOT, adapter_root="", armc_roots=ARMC_ROOTS):
    """Run every block of `kind` as a guarded eval_interp subprocess, sequentially. result.json is (re)written after every block and
    whatever happens to a child; the guard is shared across blocks (a later block only gets the time the earlier ones left)."""
    spec = require_kind(kind)
    run_dir = Path(run_root) / f"eval_{kind}_{int(launch)}"; run_dir.mkdir(parents=True, exist_ok=True)
    res = {"kind": kind, "launch": launch, "run_dir": str(run_dir), "spec": {k: (list(map(list, v)) if k == "blocks" else v) for k, v in spec.items()},
           "guard_trip_s": round(guard_trip_s(kind), 1), "blocks": []}
    script = script_for(kind, eval_script, launcher)
    res["eval_interp_sha256"] = FL.file_sha256(eval_script) if os.path.isfile(eval_script) else None
    res["launcher_sha256"] = FL.file_sha256(launcher) if kind in LAUNCHER_KINDS and os.path.isfile(launcher) else None
    res["script"] = script
    adapter = resolve_adapter(kind, expect_sha, sft_root, ckpt50, dagger_root, adapter_root, armc_roots)
    res["adapter"] = adapter; res["adapter_sha256"] = adapter.get("sha256")
    if not adapter["ok"]:
        res["error"] = "adapter check failed; model not loaded"
        _write(run_dir / "result.json", res); _commit(volume)
        return res
    stop = threading.Event()
    if volume is not None:
        threading.Thread(target=_commit_loop, args=(volume, stop), daemon=True).start()
    t0 = clock(); trip = guard_trip_s(kind); solved = 0
    try:
        for i, (start, n) in enumerate(spec["blocks"]):
            name = block_name(i, start); out = Path(tmp_root) / f"fsw_eval_{kind}" / name
            blk = {"block": name, "start": start, "n": n}
            left = trip - (clock() - t0)
            if left <= 1:
                blk["skipped"] = "spend guard: no time left"; res["blocks"].append(blk); break
            cmd = build_eval_cmd(kind, adapter["dir"], start, n, str(out), eval_script, launcher)
            blk["argv"] = cmd
            try:
                blk.update(FL.run_guarded(cmd, trip_s=left, log_path=str(run_dir / f"{name}.log"), env=FL.child_env()))
            except Exception as e:  # noqa: BLE001
                blk["error"] = f"run_guarded raised {type(e).__name__}: {str(e)[:300]}"
            try:
                if out.is_dir():
                    shutil.copytree(out, run_dir / name, dirs_exist_ok=True)
                got = FL.collect_outputs(out)
                blk["outputs_missing"] = [m for m in got["missing"] if any(f"/{a}/" in m for a in spec["arms"].split(",")) or m.endswith("metrics.json")]
                m = got["metrics"] or {}
                blk["metrics_complete"] = m.get("complete")
                blk["scores"] = {a: {k: v.get(k) for k in ("score", "solved_total", "n_total", "buckets_total")} for a, v in (m.get("arms") or {}).items()}
                recs = {a: v["records"] for a, v in got["arms"].items() if v["records"] is not None}
                _write(run_dir / f"{name}_turn_tokens.json", FL.turn_token_table(recs))
            except Exception as e:  # noqa: BLE001
                blk["collect_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            res["blocks"].append(blk)
            res["elapsed_s"] = round(clock() - t0, 1); res["est_spend_usd"] = round(FL.est_spend(clock() - t0), 4)
            _write(run_dir / "result.json", res); _commit(volume)
            if blk.get("tripped") or blk.get("rc") != 0:
                break
            solved += int((blk.get("scores") or {}).get("trained", {}).get("solved_total") or 0)   # missing metrics count as not solved
            left_n = sum(nn for _, nn in spec["blocks"][i + 1:])
            if skip_rest_by_rule(spec, solved, left_n):
                res["skipped_by_rule"] = {"after_block": name, "solved_so_far": solved, "seeds_left": left_n,
                                          "min_success": spec["early_stop_min_success"],
                                          "skipped_blocks": [block_name(j, s) for j, (s, _) in enumerate(spec["blocks"]) if j > i]}
                _write(run_dir / "result.json", res); _commit(volume)
                break
    finally:
        stop.set()
        res["elapsed_s"] = round(clock() - t0, 1); res["est_spend_usd"] = round(FL.est_spend(clock() - t0), 4)
        res["complete"] = ((len(res["blocks"]) == len(spec["blocks"]) or "skipped_by_rule" in res)
                           and all(b.get("rc") == 0 and not b.get("tripped") for b in res["blocks"]))
        _write(run_dir / "result.json", res); _commit(volume)
    return res


def preflight_body(kind, require_adapter=False, expect_sha="", eval_script=EVAL_SCRIPT, launcher=LAUNCHER, sft_root=SFT_ROOT, ckpt50=CKPT50,
                   dagger_root=DAGGER_ROOT, adapter_root="", armc_roots=ARMC_ROOTS):
    """CPU twin of eval_body: imports, the --dry-run of the EXACT argv of every block, adapter checks, a stub run of the launcher (LAUNCHER_KINDS).
    ok is false on a failed dry run, on a ckpt-50 kind's pinned check, or on a missing SFT / dagger adapter when require_adapter. Reports, never raises."""
    import importlib
    import subprocess
    import tempfile
    rep = {"kind": kind, "imports": {}, "paths": {}}
    try:
        spec = require_kind(kind)
    except ValueError as e:
        return {"kind": kind, "ok": False, "error": str(e)}
    for m in ("torch", "transformers", "peft", "numpy"):
        try:
            rep["imports"][m] = str(getattr(importlib.import_module(m), "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            rep["imports"][m] = "FAIL " + repr(e)[:160]
    for p in (eval_script, launcher, str(Path(launcher).parent / "full_eval_lib.py"), str(Path(launcher).parent / "fullcap_lib.py")):
        rep["paths"][p] = os.path.isfile(p)
    adapter = resolve_adapter(kind, expect_sha, sft_root, ckpt50, dagger_root, adapter_root, armc_roots)
    rep["adapter"] = adapter
    adir = adapter.get("dir") or "/nonexistent-adapter"
    rep["dry_runs"] = []
    for i, (start, n) in enumerate(spec["blocks"]):
        argv = build_eval_cmd(kind, adir, start, n, f"{tempfile.gettempdir()}/fsw_pf_{kind}_{i}", eval_script, launcher) + ["--dry-run"]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=240, env=FL.child_env(), check=False)
            rep["dry_runs"].append({"argv": argv, "rc": r.returncode, "tail": (r.stdout + r.stderr)[-1200:]})
        except Exception as e:  # noqa: BLE001
            rep["dry_runs"].append({"argv": argv, "rc": None, "error": repr(e)[:300]})
    dry_ok = all(d["rc"] == 0 for d in rep["dry_runs"])   # a missing adapter dir is not a dry-run problem (eval_interp checks only an existing dir)
    if kind in LAUNCHER_KINDS:
        out = tempfile.mkdtemp(prefix="fsw_pf_stub_")
        r = subprocess.run([sys.executable, launcher, "--backend", "stub", "--target-seed-start", str(spec["blocks"][0][0]), "--n-targets", "2",
                            "--repeats", "1", "--rounds", "4", "--limit", "24", "--cap", "2048", "--out", out], capture_output=True, text=True,
                           timeout=240, env=FL.child_env(), check=False)
        rep["launcher_stub"] = {"rc": r.returncode, "metrics": os.path.isfile(os.path.join(out, "metrics.json")), "tail": (r.stdout + r.stderr)[-600:]}
    adapter_ok = adapter["ok"] if (spec["adapter"] == "ckpt50" or require_adapter) else True
    rep["literals"] = {"kind": kind, "spec": {k: (list(map(list, v)) if k == "blocks" else v) for k, v in spec.items()}, "RATE": RATE,
                       "worst_case_usd": round(worst_case_usd(kind), 4), "guard_trip_s": round(guard_trip_s(kind), 1),
                       "est_spend_at_trip": round(FL.est_spend(guard_trip_s(kind)), 4), "protocol_argv": PROTOCOL_ARGV, "CKPT50": ckpt50,
                       "CKPT50_SHA": CKPT50_SHA, "SFT_ROOT": sft_root, "DAGGER_ROOT": dagger_root}
    if spec["adapter"] == "armc":
        rep["literals"].update({"ADAPTER_ROOT": str(adapter_root), "ARMC_ROOTS": list(map(str, armc_roots))})
    rep["ok"] = bool(all(not v.startswith("FAIL") for v in rep["imports"].values()) and all(rep["paths"].values()) and dry_ok and adapter_ok
                     and (kind not in LAUNCHER_KINDS or (rep["launcher_stub"]["rc"] == 0 and rep["launcher_stub"]["metrics"])))
    return rep

#!/usr/bin/env python3
"""Local CPU preflight for the backup eval entrypoint. No cloud, no GPU, no paid calls.
Exercises: arg parsing, a static import-closure of the stage body, a local fake-run of the
pure eval helpers, pin consistency, and the launcher's dry plan. Torch/transformers/peft
are expected to be absent on this box and are reported, not required, for ok_local."""
from __future__ import annotations
import ast, importlib, json, os, subprocess, sys, tempfile, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STAGING = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
STAGES = {"e0": (640, 620), "e1": (3000, 2980), "e2": (3300, 3280), "e3": (300, 280)}
GPU_ONLY = {"torch", "transformers", "peft", "run_eval", "regress"}
LOCAL_MODS = ("numpy", "toy", "scorer", "build_ladder", "ladder_score", "second_pass",
              "r2_second_pass", "pivot_stage_eval", "backup_eval")
PIVOT_EVAL = REPO / "round2" / "pivot" / "modal" / "pivot_stage_eval.py"


def _sys_path():
    paths = [str(HERE), str(HERE.parent / "pivot" / "modal"), str(PIVOT_EVAL.parent)]
    for base in (REPO, STAGING):
        for rel in ("interp", "ladder", "eval", "hcr", "round2", "scripts", "competition/interp_env"):
            p = base / rel
            if p.is_dir():
                paths.append(str(p))
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    return paths


def load_pins():
    return json.loads((HERE / "pins.json").read_text())


def check_pins():
    pins = load_pins()
    texts = {
        "Dockerfile": (HERE / "Dockerfile").read_text(),
        "config.py": (HERE / "config.py").read_text(),
        "backup_eval.py": (HERE / "backup_eval.py").read_text(),
        "run_backup.sh": (HERE / "run_backup.sh").read_text(),
    }
    missing = []
    for label, val in (
        ("halo_image", pins["halo_image"]),
        ("halo_base_commit", pins["halo_base_commit"]),
        ("model_revision", pins["model_revision"]),
    ):
        for name, txt in texts.items():
            if val not in txt:
                missing.append(f"{label} absent from {name}")
    for stage, (t, dl) in STAGES.items():
        for name, txt in texts.items():
            if name == "Dockerfile":
                continue
            if str(t) not in txt or str(dl) not in txt:
                missing.append(f"{stage} timeout/deadline ({t}/{dl}) absent from {name}")
    if "public.ecr.aws/whitecircle/halo:hopper-1.3.0" not in texts["Dockerfile"]:
        missing.append("Dockerfile FROM pin")
    # config JOB_SPEC accelerator and image
    sys.path.insert(0, str(HERE))
    import config as C
    if C.IMAGE != pins["halo_image"] or C.JOB_SPEC["accelerator"] != "H200":
        missing.append("config JOB_SPEC image/accelerator mismatch")
    if C.JOB_SPEC["image"] != pins["halo_image"]:
        missing.append("config JOB_SPEC.image mismatch")
    return {"ok": not missing, "missing": missing, "pins": {k: pins[k] for k in ("halo_image", "halo_base_commit", "model_revision", "gpu")}}


def check_args():
    import backup_eval as B
    rows = {}
    for stage, (t, dl) in STAGES.items():
        env = {"PIVOT_STAGE": stage, "PIVOT_DEADLINE_S": str(dl), "PIVOT_ARM": "base", "PIVOT_SEED": "0"}
        got = B.parse_args(env)
        rows[stage] = {"match": got[0] == stage and got[4] == (t, dl)}
    env_bad = {"PIVOT_STAGE": "e1", "PIVOT_DEADLINE_S": "1", "PIVOT_ARM": "base", "PIVOT_SEED": "0"}
    raised = False
    try:
        B.parse_args(env_bad)
    except AssertionError:
        raised = True
    ok = all(v["match"] for v in rows.values()) and raised
    return {"ok": ok, "stages": rows, "deadline_mismatch_detected": raised}


def _module_level_imports(tree):
    bound = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                bound[a.asname or a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            for a in node.names:
                bound[a.asname or a.name] = mod or a.name
    return bound


def _calls_and_imports_in(fn_node, bound):
    imports, used = [], set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.module or a_name(node)).split(".")[0] if node.module else "")
            if node.module:
                imports[-1] = node.module.split(".")[0]
            for a in node.names:
                used.add(a.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bound:
            used.add(bound[node.id])
    return [x for x in imports if x], used


def a_name(node):
    return ""


def import_closure():
    """Static import-closure of backup_eval.run_stage and pivot_stage_eval.run_{l3,full,regress}."""
    reports = {}
    targets = [
        (HERE / "backup_eval.py", ["run_stage", "main", "parse_args", "revision_ok"]),
        (PIVOT_EVAL, ["run_l3", "run_full", "run_regress", "l3_items", "l3_pass", "score_pass", "pair_summary"]),
    ]
    all_mods = set()
    for path, fns in targets:
        tree = ast.parse(path.read_text())
        bound = _module_level_imports(tree)
        fnmap = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for fn in fns:
            assert fn in fnmap, f"{path.name} missing {fn}"
            inner, used = _calls_and_imports_in(fnmap[fn], bound)
            mods = set(inner) | set(used)
            reports[f"{path.name}:{fn}"] = sorted(mods)
            all_mods |= mods
    # required local helpers that the stage body must close over
    required = {"toy", "scorer", "build_ladder", "ladder_score", "second_pass", "run_eval"}
    # r2_second_pass is imported inside run_full as r2
    flat = " ".join(" ".join(v) for v in reports.values())
    missing_required = sorted(r for r in required if r not in all_mods and r not in flat)
    # also accept alias usage: run_eval is imported inside run_l3
    return {"ok": not missing_required, "by_function": reports, "all_modules": sorted(all_mods), "missing_required": missing_required}


def check_imports():
    _sys_path()
    rep = {}
    for m in LOCAL_MODS + ("numpy", "yaml"):
        try:
            mod = importlib.import_module(m)
            rep[m] = str(getattr(mod, "__version__", "ok"))
        except Exception as e:
            rep[m] = "FAIL " + type(e).__name__ + " " + str(e)[:120]
    gpu = {}
    for m in ("torch", "transformers", "peft"):
        try:
            mod = importlib.import_module(m)
            gpu[m] = str(getattr(mod, "__version__", "ok"))
        except Exception as e:
            gpu[m] = "ABSENT " + type(e).__name__
    local_ok = all(not str(v).startswith("FAIL") for k, v in rep.items() if k in ("numpy", "yaml", "toy", "scorer", "build_ladder", "ladder_score", "second_pass", "r2_second_pass", "pivot_stage_eval", "backup_eval"))
    return {"ok": local_ok, "imports": rep, "gpu_stack": gpu}


def fake_run():
    """CPU fake-run of the pure stage helpers (same shape as test_eval_train.py)."""
    _sys_path()
    import contextlib
    import pivot_stage_eval as E
    from ladder_score import gold_text

    class FakeModel:
        @contextlib.contextmanager
        def disable_adapter(self):
            yield

    items = E.l3_items()
    assert len(items) == 30
    by_prompt = {it["prompt"]: it for it in items}

    def make(arm_gold):
        def gen(prompts, seed, sp):
            assert sp["max_new_tokens"] == 2048 and "stop_frac" not in sp
            return [((gold_text(by_prompt[p]), 900, True) if arm_gold else ("<|message_model|><|content_thinking|>" + "x" * 50, 2048, False)) for p in prompts]
        return type("G", (), {"model": FakeModel(), "__call__": lambda self, p, s, sp: gen(p, s, sp)})()

    lens = lambda p: len(p) // 4
    base, _ = E.l3_pass(items, make(False), lens, "base", 0, 1.0, time.time() + 600, log=lambda *a: None)
    ad, _ = E.l3_pass(items, make(True), lens, "adapter", 0, 1.0, time.time() + 600, log=lambda *a: None)
    rb, ra = E.score_pass(items, base), E.score_pass(items, ad)
    s = E.pair_summary([rb], [ra])
    skipped, ch = E.l3_pass(items, make(True), lens, "adapter", 0, 1.0, time.time() - 1, log=lambda *a: None)
    chunks = E.chunk([631] * 30)
    # revision/adapter probes against an empty temp root
    import backup_eval as B
    tmp = Path(tempfile.mkdtemp())
    rev = B.revision_ok(tmp)
    adp = B.adapter_present(tmp)
    return {
        "ok": (sum(r["ok"] for r in ra) == 30 and sum(r["finished"] for r in rb) == 0
               and s["verdict_finish_plus_15pp"] is True and all("skipped_deadline" in c for c in ch)
               and len(chunks) >= 1 and rev["ok"] is False and adp["ok"] is False),
        "adapter_ok": sum(r["ok"] for r in ra),
        "base_finished": sum(r["finished"] for r in rb),
        "finish_gain_pp": s["finish_gain_pp"],
        "deadline_skips": all("skipped_deadline" in c for c in ch),
        "empty_root_refuses": (not rev["ok"] and not adp["ok"]),
        "n_items": len(items),
    }


def check_launcher_dry():
    script = HERE / "run_backup.sh"
    env = {**os.environ, "BACKUP_PROOF_DIR": tempfile.mkdtemp()}
    r = subprocess.run(["bash", str(script), "e1", "6.38"], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    ok = r.returncode == 0 and "DRY RUN" in out and "--launch" in out and "baseten train push" in out
    # refuse over-cap
    r2 = subprocess.run(["bash", str(script), "e1", "0.01"], capture_output=True, text=True, env=env)
    refuse = r2.returncode == 3 and "REFUSED" in (r2.stdout + r2.stderr)
    # unknown stage
    r3 = subprocess.run(["bash", str(script), "nope", "1"], capture_output=True, text=True, env=env)
    unknown = r3.returncode == 64
    return {"ok": ok and refuse and unknown, "dry_rc": r.returncode, "dry_head": out.splitlines()[:8],
            "over_cap_refused": refuse, "unknown_stage_rc": r3.returncode}


def run():
    _sys_path()
    rep = {"python": sys.version.split()[0], "executable": sys.executable}
    checks = {}
    ok = True
    for name, fn in (
        ("pins", check_pins),
        ("args", check_args),
        ("import_closure", import_closure),
        ("imports", check_imports),
        ("fake_run", fake_run),
        ("launcher_dry", check_launcher_dry),
    ):
        try:
            checks[name] = fn()
        except Exception:
            checks[name] = {"ok": False, "error": traceback.format_exc()[-800:]}
        if not checks[name].get("ok"):
            ok = False
    rep["checks"] = checks
    rep["ok"] = ok
    return rep


def main():
    rep = run()
    print("PREFLIGHT_JSON " + json.dumps(rep, default=str), flush=True)
    print("PREFLIGHT_OK" if rep["ok"] else "PREFLIGHT_FAIL", flush=True)
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()

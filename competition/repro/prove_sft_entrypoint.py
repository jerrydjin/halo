#!/usr/bin/env python3
"""CPU proof that a full 12fac07e checkout (plus competition/) resolves tip scripts/training/sft.py
and that resolve_vlm_run is called with checkpoint_probe=. Optionally parses the recipe and loads
the round-1 rows — no weights, no GPU, no spend.

Usage:
  python competition/repro/prove_sft_entrypoint.py --checkout DIR --out evidence.json
      [--recipe YAML] [--data JSONL] [--min-tok DIR]
"""
from __future__ import annotations

import argparse, ast, hashlib, json, os, subprocess, sys
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def resolve_vlm_kwargs(sft_py: Path) -> list[list[str]]:
    calls = []
    for node in ast.walk(ast.parse(sft_py.read_text())):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
            if name == "resolve_vlm_run":
                calls.append([k.arg for k in node.keywords])
    return calls


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkout", required=True, type=Path, help="full Halo checkout root (halo/, scripts/, competition/)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--recipe", type=Path, default=None)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--min-tok", type=Path, default=None)
    a = p.parse_args()
    root = a.checkout.resolve()
    ev: dict = {"checkout": str(root), "checks": {}}

    def ok(name, **kv):
        ev["checks"][name] = {"pass": True, **kv}
        print(f"PASS {name} {kv}", flush=True)

    def fail(name, reason, **kv):
        ev["checks"][name] = {"pass": False, "reason": reason, **kv}
        print(f"FAIL {name}: {reason} {kv}", flush=True)

    sft = root / "scripts" / "training" / "sft.py"
    halo_cli = root / "halo" / "cli.py"
    if not sft.is_file() or not halo_cli.is_file():
        fail("layout", "checkout is missing halo/ or scripts/training/sft.py", sft=str(sft), halo_cli=str(halo_cli))
        a.out.write_text(json.dumps(ev, indent=1) + "\n")
        return 1
    ev["sft_py"] = str(sft)
    ev["sft_sha256"] = sha256(sft)

    # 1. halo launch --dry_run prints the argv that would be exec'd
    env = {**os.environ, "PYTHONPATH": str(root)}
    cfg = a.recipe or (root / "competition" / "configs" / "interp-round1-mini-lora.yaml")
    if not Path(cfg).is_file():
        fail("recipe", f"missing {cfg}")
        a.out.write_text(json.dumps(ev, indent=1) + "\n")
        return 1
    proc = subprocess.run(
        [sys.executable, "-m", "halo.cli", "launch", "sft", str(Path(cfg).resolve()), "--dry_run"],
        cwd=str(root), env=env, text=True, capture_output=True,
    )
    ev["halo_launch_dry_run"] = {"rc": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr[-2000:]}
    if proc.returncode != 0:
        fail("halo_launch_dry_run", f"rc {proc.returncode}", stdout=proc.stdout[-500:], stderr=proc.stderr[-500:])
    else:
        argv_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if str(sft) in argv_line or "scripts/training/sft.py" in argv_line:
            ok("halo_launch_dry_run", argv=argv_line)
        else:
            fail("halo_launch_dry_run", "dry-run argv did not mention scripts/training/sft.py", argv=argv_line)

    # 2. training_methods / train_with_gate resolve the same file
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "competition" / "interp_env"))
    from halo.cli import training_methods, _lookup, build_launch_command, REPO_ROOT
    # Importing halo binds REPO_ROOT to this checkout only if halo was loaded from here.
    import halo
    ev["halo_file"] = halo.__file__
    ev["halo_cli_repo_root_on_import"] = str(Path(halo.cli.REPO_ROOT).resolve()) if hasattr(halo, "cli") else None
    index = training_methods(root)
    resolved = Path(_lookup(index, "sft", "method", root)).resolve()
    ev["resolved_sft"] = str(resolved)
    if resolved == sft.resolve() and sha256(resolved) == ev["sft_sha256"]:
        ok("training_methods_sft", path=str(resolved), sha256=ev["sft_sha256"], n_methods=len(index))
    else:
        fail("training_methods_sft", "resolved path is not the checkout's scripts/training/sft.py",
             resolved=str(resolved), expected=str(sft))

    argv = build_launch_command(resolved, Path(cfg).resolve(), nproc=1, args=[], accelerate_config=None, port=None, numa_binding=None)
    ev["build_launch_command"] = [str(x) for x in argv]
    if Path(argv[1]).resolve() == sft.resolve():
        ok("build_launch_command", argv=[str(x) for x in argv])
    else:
        fail("build_launch_command", "position 1 is not tip sft.py", argv=[str(x) for x in argv])

    # train_with_gate --resolve-only (from the checkout, after we copy or symlink the wrapper if present)
    wrapper = root / "competition" / "repro" / "train_with_gate.py"
    if wrapper.is_file():
        proc2 = subprocess.run(
            [sys.executable, str(wrapper), str(Path(cfg).resolve()), "--resolve-only"],
            cwd=str(root), env=env, text=True, capture_output=True,
        )
        ev["train_with_gate_resolve"] = {"rc": proc2.returncode, "stdout": proc2.stdout.strip(), "stderr": proc2.stderr[-1000:]}
        if proc2.returncode == 0 and str(sft) in proc2.stdout:
            ok("train_with_gate_resolve", stdout=proc2.stdout.strip())
        else:
            fail("train_with_gate_resolve", "wrapper did not print the tip sft.py path", rc=proc2.returncode,
                 stdout=proc2.stdout[-500:], stderr=proc2.stderr[-500:])
    else:
        fail("train_with_gate_resolve", f"wrapper missing at {wrapper}")

    # 3. resolve_vlm_run(..., checkpoint_probe=)
    calls = resolve_vlm_kwargs(sft)
    ev["resolve_vlm_run_kwargs"] = calls
    if calls and all("checkpoint_probe" in k and "vlm_checkpoint" not in k for k in calls):
        ok("checkpoint_probe", n_calls=len(calls), kwargs=calls)
    else:
        fail("checkpoint_probe", "expected checkpoint_probe= and no vlm_checkpoint=", calls=calls)

    # 4. config parse, as far as CPU allows
    if a.recipe and a.data and Path(a.data).is_file():
        import tempfile, yaml
        from halo.configs.sft import SFTScriptArguments
        from halo.configs.parallelism_arguments import ParallelismArguments
        from halo.configs.script_arguments import ModelArguments
        from trl import SFTConfig
        from halo.entrypoints.script import parse_script_args
        c = yaml.safe_load(Path(cfg).read_text())
        c["dataset"] = [str(Path(a.data).resolve())]
        c["output_dir"] = str(Path(tempfile.mkdtemp(prefix="sft-prove-out-")))
        c["report_to"] = "none"
        c["use_cpu"] = True
        derived = Path(tempfile.mkdtemp(prefix="sft-prove-cfg-")) / "config.yaml"
        derived.write_text(yaml.safe_dump(c, sort_keys=False))
        sys.argv = ["sft.py", str(derived)]
        args, sft_config, model_config, dist_args = parse_script_args(
            SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
        )
        ev["parsed"] = {
            "model": model_config.model_name_or_path,
            "packing": bool(sft_config.packing),
            "max_length": sft_config.max_length,
            "gradient_accumulation_steps": sft_config.gradient_accumulation_steps,
            "use_peft": bool(getattr(model_config, "use_peft", False)),
            "lora_target_modules": getattr(model_config, "lora_target_modules", None),
            "dataset": list(args.dataset),
            "use_cpu": True,
        }
        if ev["parsed"]["model"] == "thinkingmachines/Inkling-2-Mini" and ev["parsed"]["gradient_accumulation_steps"] == 16:
            ok("config_parse", **ev["parsed"])
        else:
            fail("config_parse", "unexpected parsed fields", **ev["parsed"])
        from halo.data.sources.loading import load_datasets_auto
        from halo.entrypoints.data_setup import template_column_kwargs
        ds, pre = load_datasets_auto(
            args.dataset, args.test_size, args.dataset_ratio, data_parallel_rank=0, data_parallel_size=1,
            template_columns=template_column_kwargs(args), conversation_field=args.conversation_field,
        )
        # ds is typically a DatasetDict
        sizes = {split: len(ds[split]) for split in ds} if hasattr(ds, "keys") else {"_": len(ds)}
        ev["dataset_sizes"] = sizes
        ev["preprocessed"] = bool(pre)
        if sizes.get("train") == 2275 and sizes.get("test", sizes.get("eval", 0)) == 47:
            ok("data_load", sizes=sizes, preprocessed=bool(pre))
        else:
            # still record; 2275/47 is the known split at test_size 0.02
            if sum(sizes.values()) == 2322:
                ok("data_load", sizes=sizes, preprocessed=bool(pre), note="row count 2322, split labels differ")
            else:
                fail("data_load", "unexpected split sizes", sizes=sizes)
    else:
        ev["config_parse"] = "skipped (no --data)"

    ev["all_pass"] = all(v.get("pass") for v in ev["checks"].values())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ev, indent=1, default=str) + "\n")
    print("ALL_PASS" if ev["all_pass"] else "SOME_FAILED", "wrote", a.out, flush=True)
    return 0 if ev["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

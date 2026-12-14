#!/usr/bin/env python3
"""Launch Halo SFT through the same resolved entrypoint as `halo launch sft`, with the health gate installed.

`halo.cli.launch` uses os.execvpe, which would drop an in-parent-process callback patch. This wrapper
resolves `scripts/training/sft.py` the same way `halo launch` does (`halo.cli.training_methods`),
installs the gate, and runpy-executes that file in-process so the callback lives in the trainer process.

Usage: python competition/repro/train_with_gate.py CONFIG.yaml [--resolve-only]
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

_REPRO = Path(__file__).resolve().parent
_INTERP = _REPRO.parent
_ENV = _INTERP / "interp_env"
if str(_ENV) not in sys.path:
    sys.path.insert(0, str(_ENV))

from sft_health_gate import install, load_gate_config  # noqa: E402


def resolve_sft_script(root: Path) -> Path:
    """The script `halo launch sft` would exec: the 'sft' entry in training_methods(root)."""
    from halo.cli import training_methods, _lookup
    return Path(_lookup(training_methods(root), "sft", "method", root)).resolve()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    resolve_only = "--resolve-only" in args
    args = [a for a in args if a != "--resolve-only"]
    if not args:
        print("usage: train_with_gate.py CONFIG.yaml [--resolve-only]", file=sys.stderr)
        return 64
    config = Path(args[0]).resolve()
    if not config.is_file():
        print(f"train_with_gate: config not found: {config}", file=sys.stderr)
        return 64
    root = Path.cwd().resolve()
    try:
        script = resolve_sft_script(root)
    except Exception as e:
        print(f"train_with_gate: could not resolve sft script under {root}: {e}", file=sys.stderr)
        return 1
    print(f"train_with_gate: root={root}", flush=True)
    print(f"train_with_gate: sft_script={script}", flush=True)
    if resolve_only:
        return 0
    gate_path = Path(os.environ.get("HALO_SFT_HEALTH_GATE") or (_INTERP / "configs" / "sft_health_gate.yaml"))
    cfg = load_gate_config(gate_path if gate_path.is_file() else None)
    print(f"train_with_gate: health_gate={cfg}", flush=True)
    install(cfg)
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    sys.argv = [str(script), str(config), *args[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

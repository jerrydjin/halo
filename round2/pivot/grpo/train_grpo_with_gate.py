#!/usr/bin/env python3
"""Run Halo's own offline GRPO (scripts/training/grpo/offline.py, the script `halo launch grpo/offline` execs) in-process with
(1) the existing fail-fast health gate (competition/interp_env/sft_health_gate.py, thresholds from $HALO_SFT_HEALTH_GATE),
(2) our metrics recorder + deadline stop-and-save ($PIVOT_GRPO_OUT, $PIVOT_GRPO_STOP_TS epoch seconds).
Usage: python train_grpo_with_gate.py CONFIG.yaml [--resolve-only]. Run from the repo / /workspace root."""
from __future__ import annotations
import os, runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, Path("/workspace/competition/interp_env"), Path.cwd() / "competition" / "interp_env", Path("/workspace/halo-pkg/repo/competition/interp_env")):
    if p.is_dir() and str(p) not in sys.path: sys.path.insert(0, str(p))


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv); resolve_only = "--resolve-only" in args; args = [a for a in args if a != "--resolve-only"]
    if not args: print("usage: train_grpo_with_gate.py CONFIG.yaml [--resolve-only]", file=sys.stderr); return 64
    root = Path.cwd().resolve(); script = root / "scripts" / "training" / "grpo" / "offline.py"
    if not script.is_file(): print(f"train_grpo_with_gate: {script} not found", file=sys.stderr); return 1
    print(f"train_grpo_with_gate: root={root} script={script}", flush=True)
    if resolve_only: return 0
    import sft_health_gate as G, grpo_callbacks as C
    gate = G.load_gate_config(os.environ.get("HALO_SFT_HEALTH_GATE") or None); print(f"train_grpo_with_gate: health_gate={gate}", flush=True)
    G.install(gate)
    stop = float(os.environ.get("PIVOT_GRPO_STOP_TS", "0") or 0) or None
    C.install(os.environ.get("PIVOT_GRPO_OUT", "/tmp/grpo_out"), stop)
    sys.path.insert(0, str(root)); os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    sys.argv = [str(script), str(Path(args[0]).resolve()), *args[1:]]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

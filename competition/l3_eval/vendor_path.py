"""The one path shim for the L3 eval: put vendor/ and competition/interp_env on sys.path and import the frozen modules from there only.

The vendored files are verbatim, so they still prepend /workspace/halo-staging/... to sys.path when imported. Importing every module
they need from the repo first (sys.modules then serves those names), and purging the staging entries afterwards, keeps the eval
independent of that box. `load()` raises if any frozen module was resolved from outside these two directories.
"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
INTERP_ENV = HERE.parent / "interp_env"
STAGING_PREFIX = "/workspace/halo-staging"
# Order matters: dependencies before dependents, interp_env modules before the vendored ladder that imports them.
INTERP_MODULES = ("toy", "scorer", "protocol", "iprotocol", "tools", "loop", "solver_r1")
VENDOR_MODULES = ("toy_scaled", "build_ladder", "ladder_score", "second_pass", "thinking", "report", "verifiers", "run_eval",
                  "pivot_stage_eval", "pivot_stage_screen", "analyze_screen")


def _purge_staging_paths():
    sys.path[:] = [p for p in sys.path if not str(p).startswith(STAGING_PREFIX)]


def load():
    """Import the frozen modules from vendor/ and competition/interp_env. Returns {name: module}; raises on a module from elsewhere."""
    for d in (str(INTERP_ENV), str(VENDOR)):
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    _purge_staging_paths()
    mods = {}
    for name in INTERP_MODULES + VENDOR_MODULES:
        mods[name] = importlib.import_module(name)
        _purge_staging_paths()
    for name, m in mods.items():
        where = Path(m.__file__).resolve().parent
        want = INTERP_ENV if name in INTERP_MODULES else VENDOR
        if where != want:
            raise ImportError(f"frozen module {name} resolved from {where}, expected {want}; a module of that name was imported before the shim")
    return mods

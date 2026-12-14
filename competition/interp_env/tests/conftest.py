"""Puts competition/interp_env on sys.path (the env modules import each other as top-level modules, as they did in halo-staging)."""
import sys
from pathlib import Path

ENV = Path(__file__).resolve().parents[1]
if str(ENV) not in sys.path:
    sys.path.insert(0, str(ENV))

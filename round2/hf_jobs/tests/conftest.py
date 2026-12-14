"""Shared paths for the TL-20 HF Jobs tests. Everything runs offline on CPU."""
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
HF_JOBS = TESTS.parent
REPO = HF_JOBS.parents[1]
FIXTURE_DATA = TESTS / "fixtures" / "data"
for p in (str(HF_JOBS), str(REPO / "competition" / "l3_eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

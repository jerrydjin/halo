"""r1_leak_check on the regenerated training rows: 0 violations on the real rows, and every planted leak is caught."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

ENV = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rows_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("regen")
    p = subprocess.run([sys.executable, str(ENV / "build_round1.py"), "560"], env=dict(os.environ, OUT_DIR=str(d)), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-1500:]
    return d / "interp_round1.jsonl"


def test_real_rows_clean_and_plants_all_caught(rows_file):
    p = subprocess.run([sys.executable, str(ENV / "r1_leak_check.py"), str(rows_file), "--plant", "3"], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    blobs, depth, start = [], 0, None
    for i, ch in enumerate(p.stdout):          # the script prints two JSON objects with other lines between them
        if ch == "{":
            start = i if depth == 0 else start; depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blobs.append(json.loads(p.stdout[start:i + 1]))
    first, plant = blobs[0], blobs[1]
    assert first["rows_checked"] == 2322 and first["rows_with_violations"] == 0
    assert plant["planted"] == 30 and plant["caught"] == 30 and plant["missed"] == []


def test_leak_check_flags_a_leaky_row_with_exit_code_1(rows_file, tmp_path):
    rows = [json.loads(l) for l in rows_file.read_text().splitlines()[:5]]
    r = next(x for x in rows if x["turn"] == 0)
    r["messages"][-1]["reasoning_content"] += "\nSo: the gate is f1 AND f2."
    bad = tmp_path / "bad.jsonl"; bad.write_text(json.dumps(r) + "\n")
    p = subprocess.run([sys.executable, str(ENV / "r1_leak_check.py"), str(bad)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and '"rows_with_violations": 1' in p.stdout

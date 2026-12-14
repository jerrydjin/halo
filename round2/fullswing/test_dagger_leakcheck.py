import json
from pathlib import Path

from dagger_leakcheck import dagger_leak_report_ok

COMMITTED = Path(__file__).resolve().parent / "data" / "dagger" / "leak_report.json"


def _write(tmp_path, **over):
    rep = json.loads(COMMITTED.read_text())
    for k, v in over.items():
        if v is KeyError:
            rep.pop(k)
        else:
            rep[k] = v
    p = tmp_path / "leak_report.json"
    p.write_text(json.dumps(rep))
    return p


def test_committed_report_passes():
    got = dagger_leak_report_ok(COMMITTED)
    assert got == {"ok": True, "n": 60, "violations": {}}


def test_nonempty_violations_fail(tmp_path):
    got = dagger_leak_report_ok(_write(tmp_path, violations={"610013": ["exact"]}))
    assert got["ok"] is False and got["violations"] == {"610013": ["exact"]}


def test_pass_false_fails(tmp_path):
    assert dagger_leak_report_ok(_write(tmp_path, **{"pass": False}))["ok"] is False


def test_zero_n_fails(tmp_path):
    assert dagger_leak_report_ok(_write(tmp_path, n=0))["ok"] is False


def test_missing_file_fails(tmp_path):
    got = dagger_leak_report_ok(tmp_path / "nope.json")
    assert got["ok"] is False and "error" in got


def test_missing_violations_key_fails(tmp_path):
    got = dagger_leak_report_ok(_write(tmp_path, violations=KeyError))
    assert got["ok"] is False and "violations" in got["error"]


def test_malformed_json_fails(tmp_path):
    p = tmp_path / "leak_report.json"
    p.write_text("{not json")
    assert dagger_leak_report_ok(p)["ok"] is False

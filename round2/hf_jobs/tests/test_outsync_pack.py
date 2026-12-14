"""outsync.py, sync_run.py and pack.py."""
import json
import signal
import subprocess
import sys
import time

import pack
import pytest
from conftest import HF_JOBS, REPO
from outsync import OutSync


def test_mirrors_new_and_changed_files(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "a").mkdir(parents=True)
    (src / "a" / "x.json").write_text("1")
    s = OutSync(src, dst, every_s=3600, log=lambda m: None)
    assert s.sync_once() == 1 and (dst / "a" / "x.json").read_text() == "1"
    assert s.sync_once() == 0                                    # unchanged: no copy
    (src / "a" / "x.json").write_text("22")
    (src / "y.txt").write_text("y")
    assert s.sync_once() == 2 and (dst / "a" / "x.json").read_text() == "22" and (dst / "y.txt").read_text() == "y"
    assert not list(dst.rglob("*.tmp"))


def test_timer_syncs_while_running(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with OutSync(src, dst, every_s=0.05, log=lambda m: None):
        (src / "r.jsonl").write_text("rec\n")
        deadline = time.time() + 5
        while not (dst / "r.jsonl").exists() and time.time() < deadline:
            time.sleep(0.02)
        assert (dst / "r.jsonl").read_text() == "rec\n"


def test_final_sync_on_exception(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    with pytest.raises(ZeroDivisionError):
        with OutSync(src, dst, every_s=3600, log=lambda m: None):
            (src / "partial.json").write_text("{}")
            1 / 0
    assert (dst / "partial.json").read_text() == "{}"
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL     # handlers restored


def test_failures_are_counted_never_raised(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "f").write_text("x")
    blocker = tmp_path / "dst"
    blocker.write_text("a file where the remote dir should be")
    msgs = []
    s = OutSync(src, blocker, every_s=3600, log=msgs.append)
    assert s.sync_once() == 0 and s.failures == 1 and msgs
    s.stop()
    assert s.failures == 2


def test_sync_run_exit_code_and_sigterm(tmp_path):
    cmd = [sys.executable, str(HF_JOBS / "sync_run.py"), "--local", str(tmp_path / "o"), "--remote", str(tmp_path / "r"), "--every", "100", "--"]
    r = subprocess.run(cmd + [sys.executable, "-c", f"open(r'{tmp_path / 'o' / 'done.txt'}', 'w').write('ok'); raise SystemExit(5)"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 5 and (tmp_path / "r" / "done.txt").read_text() == "ok"
    p = subprocess.Popen(cmd + [sys.executable, "-c", f"open(r'{tmp_path / 'o' / 'part.txt'}', 'w').write('p'); import time; time.sleep(60)"])
    deadline = time.time() + 10
    while not (tmp_path / "o" / "part.txt").exists() and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=30) == 128 + signal.SIGTERM
    assert (tmp_path / "r" / "part.txt").read_text() == "p"


# ------------------------------------------------------------------ pack

def test_pack_manifest_and_exclusions(tmp_path):
    (HF_JOBS / "__pycache__").mkdir(exist_ok=True)
    code_dir, m = pack.build_pack(tmp_path, "deadbeef")
    assert code_dir == tmp_path / "code" / "deadbeef"
    man = json.loads((code_dir / "PACK_MANIFEST.json").read_text())
    assert man == m and man["n_files"] == len(man["files"]) and man["git_sha"] == "deadbeef"
    assert man["total_bytes"] == sum((code_dir / f).stat().st_size for f in man["files"])
    for rel, sha in man["files"].items():
        assert pack.sha256(code_dir / rel) == sha == pack.sha256(REPO / rel)
    names = set(man["files"])
    assert "competition/l3_eval/vendor/run_eval.py" in names and "round2/hf_jobs/ifeval_vendor/utils.py" in names
    assert "round2/hf_jobs/job_entry.sh" in names and "round2/pivot/screen100/out/records.json" in names
    assert not any("/tests/" in n or "__pycache__" in n or n.endswith("state.json") for n in names if n.startswith("round2/hf_jobs/"))
    assert not any("__pycache__" in n for n in names)


def test_pack_self_check_catches_a_missing_file(tmp_path):
    code_dir, _ = pack.build_pack(tmp_path, "cafe")
    (code_dir / "competition/interp_env/iprotocol.py").unlink()
    with pytest.raises(RuntimeError, match="iprotocol.py"):
        pack.self_check(code_dir)


def test_packed_l3_dry_run_runs_from_the_pack_alone(tmp_path):
    code_dir, _ = pack.build_pack(tmp_path, "beef")
    r = subprocess.run([sys.executable, "competition/l3_eval/l3_eval.py", "--adapter", "X", "--seeds", "3", "--dry-run"], cwd=code_dir,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "DRYRUN_OK", r.stdout[-2000:] + r.stderr[-2000:]

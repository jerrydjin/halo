#!/usr/bin/env python3
"""Run one command while OutSync mirrors its output dir to the bucket; sync on every exit path.

    python3 round2/hf_jobs/sync_run.py --local /tmp/out --remote /bucket/out/RUN [--every 60] -- CMD...

SIGTERM/SIGINT are forwarded to the child; after the child exits (or GRACE_S passes) the last sync runs and this process exits with
the child's code (128 + signal if it was signalled). Run it with `exec` so it receives the job's stop signal directly.
"""
import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from outsync import OutSync  # noqa: E402

GRACE_S = 20


def run(local, remote, cmd, every_s=60):
    Path(local).mkdir(parents=True, exist_ok=True)
    sync = OutSync(local, remote, every_s=every_s)
    got = {}
    child = None

    def forward(signum, frame):
        got.setdefault("sig", signum)
        got.setdefault("at", time.monotonic())
        if child is not None and child.poll() is None:
            child.send_signal(signum)

    sync.start()
    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}   # replaces OutSync's handlers
    rc = 1
    try:
        child = subprocess.Popen(cmd)
        while True:
            try:
                rc = child.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                if "at" in got and time.monotonic() - got["at"] > GRACE_S:
                    child.kill()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        sync.__exit__(None, None, None)       # last sync, original handlers back
    if "sig" in got:
        return 128 + got["sig"]
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("usage: sync_run.py --local DIR --remote DIR [--every S] -- CMD...")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--every", type=float, default=60)
    args = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    if not cmd:
        raise SystemExit("sync_run.py: no command after --")
    return run(args.local, args.remote, cmd, args.every)


if __name__ == "__main__":
    sys.exit(main())

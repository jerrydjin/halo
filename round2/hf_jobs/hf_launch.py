#!/usr/bin/env python3
"""TL-20 HF Jobs launcher with spend guard. Runs on the box, never in a job. Dry by default.

    python3 round2/hf_jobs/hf_launch.py {preflight|l3|general|status|settle} --bucket OWNER/NAME [--code-sha SHA] [--pass N]
        [--flavor F] [--timeout S] [--adapter-rel adapter/ckpt50] [--state round2/hf_jobs/state.json] [--cap-usd 25]
        [--job-args "..."] [--offline] [--launch --autorecharge-off-confirmed "<who/when>"]

A launch needs both --launch and --autorecharge-off-confirmed. No secret is ever passed (-s/--secrets is refused); the hf CLI uses
its own login. HF_TOKEN is never read here except by guard.read_balance, which never prints it.
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import guard  # noqa: E402

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEFAULT_FLAVOR = {"preflight": "cpu-upgrade", "l3": "h200", "general": "h200"}
DEFAULT_TIMEOUT_S = {"preflight": 1800, "l3": 4680, "general": 6300}
LAUNCH_KINDS = tuple(DEFAULT_FLAVOR)
FINISHED_STAGES = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED", "FAILED", "TIMEOUT"}
TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{8,}")
SECRET_FLAGS = {"-s", "--secrets", "--secrets-file"}


def run_cmd(argv):
    """The one subprocess runner (tests inject their own). Returns (returncode, stdout, stderr)."""
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def job_tag(kind, pass_n=None):
    return f"tl20-{kind}" + (f"-pass{pass_n}" if kind == "l3" else "")


def reject_unsafe_argv(argv):
    """Raises ValueError on a secrets flag or token-like text anywhere in argv."""
    for a in argv:
        if a in SECRET_FLAGS or a.startswith(("--secrets=", "--secrets-file=")):
            raise ValueError(f"refusing argv: secrets flag {a!r} is never passed to a job")
        if TOKEN_RE.search(a):
            raise ValueError("refusing argv: an element looks like an HF token")
    return argv


def build_argv(kind, bucket, code_sha, flavor, timeout_s, pass_n=None, job_args=()):
    """The exact `hf jobs run` argv for one job."""
    if kind not in LAUNCH_KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", bucket or ""):
        raise ValueError(f"--bucket must be OWNER/NAME, got {bucket!r}")
    if not re.fullmatch(r"[0-9a-f]{7,40}", code_sha or ""):
        raise ValueError(f"--code-sha must be a lowercase hex git sha, got {code_sha!r}")
    if kind == "l3" and pass_n not in (1, 2):
        raise ValueError("--pass must be 1 or 2 for l3")
    entry_args = [kind] + ([str(pass_n)] if kind == "l3" else []) + list(job_args)
    argv = ["hf", "jobs", "run", "--detach", "--flavor", flavor, "--timeout", f"{int(timeout_s)}s", "--name", job_tag(kind, pass_n),
            "--label", "tl=20", "-e", f"CODE_SHA={code_sha}", "-e", "HF_HOME=/tmp/hf", "-e", "HF_XET_HIGH_PERFORMANCE=1",
            "-e", "PYTHONUNBUFFERED=1", "-v", f"hf://buckets/{bucket}:/bucket", IMAGE,
            "--", "bash", f"/bucket/code/{code_sha}/round2/hf_jobs/job_entry.sh"] + entry_args
    return reject_unsafe_argv(argv)


def _rate_from_entry(e):
    """USD/min from one `hf jobs hardware --json` row ({"cost/min": "$0.0833", "cost/hour": "$5.00", ...}); None if absent."""
    for key, per in (("cost/min", 1), ("cost/hour", 60)):
        v = e.get(key)
        m = re.fullmatch(r"\s*\$?\s*([\d.]+)\s*", str(v)) if v is not None else None
        if m:
            return float(m.group(1)) / per
    return None


def check_live_rate(flavor, runner):
    """A warning line comparing the table rate with `hf jobs hardware --json`; never raises."""
    try:
        rc, out, _ = runner(["hf", "jobs", "hardware", "--json"])
        rows = json.loads(out) if rc == 0 else None
    except Exception as e:  # the live check is advisory
        return f"live rate check skipped ({type(e).__name__})"
    if isinstance(rows, dict):
        rows = rows.get("hardware") or rows.get("items") or list(rows.values())
    for e in rows or []:
        if isinstance(e, dict) and flavor in (e.get("name"), e.get("flavor"), e.get("id")):
            live = _rate_from_entry(e)
            if live is None:
                return "live rate check: no price field found"
            table = guard.RATES_USD_PER_MIN[flavor]
            if abs(live - table) > 0.01 * table:
                return f"WARNING: live rate {live:.4f}/min differs from the table {table:.4f}/min by more than 1%"
            return f"live rate {live:.4f}/min matches the table"
    return "live rate check skipped (flavor not in `hf jobs hardware` output)"


def parse_job_id(stdout):
    m = re.findall(r"\b[0-9a-f]{20,40}\b", stdout)
    if m:
        return m[-1]
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    return lines[-1].split()[-1] if lines else None


def launch(args, runner=run_cmd, balance_reader=guard.read_balance, out=print):
    """Dry: print the argv and the guard report. With --launch: submit if the guard passes and record the job. Returns an exit code."""
    flavor = args.flavor or DEFAULT_FLAVOR[args.kind]
    timeout_s = args.timeout if args.timeout is not None else DEFAULT_TIMEOUT_S[args.kind]
    tag = job_tag(args.kind, args.pass_n)
    try:
        argv = build_argv(args.kind, args.bucket, args.code_sha, flavor, timeout_s, args.pass_n, shlex.split(args.job_args or ""))
    except ValueError as e:
        out(f"REFUSED: {e}")
        return 2
    out("argv: " + shlex.join(argv))
    if args.offline:
        if args.launch:
            out("REFUSED: --offline cannot launch (the balance is not read)")
            return 2
        out(f"offline dry run: balance not read; this job's cap would be ${guard.job_cap_usd(flavor, timeout_s):.4f}"
            if flavor in guard.RATES_USD_PER_MIN else f"offline dry run: flavor {flavor!r} has no known rate")
        out(guard.AUTORECHARGE_LINE)
        return 0
    state = guard.load_state(args.state, args.cap_usd)
    v = guard.evaluate(tag, flavor, timeout_s, state, balance_reader, args.cap_usd, args.autorecharge_off_confirmed)
    for line in v.lines:
        out(line)
    if flavor in guard.RATES_USD_PER_MIN:
        out(check_live_rate(flavor, runner))
    if not v.ok:
        for r in v.reasons:
            out(f"REFUSED: {r}")
        return 3
    if not args.launch:
        out("DRY: guard passes; add --launch to submit")
        return 0
    rc, stdout, stderr = runner(argv)
    if rc != 0:
        out(f"LAUNCH FAILED (exit {rc}): {stderr.strip()[-500:]}")
        return 4
    job_id = parse_job_id(stdout)
    guard.record_launch(state, tag, job_id, flavor, timeout_s, v.cap_usd, v.balance_usd)
    state["jobs"][-1]["autorecharge_off_confirmed"] = args.autorecharge_off_confirmed
    guard.save_state(args.state, state)
    out(f"LAUNCHED {tag} job_id={job_id}; state written to {args.state}")
    return 0


def inspect_job(job_id, runner):
    """{'stage', 'message', 'created_at', 'started_at', 'ended_at'} from `hf jobs inspect --json`; stage 'UNKNOWN' if unparsable."""
    rc, out, _ = runner(["hf", "jobs", "inspect", "--json", job_id])
    info = {"stage": "UNKNOWN", "message": None, "created_at": None, "started_at": None, "ended_at": None}
    try:
        data = json.loads(out) if rc == 0 else None
    except ValueError:
        data = None
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return info
    st = data.get("status")
    if isinstance(st, dict):
        info["stage"], info["message"] = st.get("stage") or "UNKNOWN", st.get("message")
    elif isinstance(st, str):
        info["stage"] = st
    info["created_at"] = data.get("createdAt") or data.get("created_at")
    info["started_at"] = data.get("startedAt") or data.get("started_at") or info["created_at"]
    info["ended_at"] = data.get("finishedAt") or data.get("endedAt") or data.get("completedAt") or data.get("ended_at")
    return info


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def status(args, runner=run_cmd, out=print):
    state = guard.load_state(args.state, args.cap_usd)
    jobs = guard.open_jobs(state)
    if not jobs:
        out("no open jobs in the state")
    for j in jobs:
        i = inspect_job(j["job_id"], runner)
        out(f"{j['tag']} {j['job_id']}: stage {i['stage']} start {i['started_at']} end {i['ended_at']}" + (f" ({i['message']})" if i["message"] else ""))
    return 0


def settle(args, runner=run_cmd, balance_reader=guard.read_balance, out=print):
    """Close every finished open job: est_cost from its duration, balance_after from a live read."""
    state = guard.load_state(args.state, args.cap_usd)
    changed = False
    for j in guard.open_jobs(state):
        i = inspect_job(j["job_id"], runner)
        if i["stage"].upper() not in FINISHED_STAGES:
            out(f"{j['tag']}: stage {i['stage']}, not finished; left open")
            continue
        if i["started_at"] and i["ended_at"]:
            dur = _ts(i["ended_at"]) - _ts(i["started_at"])
            j["est_cost_usd"] = guard.est_cost_usd(j["flavor"], dur)
        else:
            out(f"WARNING {j['tag']}: no start/end time in inspect output; est_cost set to the cap")
            j["est_cost_usd"] = j["cap_usd"]
        try:
            j["balance_after"] = balance_reader()["balance_usd"]
        except Exception as e:  # the job still closes; the missing read is reported
            out(f"WARNING {j['tag']}: balance after not read ({e})")
        j["ended_at"] = i["ended_at"] or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        j["final_stage"], j["status"] = i["stage"], guard.CLOSED
        changed = True
        out(f"{j['tag']}: closed, stage {i['stage']}, est_cost ${j['est_cost_usd']:.4f}, balance_after {j['balance_after']}")
    if changed:
        guard.save_state(args.state, state)
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=LAUNCH_KINDS + ("status", "settle"))
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--code-sha")
    ap.add_argument("--pass", dest="pass_n", type=int)
    ap.add_argument("--flavor")
    ap.add_argument("--timeout", type=int, help="seconds")
    ap.add_argument("--adapter-rel", default="adapter/ckpt50", help="adapter path inside the bucket (job_entry.sh pins adapter/ckpt50)")
    ap.add_argument("--state", default=str(HERE / "state.json"))
    ap.add_argument("--cap-usd", type=float, default=guard.DEFAULT_CAP_USD)
    ap.add_argument("--job-args", default="", help="extra args after KIND for job_entry.sh (general: passed to general_check.py)")
    ap.add_argument("--offline", action="store_true", help="dry run without reading the balance (cannot launch)")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--autorecharge-off-confirmed", default=None, metavar="WHO_WHEN")
    args = ap.parse_args(argv)
    if args.adapter_rel != "adapter/ckpt50":
        ap.error("job_entry.sh verifies the sha256 of adapter/ckpt50 only; --adapter-rel must be adapter/ckpt50")
    return args


def main(argv=None, runner=run_cmd, balance_reader=guard.read_balance, out=print):
    args = parse_args(argv)
    if args.kind == "status":
        return status(args, runner, out)
    if args.kind == "settle":
        return settle(args, runner, balance_reader, out)
    return launch(args, runner, balance_reader, out)


if __name__ == "__main__":
    sys.exit(main())

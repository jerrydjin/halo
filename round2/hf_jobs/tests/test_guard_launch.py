"""guard.py and hf_launch.py: every refusal path, the pass path, the state ledger, the exact argv, status and settle."""
import io
import json
import urllib.error

import guard
import hf_launch
import pytest

BUCKET, SHA = "jerrydjin/halo-tl20-eval", "0123456789abcdef0123456789abcdef01234567"
FAKE_TOKEN = "hf_" + "A1b2C3d4E5f6G7h8I9j0" + "KlMnOpQr"     # assembled so no token-shaped literal sits in the file
GOLDEN_L3_PASS1 = (
    "hf jobs run --detach --flavor h200 --timeout 4680s --name tl20-l3-pass1 --label tl=20 -e CODE_SHA=" + SHA
    + " -e HF_HOME=/tmp/hf -e HF_XET_HIGH_PERFORMANCE=1 -e PYTHONUNBUFFERED=1 -v hf://buckets/jerrydjin/halo-tl20-eval:/bucket"
    " public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /bucket/code/" + SHA + "/round2/hf_jobs/job_entry.sh l3 1")


def bal(x):
    return lambda: {"balance_usd": x, "balances": [{"name": "coupon", "expires_at": "2027-12-02"}]}


def failing_reader():
    raise guard.BalanceError("billing API returned HTTP 401")


def ev(state=None, reader=bal(170.0), flavor="h200", timeout=4680, tag="tl20-l3-pass1", confirmed="Jerry 2026-12-08 23:50 UK"):
    return guard.evaluate(tag, flavor, timeout, state or guard.empty_state(), reader, 25.0, confirmed)


# ------------------------------------------------------------------ guard

def test_caps_match_the_prereg_plus_one_minute():
    assert guard.job_cap_usd("h200", 4680) == round(79 * 0.0833, 4) == 6.5807
    assert guard.job_cap_usd("h200", 6300) == round(106 * 0.0833, 4)
    assert guard.job_cap_usd("cpu-upgrade", 1800) == round(31 * 0.0005, 4)
    total = 2 * guard.job_cap_usd("h200", 4680) + guard.job_cap_usd("h200", 6300) + guard.job_cap_usd("cpu-upgrade", 1800)
    assert total < 25.0


def test_pass_path_reports_every_line():
    v = ev()
    assert v.ok and v.reasons == []
    text = "\n".join(v.lines)
    for key in ("balance:", "baseline:", "spent so far:", "committed caps:", "this cap:", "headroom after:", guard.AUTORECHARGE_LINE):
        assert key in text
    assert "$170.0000" in text and "coupon" in text


@pytest.mark.parametrize("kwargs, why", [
    ({"reader": failing_reader}, "balance cannot be read"),
    ({"reader": bal(5.0)}, "below this job's cap"),
    ({"flavor": "h100"}, "no known rate"),
    ({"timeout": None}, "timeout is missing"),
    ({"timeout": 7201}, "> 7200s"),
    ({"confirmed": None}, "--autorecharge-off-confirmed"),
    ({"confirmed": "  "}, "--autorecharge-off-confirmed"),
])
def test_each_refusal(kwargs, why):
    v = ev(**kwargs)
    assert not v.ok and any(why in r for r in v.reasons), v.reasons
    assert guard.AUTORECHARGE_LINE in v.lines


def test_refuses_duplicate_tag_even_when_closed():
    st = guard.empty_state()
    guard.record_launch(st, "tl20-l3-pass1", "j1", "h200", 4680, 6.58, 170.0)
    st["jobs"][0]["status"] = guard.CLOSED
    v = ev(state=st)
    assert not v.ok and any("one launch per tag" in r for r in v.reasons)


def test_refuses_when_spend_plus_open_caps_exceed_total():
    st = guard.empty_state()
    guard.record_launch(st, "tl20-preflight", "j0", "cpu-upgrade", 1800, 0.0155, 170.0)
    guard.record_launch(st, "tl20-l3-pass1", "j1", "h200", 4680, 6.5807, 170.0)
    guard.record_launch(st, "tl20-l3-pass2", "j2", "h200", 4680, 6.5807, 170.0)
    # balance 162: spent 8, open caps 13.18, + general 8.83 = 30 > 25
    v = ev(state=st, reader=bal(162.0), tag="tl20-general", timeout=6300)
    assert not v.ok and any("> total cap" in r for r in v.reasons)
    # once the two L3 jobs are settled, their caps no longer count; actual spend does
    for j in st["jobs"]:
        j["status"] = guard.CLOSED
    v = ev(state=st, reader=bal(162.0), tag="tl20-general", timeout=6300)
    assert v.ok, v.reasons


def test_record_launch_writes_baseline_only_once():
    st = guard.empty_state()
    guard.record_launch(st, "a", "j1", "h200", 60, 0.2, 170.0, now="t1")
    guard.record_launch(st, "b", "j2", "h200", 60, 0.2, 160.0, now="t2")
    assert (st["baseline_usd"], st["baseline_read_at"]) == (170.0, "t1")
    assert [j["status"] for j in st["jobs"]] == ["launched", "launched"]


def test_state_roundtrip(tmp_path):
    p = tmp_path / "state.json"
    assert guard.load_state(p) == guard.empty_state()
    st = guard.record_launch(guard.empty_state(), "a", "j1", "h200", 60, 0.2, 170.0)
    guard.save_state(p, st)
    assert guard.load_state(p) == st


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_read_balance_parses_and_never_leaks_the_token():
    seen = {}

    def urlopen(req, timeout):
        seen["auth"] = req.get_header("Authorization")
        return _Resp(json.dumps({"balanceUsd": 170.0, "balances": [{"name": "c1", "expiresAt": "2026-12-30", "amountUsd": 20}]}).encode())

    got = guard.read_balance(urlopen=urlopen, token_finder=lambda: FAKE_TOKEN)
    assert got == {"balance_usd": 170.0, "balances": [{"name": "c1", "expires_at": "2026-12-30"}]}
    assert seen["auth"] == "Bearer " + FAKE_TOKEN

    def denied(req, timeout):
        raise urllib.error.HTTPError(guard.BILLING_URL, 401, "Unauthorized " + FAKE_TOKEN, {}, None)

    with pytest.raises(guard.BalanceError) as e:
        guard.read_balance(urlopen=denied, token_finder=lambda: FAKE_TOKEN)
    assert FAKE_TOKEN not in str(e.value) and e.value.__cause__ is None
    with pytest.raises(guard.BalanceError, match="no HF token"):
        guard.read_balance(urlopen=urlopen, token_finder=lambda: None)
    with pytest.raises(guard.BalanceError, match="balanceUsd"):
        guard.parse_balance({"balance": 3})


# ------------------------------------------------------------------ command builder

def test_golden_argv():
    argv = hf_launch.build_argv("l3", BUCKET, SHA, "h200", 4680, pass_n=1)
    assert " ".join(argv) == GOLDEN_L3_PASS1
    assert "-s" not in argv and "--secrets" not in argv and not any(hf_launch.TOKEN_RE.search(a) for a in argv)
    pre = hf_launch.build_argv("preflight", BUCKET, SHA, "cpu-upgrade", 1800)
    assert pre[pre.index("--name") + 1] == "tl20-preflight" and pre[-1] == "preflight"
    gen = hf_launch.build_argv("general", BUCKET, SHA, "h200", 6300, job_args=["--resume"])
    assert gen[-2:] == ["general", "--resume"]


@pytest.mark.parametrize("bad", [["-s", "HF_TOKEN"], ["--secrets=HF_TOKEN"], ["--secrets-file", "x"], ["--note", FAKE_TOKEN]])
def test_unsafe_argv_refused(bad):
    with pytest.raises(ValueError):
        hf_launch.reject_unsafe_argv(["hf", "jobs", "run"] + bad)
    with pytest.raises(ValueError):
        hf_launch.build_argv("general", BUCKET, SHA, "h200", 6300, job_args=bad)


@pytest.mark.parametrize("kw", [{"bucket": "nobucket"}, {"code_sha": "HEAD"}, {"pass_n": 3}, {"kind": "train"}])
def test_bad_inputs_refused(kw):
    args = {"kind": "l3", "bucket": BUCKET, "code_sha": SHA, "flavor": "h200", "timeout_s": 4680, "pass_n": 1} | kw
    with pytest.raises(ValueError):
        hf_launch.build_argv(**args)


def test_live_rate_parse():
    rows = [{"name": "h200", "cost/min": "$0.0833", "cost/hour": "$5.00"}, {"name": "cpu-upgrade", "cost/min": "$0.0006"}]
    runner = lambda argv: (0, json.dumps(rows), "")           # noqa: E731
    assert "matches" in hf_launch.check_live_rate("h200", runner)
    assert "WARNING" in hf_launch.check_live_rate("cpu-upgrade", runner)
    assert "skipped" in hf_launch.check_live_rate("h200", lambda argv: (1, "", "err"))


# ------------------------------------------------------------------ launch / status / settle

class Runner:
    def __init__(self, inspect=None):
        self.calls, self.inspect = [], inspect or {}

    def __call__(self, argv):
        self.calls.append(argv)
        if argv[:3] == ["hf", "jobs", "hardware"]:
            return 0, json.dumps([{"name": "h200", "cost/min": "$0.0833"}, {"name": "cpu-upgrade", "cost/min": "$0.0005"}]), ""
        if argv[:3] == ["hf", "jobs", "run"]:
            return 0, "abcdef0123456789abcdef01\n", ""
        if argv[:3] == ["hf", "jobs", "inspect"]:
            return 0, json.dumps([self.inspect[argv[-1]]]), ""
        raise AssertionError(argv)


def run_main(argv, runner, reader=bal(170.0)):
    lines = []
    rc = hf_launch.main(argv, runner=runner, balance_reader=reader, out=lines.append)
    return rc, "\n".join(lines)


def test_dry_by_default_then_launch_then_one_per_tag(tmp_path):
    state = tmp_path / "state.json"
    base = ["l3", "--bucket", BUCKET, "--code-sha", SHA, "--pass", "1", "--state", str(state)]
    r = Runner()
    rc, out = run_main(base, r)
    assert rc == 3 and "--autorecharge-off-confirmed" in out and GOLDEN_L3_PASS1 in out
    rc, out = run_main(base + ["--autorecharge-off-confirmed", "Jerry 23:50 UK"], r)
    assert rc == 0 and "DRY: guard passes" in out and not state.exists()
    assert not any(c[:3] == ["hf", "jobs", "run"] for c in r.calls)
    rc, out = run_main(base + ["--launch"], r)
    assert rc == 3 and not any(c[:3] == ["hf", "jobs", "run"] for c in r.calls)
    rc, out = run_main(base + ["--launch", "--autorecharge-off-confirmed", "Jerry 23:50 UK"], r)
    assert rc == 0 and "LAUNCHED tl20-l3-pass1 job_id=abcdef0123456789abcdef01" in out
    st = json.loads(state.read_text())
    assert st["baseline_usd"] == 170.0 and st["jobs"][0]["cap_usd"] == 6.5807 and st["jobs"][0]["status"] == "launched"
    rc, out = run_main(base + ["--launch", "--autorecharge-off-confirmed", "Jerry 23:50 UK"], r)
    assert rc == 3 and "one launch per tag" in out
    assert sum(1 for c in r.calls if c[:3] == ["hf", "jobs", "run"]) == 1


def test_offline_dry_run_never_launches(tmp_path):
    r = Runner()
    rc, out = run_main(["preflight", "--bucket", BUCKET, "--code-sha", SHA, "--offline", "--state", str(tmp_path / "s.json")], r, failing_reader)
    assert rc == 0 and "cpu-upgrade" in out and "--timeout 1800s" in out and r.calls == []
    rc, out = run_main(["preflight", "--bucket", BUCKET, "--code-sha", SHA, "--offline", "--launch", "--autorecharge-off-confirmed", "x"], r)
    assert rc == 2 and r.calls == []


def test_status_and_settle(tmp_path):
    state = tmp_path / "state.json"
    st = guard.empty_state()
    guard.record_launch(st, "tl20-l3-pass1", "job1", "h200", 4680, 6.5807, 170.0)
    guard.record_launch(st, "tl20-l3-pass2", "job2", "h200", 4680, 6.5807, 170.0)
    guard.save_state(state, st)
    r = Runner({"job1": {"status": {"stage": "COMPLETED", "message": None}, "createdAt": "2026-12-09T10:00:00Z",
                         "startedAt": "2026-12-09T10:00:00Z", "finishedAt": "2026-12-09T10:55:01Z"},
                "job2": {"status": {"stage": "RUNNING"}, "createdAt": "2026-12-09T10:00:00Z"}})
    rc, out = run_main(["status", "--bucket", BUCKET, "--state", str(state)], r)
    assert rc == 0 and "job1: stage COMPLETED" in out and "job2: stage RUNNING" in out
    rc, out = run_main(["settle", "--bucket", BUCKET, "--state", str(state)], r, bal(165.4))
    st = json.loads(state.read_text())
    j1, j2 = st["jobs"]
    assert j1["status"] == "closed" and j1["est_cost_usd"] == round(56 * 0.0833, 4) and j1["balance_after"] == 165.4
    assert j2["status"] == "launched" and "not finished" in out

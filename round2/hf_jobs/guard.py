"""Spend guard for TL-20 HF Jobs: rates, per-job caps, the state ledger and the launch verdict (pure apart from read_balance).

The balance reader is injected everywhere so tests run offline. read_balance never prints, logs or returns the token.
"""
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BILLING_URL = "https://huggingface.co/api/settings/billing/credits"
# USD per minute, from `hf jobs hardware` on 2026-12-08.
RATES_USD_PER_MIN = {"h200": 0.0833, "cpu-upgrade": 0.0005, "rtx-pro-6000": 0.0458, "a100-large": 0.0417, "cpu-basic": 0.0002}
MAX_TIMEOUT_S = 7200
DEFAULT_CAP_USD = 25.0
CLOSED = "closed"
AUTORECHARGE_LINE = "CONFIRM with Jerry that HF auto-recharge is OFF: the billing API may not show it"


class BalanceError(RuntimeError):
    """The balance could not be read. The message never holds the token."""


def job_cap_usd(flavor, timeout_s):
    """Worst-case cost of one job: every started minute up to the timeout, plus one minute. Raises KeyError on an unknown flavor."""
    return round((math.ceil(timeout_s / 60) + 1) * RATES_USD_PER_MIN[flavor], 4)


def _find_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    p = Path(home) / "token"
    if p.is_file():
        return p.read_text().strip()
    return None


def parse_balance(data):
    """{'balance_usd': float, 'balances': [{'name', 'expires_at'}]} from the billing JSON; raises BalanceError when balanceUsd is absent."""
    if not isinstance(data, dict) or not isinstance(data.get("balanceUsd"), (int, float)):
        raise BalanceError("billing response has no numeric balanceUsd")
    rows = []
    for key in ("balances", "credits", "coupons", "grants"):
        for b in data.get(key) or []:
            if isinstance(b, dict):
                rows.append({"name": b.get("name") or b.get("description") or b.get("type") or b.get("id"),
                             "expires_at": b.get("expiresAt") or b.get("expires_at") or b.get("expiry")})
    return {"balance_usd": float(data["balanceUsd"]), "balances": rows}


def read_balance(urlopen=urllib.request.urlopen, token_finder=_find_token):
    """GET the billing credits with the locally stored token. Returns parse_balance(...); raises BalanceError (token never included)."""
    tok = token_finder()
    if not tok:
        raise BalanceError("no HF token in the environment or the hf cache (run `hf auth login`)")
    req = urllib.request.Request(BILLING_URL, headers={"Authorization": "Bearer " + tok, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise BalanceError(f"billing API returned HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise BalanceError(f"billing API unreachable or unreadable ({type(e).__name__})") from None
    return parse_balance(data)


def empty_state(cap_usd=DEFAULT_CAP_USD):
    return {"baseline_usd": None, "baseline_read_at": None, "cap_usd": cap_usd, "jobs": []}


def load_state(path, cap_usd=DEFAULT_CAP_USD):
    p = Path(path)
    if not p.is_file():
        return empty_state(cap_usd)
    return json.loads(p.read_text())


def save_state(path, state):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    os.replace(tmp, p)


def open_jobs(state):
    return [j for j in state.get("jobs", []) if j.get("status") != CLOSED]


@dataclass
class Verdict:
    ok: bool
    reasons: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    balance_usd: float | None = None
    cap_usd: float | None = None
    balances: list = field(default_factory=list)


def evaluate(tag, flavor, timeout_s, state, balance_reader, cap_usd=DEFAULT_CAP_USD, autorecharge_confirmed=None):
    """The launch verdict for one job. Every refusal reason is collected; the report lines are always filled."""
    v = Verdict(ok=True)

    def refuse(msg):
        v.ok = False
        v.reasons.append(msg)

    if flavor not in RATES_USD_PER_MIN:
        refuse(f"flavor {flavor!r} has no known rate ({', '.join(sorted(RATES_USD_PER_MIN))})")
    if timeout_s is None or timeout_s <= 0:
        refuse("timeout is missing")
    elif timeout_s > MAX_TIMEOUT_S:
        refuse(f"timeout {timeout_s}s > {MAX_TIMEOUT_S}s")
    if any(j.get("tag") == tag for j in state.get("jobs", [])):
        refuse(f"a launch tagged {tag!r} is already in the state (one launch per tag)")
    if not (autorecharge_confirmed or "").strip():
        refuse("--autorecharge-off-confirmed \"<who/when>\" is missing")
    if flavor in RATES_USD_PER_MIN and timeout_s and timeout_s > 0:
        v.cap_usd = job_cap_usd(flavor, timeout_s)
    try:
        bal = balance_reader()
        v.balance_usd, v.balances = bal["balance_usd"], bal["balances"]
    except Exception as e:  # any failure to read the balance refuses the launch
        refuse(f"balance cannot be read: {e}")
    baseline = state.get("baseline_usd")
    committed = round(sum(j.get("cap_usd") or 0 for j in open_jobs(state)), 4)
    spent = None
    if v.balance_usd is not None:
        spent = round((baseline - v.balance_usd) if baseline is not None else 0.0, 4)
        if v.cap_usd is not None and v.balance_usd < v.cap_usd:
            refuse(f"balance ${v.balance_usd:.2f} is below this job's cap ${v.cap_usd:.2f}")
        if v.cap_usd is not None and spent + committed + v.cap_usd > cap_usd:
            refuse(f"spent ${spent:.2f} + open caps ${committed:.2f} + this cap ${v.cap_usd:.2f} > total cap ${cap_usd:.2f}")
    headroom = None if spent is None or v.cap_usd is None else round(cap_usd - spent - committed - v.cap_usd, 4)

    def usd(x):
        return "unknown" if x is None else f"${x:.4f}"

    v.lines = [f"job tag:        {tag}  flavor {flavor}  timeout {timeout_s}s",
               f"balance:        {usd(v.balance_usd)}" + "".join(f"\n  credit: {b['name']} (expires {b['expires_at']})" for b in v.balances),
               f"baseline:       {usd(baseline)}" + ("  (absent: the first launch records the live balance)" if baseline is None else ""),
               f"spent so far:   {usd(spent)}",
               f"committed caps: {usd(committed)}  ({len(open_jobs(state))} open job(s))",
               f"this cap:       {usd(v.cap_usd)}",
               f"total cap:      {usd(cap_usd)}",
               f"headroom after: {usd(headroom)}",
               AUTORECHARGE_LINE]
    return v


def record_launch(state, tag, job_id, flavor, timeout_s, cap, balance_before, now=None):
    """Append a launched job; writes the baseline from balance_before only if the state has none."""
    now = now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if state.get("baseline_usd") is None:
        state["baseline_usd"], state["baseline_read_at"] = balance_before, now
    state.setdefault("jobs", []).append({"tag": tag, "job_id": job_id, "flavor": flavor, "timeout_s": timeout_s, "cap_usd": cap,
                                         "launched_at": now, "balance_before": balance_before, "status": "launched",
                                         "balance_after": None, "est_cost_usd": None, "ended_at": None})
    return state


def est_cost_usd(flavor, duration_s):
    return round(math.ceil(max(duration_s, 0) / 60) * RATES_USD_PER_MIN[flavor], 4)

"""Pure-Python side of the full-cap eval wrapper (CPU-importable, no modal import): spend constants, the exact eval_interp argv,
a subprocess spend guard, the per-turn token table, output collection and a CPU self-test (`wrapper_twin`).
The run itself is `--repeats 1 --seed 0` (pass 0 = the round-1 sampling seeds), not the manifest's `--repeats 3`: three passes per arm
at a 2,048-token per-turn cap do not fit the $9.50 budget. Every other protocol value matches the manifest eval_command."""
import hashlib, importlib.util, json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

RATE = 0.001414                 # $/s, one H200
OVERHEAD_USD = 0.06             # CPU + memory margin on top of the GPU rate
HARD_STOP_USD = 9.50
GUARD_MARGIN_USD = 0.30         # the guard trips this far below HARD_STOP_USD so the kill lands under it
ALLOWED_CAPS = (1024, 2048)
TURN_TOKEN_THRESHOLD = 1024     # an episode is eligible for an exact 1,024 re-score if every turn stayed at or under this
EVAL_SCRIPT = "/code/competition/interp_env/eval_interp.py"
ADAPTER_SHA256 = "11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598"   # competition/ckpt50/pins.json
ADAPTER_R, ADAPTER_ALPHA = 16, 32
ARMS = ("base", "trained")
CHILD_ENV_DROP = ("SEED", "REPEATS", "EVAL_OUT")   # eval_interp lets these override the explicit argv; the child never inherits them
SIGTERM_GRACE_S = 15.0


def est_spend(elapsed_s):
    return elapsed_s * RATE + OVERHEAD_USD


def guard_trip_s():
    return (HARD_STOP_USD - GUARD_MARGIN_USD - OVERHEAD_USD) / RATE


def build_eval_cmd(cap, deadline_s, adapter_dir, out_dir):
    """Exact argv of one official eval_interp run (base and trained arm, one model load). Every protocol value is explicit."""
    if cap not in ALLOWED_CAPS:
        raise ValueError("4096 is held for Jerry")
    return [sys.executable, EVAL_SCRIPT, "--adapter", adapter_dir, "--arms", "base,trained", "--repeats", "1", "--seed", "0",
            "--target-seed-start", "20000", "--n-targets", "30", "--rounds", "4", "--limit", "24", "--cap", str(cap),
            "--temperature", "1.0", "--top-p", "1.0", "--effort", "0.1", "--stop-frac", "0.9", "--attn", "eager",
            "--loader", "multimodal", "--deadline-s", str(deadline_s), "--backend", "hf", "--out", out_dir]


def child_env(base=None):
    env = dict(os.environ if base is None else base)
    for k in CHILD_ENV_DROP:
        env.pop(k, None)
    return env


def _signal_group(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def run_guarded(cmd, trip_s, poll_s=2.0, clock=time.monotonic, log_path=None, env=None):
    """Run cmd; once clock() - start >= trip_s, SIGTERM its process group, wait SIGTERM_GRACE_S, then SIGKILL.
    -> {rc, tripped, elapsed_s, est_spend_usd}."""
    log = open(log_path, "ab") if log_path else subprocess.DEVNULL
    try:
        t0 = clock()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        tripped = False
        while proc.poll() is None:
            if clock() - t0 >= trip_s:
                tripped = True
                _signal_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=SIGTERM_GRACE_S)
                except subprocess.TimeoutExpired:
                    _signal_group(proc, signal.SIGKILL)
                    proc.wait()
                break
            try:
                proc.wait(timeout=poll_s)
            except subprocess.TimeoutExpired:
                pass
        elapsed = clock() - t0
    finally:
        if log_path:
            log.close()
    return {"rc": proc.returncode, "tripped": tripped, "elapsed_s": round(elapsed, 1), "est_spend_usd": round(est_spend(elapsed), 4)}


def turn_token_table(records_by_arm):
    """{arm: loop.run records} -> per arm, per episode (keyed by target seed) the per-turn n_tokens / finished / cap, plus the
    episode's max turn length, turn count and whether every turn stayed <= TURN_TOKEN_THRESHOLD; per arm the eligible count."""
    arms = {}
    for arm, recs in records_by_arm.items():
        episodes = {}
        for r in recs or []:
            turns = r.get("turns", [])
            ntok = [int(t["n_tokens"]) for t in turns]
            episodes[str(r["seed"])] = {
                "n_tokens": ntok, "finished": [bool(t["finished"]) for t in turns], "cap": [t.get("cap") for t in turns],
                "max_turn_tokens": max(ntok, default=0), "n_turns": len(turns),
                "all_turns_le_1024": all(n <= TURN_TOKEN_THRESHOLD for n in ntok), "zero_token_turns": sum(1 for n in ntok if n == 0)}
        arms[arm] = {"n_episodes": len(episodes), "n_eligible_le_1024": sum(e["all_turns_le_1024"] for e in episodes.values()),
                     "episodes": episodes}
    return {"threshold": TURN_TOKEN_THRESHOLD, "arms": arms}


def _read_json(path, missing):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        missing.append(str(path))
        return None


def collect_outputs(out_dir):
    """Read <out>/metrics.json and <out>/{base,trained}/repeat0/{records,scored}.json. A missing file is listed, not raised."""
    out, missing = Path(out_dir), []
    res = {"metrics": _read_json(out / "metrics.json", missing), "arms": {}}
    for arm in ARMS:
        d = out / arm / "repeat0"
        res["arms"][arm] = {"records": _read_json(d / "records.json", missing), "scored": _read_json(d / "scored.json", missing)}
    res["missing"] = missing
    return res


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_adapter(adapter_dir, want_sha=ADAPTER_SHA256):
    """adapter_config.json says r=16, lora_alpha=32 and adapter_model.safetensors hashes to want_sha. Reports, never raises."""
    rep = {"dir": adapter_dir, "errors": []}
    try:
        cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
        rep["r"], rep["lora_alpha"] = cfg.get("r"), cfg.get("lora_alpha")
        if (rep["r"], rep["lora_alpha"]) != (ADAPTER_R, ADAPTER_ALPHA):
            rep["errors"].append(f"adapter_config r/lora_alpha {rep['r']}/{rep['lora_alpha']} != {ADAPTER_R}/{ADAPTER_ALPHA}")
    except (OSError, ValueError) as e:
        rep["errors"].append(f"adapter_config.json unreadable: {type(e).__name__}")
    try:
        rep["sha256"] = file_sha256(Path(adapter_dir) / "adapter_model.safetensors")
        if rep["sha256"] != want_sha:
            rep["errors"].append("adapter_model.safetensors sha256 differs from pins.json")
    except OSError as e:
        rep["errors"].append(f"adapter_model.safetensors unreadable: {type(e).__name__}")
    rep["ok"] = not rep["errors"]
    return rep


def find_eval_script():
    """eval_interp.py next to this file in the container (/code), else in the repository checkout."""
    here = Path(__file__).resolve().parent
    roots = [here] + list(here.parents[1:2])   # in the container here == /code and has no parents[1]; the tuple must not be built eagerly
    for root in roots:
        p = root / "competition" / "interp_env" / "eval_interp.py"
        if p.is_file():
            return p
    raise FileNotFoundError("eval_interp.py not found next to fullcap_lib.py or in the repository checkout")


def load_eval_interp():
    spec = importlib.util.spec_from_file_location("eval_interp", find_eval_script())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_eval_cmd(cmd, ev=None):
    """Parse an argv from build_eval_cmd with the real eval_interp parser + normalise (env overrides switched off for the parse)."""
    ev = ev or load_eval_interp()
    saved = {k: os.environ.pop(k) for k in CHILD_ENV_DROP if k in os.environ}
    try:
        return ev.normalise(ev.build_parser().parse_args(cmd[2:]))
    finally:
        os.environ.update(saved)


def _check_parse():
    a = parse_eval_cmd(build_eval_cmd(2048, 3000, "/adapter", tempfile.gettempdir() + "/fullcap_parse"))
    got = {"cap": a.cap, "repeats": a.repeats, "seed": a.seed, "seeds": [a.target_seed_start, a.target_seed_start + a.n_targets - 1],
           "rounds": a.rounds, "limit": a.limit, "temperature": a.temperature, "top_p": a.top_p, "effort": a.effort,
           "stop_frac": a.stop_frac, "arms": a.arms_list}
    want = {"cap": 2048, "repeats": 1, "seed": 0, "seeds": [20000, 20029], "rounds": 4, "limit": 24, "temperature": 1.0,
            "top_p": 1.0, "effort": 0.1, "stop_frac": 0.9, "arms": ["base", "trained"]}
    return {"ok": got == want, "got": got}


def _check_refuse():
    refused = {}
    for cap in (4096, 512, 0):
        try:
            build_eval_cmd(cap, 1, "/a", "/o")
            refused[cap] = False
        except ValueError:
            refused[cap] = True
    return {"ok": all(refused.values()), "refused": refused}


def _check_guard():
    t0 = time.monotonic()
    r = run_guarded(["sleep", "60"], trip_s=3)
    wall = time.monotonic() - t0
    return {"ok": r["tripped"] and r["rc"] != 0 and wall < 25, "wall_s": round(wall, 1), **r}


def _check_trip_spend():
    spend = est_spend(guard_trip_s())
    return {"ok": spend <= HARD_STOP_USD - 0.25, "trip_s": round(guard_trip_s(), 1), "est_spend_usd": round(spend, 4)}


def _check_turn_table():
    recs = [{"seed": 1, "turns": [{"n_tokens": 900, "finished": True, "cap": 2048}, {"n_tokens": 1100, "finished": True, "cap": 2048}]},
            {"seed": 2, "turns": [{"n_tokens": 1024, "finished": True, "cap": 2048}, {"n_tokens": 10, "finished": True, "cap": 2048}]}]
    t = turn_token_table({"trained": recs})["arms"]["trained"]
    e = t["episodes"]
    ok = (not e["1"]["all_turns_le_1024"] and e["1"]["max_turn_tokens"] == 1100 and e["2"]["all_turns_le_1024"]
          and t["n_eligible_le_1024"] == 1 and e["2"]["n_turns"] == 2)
    return {"ok": ok, "n_eligible_le_1024": t["n_eligible_le_1024"]}


def _check_stub_run():
    out = tempfile.mkdtemp(prefix="fullcap_stub_")
    cmd = build_eval_cmd(2048, 0, "/stub-adapter", out)
    cmd[1] = str(find_eval_script())
    cmd[cmd.index("--backend") + 1] = "stub"
    r = run_guarded(cmd, trip_s=300, poll_s=0.2, log_path=os.path.join(out, "stub.log"), env=child_env())
    got = collect_outputs(out)
    m = got["metrics"] or {}
    recs = {arm: got["arms"][arm]["records"] for arm in ARMS}
    ok = (r["rc"] == 0 and not got["missing"] and m.get("complete") is True
          and (m.get("protocol") or {}).get("max_new_tokens_per_turn") == 2048
          and all(recs[arm] is not None and len(recs[arm]) == 30 for arm in ARMS)
          and turn_token_table(recs)["arms"]["base"]["n_episodes"] == 30)
    return {"ok": ok, "rc": r["rc"], "missing": got["missing"], "scores": {k: v.get("score") for k, v in (m.get("arms") or {}).items()}}


TWIN_CHECKS = {"a_parse": _check_parse, "b_refuse": _check_refuse, "c_guard_kills": _check_guard, "d_trip_spend": _check_trip_spend,
               "e_turn_table": _check_turn_table, "f_stub_run": _check_stub_run}


def wrapper_twin():
    """Pure-CPU self-test of the wrapper. -> {ok, checks}; a check that raises is recorded as failed."""
    checks = {}
    for name, fn in TWIN_CHECKS.items():
        try:
            checks[name] = fn()
        except Exception as e:  # noqa: BLE001 - the twin reports every failure instead of stopping at the first
            checks[name] = {"ok": False, "error": repr(e)[:300]}
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}

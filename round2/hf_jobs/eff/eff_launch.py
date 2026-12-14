#!/usr/bin/env python3
"""Efficiency-shot HF Jobs launcher with the spend guard (prereg sections 6 and 8). Runs on the box, never in a job. Dry by default.

    python3 round2/hf_jobs/eff/eff_launch.py launch PRESET --code-sha SHA [--args "..."] [--tag-suffix S] [--launch --autorecharge-off-confirmed WHO_WHEN]
    python3 round2/hf_jobs/eff/eff_launch.py {status|settle|balance|presets}

Guard (round2/hf_jobs/guard.py, state eff_state.json): baseline $156.6657 (fixed by the approval), total cap $110, open caps count as spent;
refuses unless spent + open caps + this cap <= $110 AND live balance - open caps - this cap >= $46.67; timeout required and <= 15,000 s;
one launch per tag; no secrets flag or token-like text in argv (hf_launch.reject_unsafe_argv). Never prints a token."""
import argparse, json, shlex, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; HFJ = HERE.parent
sys.path[:0] = [str(HFJ), str(HERE)]
import guard  # noqa: E402
import hf_launch as HL  # noqa: E402
import eff_common as E  # noqa: E402

BUCKET = "jerrydjin/halo-tl20-eval"
RESUME_FROM = []   # set by --resume-from (general resume jobs only)
STATE = HERE / "eff_state.json"
MAX_TIMEOUT_S = 15000
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
HALO_IMAGE = HL.IMAGE
SEEDS = "/tmp/code/round2/hf_jobs/eff/out"
CFG = "/tmp/code/round2/hf_jobs/eff/configs"
# preset: (entry kind, image, flavor, timeout_s, fixed args). {T} = timeout. Extra args (--args) are appended.
PRESETS = {
    "smoke-sample": ("sample", VLLM_IMAGE, "h200", 1500, f"--seeds {SEEDS}/eff_seeds_smoke.json --timeout-s {{T}}"),
    "smoke-train": ("train", HALO_IMAGE, "h200", 1500, f"--groups-dir /bucket/groups/eff_smoke --config {CFG}/eff-smoke.yaml --max-steps 4 --smoke-resume 2 --timeout-s {{T}}"),
    "smoke-eval": ("eval", HALO_IMAGE, "h200", 1800, "--arm ckpt50=/bucket/adapter/ckpt50 --ref ckpt50 --seeds 20000-20019 --mode smoke"),
    **{f"sample-c{c}": ("sample", VLLM_IMAGE, "h200", 9000, f"--seeds {SEEDS}/eff_seeds_chunk{c}.json --timeout-s {{T}}") for c in range(4)},
    "train": ("train", HALO_IMAGE, "h200", 15000, f"--groups-dir /bucket/groups/eff_main --config {CFG}/eff-grpo-from-ckpt50.yaml --timeout-s {{T}}"),
    # RETRY (round2/PREREG_EFFICIENCY_RETRY_20261209T2345Z.md): train 1,800 s / cap $2.58; eval 3,600 s / cap $5.08 (arms appended via --args from eff_retry.py prefilter)
    "retry-train": ("train", HALO_IMAGE, "h200", 1800, f"--prerendered /bucket/groups/eff_retry --config {CFG}/eff-retry-a2.yaml --logp-guard-floor=-0.8 --logp-guard-window 5 --prefilter-floor=-1.0 --timeout-s {{T}}"),
    "retry-eval": ("eval", HALO_IMAGE, "h200", 3600, "--ref ckpt50 --seeds 430000-430029 --mode retry30 --early-stop --job-index 5"),
    # EVIDENCE ADD-ON (prereg section 9a; approved 2026-12-10 00:46 UK): TL-20's general_check.py, ckpt-50 adapter vs base, 2.6x the items, 2 jobs
    "ev-general-a": ("general", HALO_IMAGE, "h200", 6300, "--tasks ifeval,gsm8k --n ifeval=240,gsm8k=96 --select-seed 20261210"),
    "ev-general-b": ("general", HALO_IMAGE, "h200", 6300, "--tasks mmlu,tooluse --n mmlu=192,tooluse=96 --select-seed 20261210"),
    # evidence (b): tokens per solved task, base vs merged ckpt-50 on the vLLM image (prereg 9b); 3,000 s / cap 4.25 (plan allowed 4,200 s / 5.9)
    "ev-tokens": ("tokens", VLLM_IMAGE, "h200", 3000, "--timeout-s {T}"),
    # CKPT-40 EVALUATION (round2/hf_jobs/ckpt3040/PREREG.md; ckpt-30 does not exist). General check: the add-on's 624 items and harness, adapter arm only
    # (ckpt-40; the base and ckpt-50 outputs of the add-on are reused). Target: fresh 300-seed L3 block on vLLM, ckpt-50 and ckpt-40, base last if time allows.
    "c40-general-a": ("general", HALO_IMAGE, "h200", 6300, "--tasks ifeval,gsm8k --n ifeval=240,gsm8k=96 --select-seed 20261210 --arms adapter"),
    "c40-general-b": ("general", HALO_IMAGE, "h200", 3600, "--tasks mmlu,tooluse --n mmlu=192,tooluse=96 --select-seed 20261210 --arms adapter"),
    "c40-target": ("target", VLLM_IMAGE, "h200", 2400, "--timeout-s {T} --seeds 440000-440299 --arms ckpt50,ckpt40,base"),
    "dev": ("eval", HALO_IMAGE, "h200", 5400, "--arm ckpt50=/bucket/adapter/ckpt50 --ref ckpt50 --seeds 20000-20059 --mode dev"),
    **{f"confirm-{i}": ("eval", HALO_IMAGE, "h200", 4680,
                        f"--arm ckpt50=/bucket/adapter/ckpt50 --ref ckpt50 --seeds {420000 + 100 * i}-{420099 + 100 * i} --job-index {i} --mode confirm")
       for i in range(3)},
}


def build_argv(preset, code_sha, extra=(), tag_suffix=""):
    kind, image, flavor, timeout_s, fixed = PRESETS[preset]
    tag = f"eff-{preset}{tag_suffix}"
    name = tag.replace(".", "-")
    args = shlex.split(fixed.replace("{T}", str(timeout_s))) + list(extra)
    entry = ([f"/bucket/code/{code_sha}/round2/hf_jobs/job_entry.sh", kind] if kind == "general"
             else [f"/bucket/code/{code_sha}/round2/hf_jobs/eff/eff_job_entry.sh", kind, name])   # general = TL-20's own entry (prints no env values, mirrors to out/general_JOBID)
    argv = ["hf", "jobs", "run", "--detach", "--flavor", flavor, "--timeout", f"{int(timeout_s)}s", "--name", name, "--label", "eff=1",
            *(["-e", f"EFF_RESUME_FROM={RESUME_FROM[0]}"] if RESUME_FROM else []),
            *(["-e", "EFF_ADAPTER=ckpt40"] if preset.startswith("c40-general") else []),
            "-e", f"CODE_SHA={code_sha}", "-e", "HF_HOME=/tmp/hf", "-e", "HF_XET_HIGH_PERFORMANCE=1", "-e", "PYTHONUNBUFFERED=1",
            "-v", f"hf://buckets/{BUCKET}:/bucket", image, "--", "bash"] + entry + args
    return tag, flavor, timeout_s, HL.reject_unsafe_argv(argv)


def load_state():
    st = guard.load_state(STATE, E.CAP_USD)
    if st.get("baseline_usd") is None:
        st["baseline_usd"], st["baseline_read_at"] = E.BASELINE_USD, "2026-12-09T16:27Z (approval: 'Training shot + evidence, cap $110')"
    st["cap_usd"] = E.CAP_USD
    return st


def evaluate(tag, flavor, timeout_s, st, reader, confirmed):
    old = guard.MAX_TIMEOUT_S
    guard.MAX_TIMEOUT_S = MAX_TIMEOUT_S
    try:
        v = guard.evaluate(tag, flavor, timeout_s, st, reader, E.CAP_USD, confirmed)
    finally:
        guard.MAX_TIMEOUT_S = old
    committed = sum(j.get("cap_usd") or 0 for j in guard.open_jobs(st))
    if v.balance_usd is not None and v.cap_usd is not None:
        after = v.balance_usd - committed - v.cap_usd
        v.lines.append(f"floor check:    balance - open caps - this cap = ${after:.4f} (floor ${E.FLOOR_USD:.2f})")
        if after < E.FLOOR_USD:
            v.ok = False; v.reasons.append(f"balance would fall below the ${E.FLOOR_USD:.2f} floor (${after:.2f})")
    return v


def launch(a, runner=HL.run_cmd, reader=guard.read_balance, out=print):
    RESUME_FROM[:] = [a.resume_from] if a.resume_from else []
    if a.resume_from and not (a.preset.startswith("ev-general") and a.resume_from.startswith("/bucket/out/general_")):
        out("REFUSED: --resume-from is only for ev-general presets and must be /bucket/out/general_<job id>"); return 3
    tag, flavor, timeout_s, argv = build_argv(a.preset, a.code_sha, shlex.split(a.args or ""), a.tag_suffix or "")
    out("argv: " + shlex.join(argv))
    out(f"preset {a.preset}: tag {tag}, flavor {flavor}, timeout {timeout_s}s, cap ${guard.job_cap_usd(flavor, timeout_s):.4f}")
    if a.offline:
        out("offline dry run: balance not read"); return 0
    if a.preset.startswith("c40-") and a.launch and "ckpt-40" not in (a.autorecharge_off_confirmed or "").lower():
        out("REFUSED: c40 presets need the ckpt-40 approval cited in --autorecharge-off-confirmed (text containing 'ckpt-40')"); return 3
    if a.preset.startswith("retry-") and a.launch and "retry" not in (a.autorecharge_off_confirmed or "").lower():
        out("REFUSED: retry presets need a NEW approval; --autorecharge-off-confirmed must cite it (text containing 'retry'); the 2026-12-09 'Training shot' approval ended in a STOP"); return 3
    st = load_state()
    v = evaluate(tag, flavor, timeout_s, st, reader, a.autorecharge_off_confirmed)
    for line in v.lines: out(line)
    if not v.ok:
        for r in v.reasons: out(f"REFUSED: {r}")
        return 3
    if not a.launch:
        out("DRY: guard passes; add --launch to submit"); return 0
    rc, so, se = runner(argv)
    if rc != 0:
        out(f"LAUNCH FAILED (exit {rc}): {se.strip()[-500:]}"); return 4
    jid = HL.parse_job_id(so)
    guard.record_launch(st, tag, jid, flavor, timeout_s, v.cap_usd, v.balance_usd)
    st["jobs"][-1].update(preset=a.preset, argv_tail=argv[argv.index("--") + 1:], autorecharge_off_confirmed=a.autorecharge_off_confirmed)
    guard.save_state(STATE, st)
    out(f"LAUNCHED {tag} job_id={jid}; state {STATE}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("launch", "status", "settle", "balance", "presets"))
    ap.add_argument("preset", nargs="?"); ap.add_argument("--code-sha"); ap.add_argument("--args", default="")
    ap.add_argument("--tag-suffix", default=""); ap.add_argument("--offline", action="store_true"); ap.add_argument("--launch", action="store_true")
    ap.add_argument("--resume-from", default=None, help="bucket path of a cut general run, e.g. /bucket/out/general_<job id> (ev-general presets only)")
    ap.add_argument("--autorecharge-off-confirmed", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "presets":
        for k, (kind, image, fl, t, _) in PRESETS.items(): print(f"{k:14s} {kind:6s} {fl} {t:>6}s cap ${guard.job_cap_usd(fl, t):.2f}  {image}")
        return 0
    if a.cmd == "balance":
        b = guard.read_balance()["balance_usd"]; st = load_state()
        committed = sum(j.get("cap_usd") or 0 for j in guard.open_jobs(st))
        print(json.dumps({"balance_usd": b, "spent_since_baseline": round(E.BASELINE_USD - b, 4), "open_caps": round(committed, 4),
                          "headroom_to_cap": round(E.CAP_USD - (E.BASELINE_USD - b) - committed, 4)})); return 0
    ns = argparse.Namespace(state=str(STATE), cap_usd=E.CAP_USD)
    if a.cmd == "status": return HL.status(ns)
    if a.cmd == "settle": return HL.settle(ns)
    if a.preset not in PRESETS: ap.error(f"preset must be one of {sorted(PRESETS)}")
    if not a.code_sha: ap.error("--code-sha is required")
    return launch(a)


if __name__ == "__main__":
    sys.exit(main())

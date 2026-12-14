#!/usr/bin/env python3
"""Reproduce the ckpt-50 n=100 paired screen scores on CPU. Does not launch Modal.

Verifies, from the committed checkout:

1. screen_seeds.json file sha256 and seed_list_sha256
   (seed_list_sha256 = sha256(json.dumps(seeds)) with default separators).
2. records.json / SCREEN100_SCORED.json / analyze_screen.py pins.
3. The exact McNemar (two-sided exact binomial, p=0.5 on discordant pairs)
   and Wilson / paired Newcombe (1998 method 10) figures, by re-running
   round2/pivot/screen100/analyze_screen.py on the committed records.json
   and requiring a byte-for-byte match to the committed SCREEN100_SCORED.json.
4. The analyser self-test on the committed E0G records
   (paired finish b=2,c=6; success b=3,c=5).

Harness of the original GPU screen (not re-run here): L3-full, 2048 new
tokens, effort 0.1, T=1.0, 1 sample per seed per arm, frozen ladder scorer,
no stop_frac. See competition/ckpt50/pins.json and
round2/pivot/SCREEN100_REPORT.md (commit 6238e931857e6920086209c5370b7e601d0f9d33).

Usage (from the repo root, or any cwd; the script locates the repo):

    python3 competition/ckpt50/reproduce_screen.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_MARKERS = ("competition/ckpt50/reproduce_screen.py", "round2/pivot/screen100/analyze_screen.py")

SEED_LIST_SHA256 = "ac676ead666953a15085e8413789419b1738b421cca3672175912df51c262b29"
SEEDS_FILE_SHA256 = "45fcf0ae40ddb76db6e9f950f5969a14eb9015839cee8b43381fddb6698b31c3"
RECORDS_SHA256 = "06518e98edb3b87d7ca5f7826c1d74e8af4e6606caaa4c4f8fcd55d14596194f"
SCORED_SHA256 = "bfedb9e14b275dffe96d992490dacb3d6f8d03a4cfa6889d655685cabc37f0e5"
ANALYZER_SHA256 = "6d93302f5dd4c6cfe494f67bbeb1745e32d815bd182bd7fb8a47988a4a491777"

# Headline figures as printed in SCREEN100_REPORT.md (rounded p-values / CI).
REPORT_HEADLINES = {
    "adapter_finished": 46,
    "adapter_success": 35,
    "base_finished": 29,
    "base_success": 24,
    "finish_diff_pp": 17.0,
    "success_diff_pp": 11.0,
    "mcnemar_finish_exact": 0.002316,
    "mcnemar_success_exact": 0.043285,
    "mcnemar_finish_report_rounded": 0.0023,
    "mcnemar_success_report_rounded": 0.0433,
    "paired_newcombe_finish_pp": [6.84, 26.6],
    "paired_newcombe_success_pp": [1.38, 20.39],
    "report_finish_ci_written_as": [6.84, 26.60],
}

# Scorer modules used by analyze_screen.py: the verbatim copies vendored for the judged eval (competition/l3_eval/vendor).
STAGING_LADDER = Path(__file__).resolve().parents[1] / "l3_eval" / "vendor"
INTERP_ENV = Path(__file__).resolve().parents[1] / "interp_env"
FROZEN_SCORER_SHAS = {
    "ladder_score.py": "6d80e7aaab0072abc991ef3ad44624e7bbea97697b8971bcd062a95fc04bf897",
    "second_pass.py": "3a550ab7ee89e16a41b4dce3585a3f294909108c9f28eaf22e13be9b4f01c89b",
    "build_ladder.py": "cb9465cd8a3b2550228ba2899b8a837c96311aa6e7895c602ef533590d96478e",
}

HARNESS = {
    "items": "L3-full",
    "seeds": "400000-400099",
    "n": 100,
    "max_new_tokens": 2048,
    "reasoning_effort": 0.1,
    "temperature": 1.0,
    "top_p": 1.0,
    "samples_per_seed_per_arm": 1,
    "stop_frac": None,
    "scorer": "frozen ladder score_text + second_pass",
    "base_arm": "PEFT disable_adapter() per chunk",
    "generation_seed": "100 + chunk_index",
    "report_commit": "6238e931857e6920086209c5370b7e601d0f9d33",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if all((p / m).is_file() for m in REPO_MARKERS):
            return p
    raise SystemExit("could not locate repo root containing competition/ckpt50 and screen100")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit("FAIL: " + msg)
    print("OK:", msg)


def main() -> int:
    root = repo_root()
    screen = root / "round2/pivot/screen100"
    seeds_path = screen / "screen_seeds.json"
    records = screen / "out/records.json"
    scored = screen / "out/SCREEN100_SCORED.json"
    analyzer = screen / "analyze_screen.py"
    e0g = root / "round2/pivot/grpo/e0g/records.json"

    print("repo:", root)
    print("harness (original GPU screen; not re-run):")
    print(json.dumps(HARNESS, indent=2))

    check(sha256(seeds_path) == SEEDS_FILE_SHA256, f"screen_seeds.json file sha256 = {SEEDS_FILE_SHA256}")
    seeds_obj = json.loads(seeds_path.read_text())
    got_list = hashlib.sha256(json.dumps(seeds_obj["seeds"]).encode()).hexdigest()
    check(got_list == SEED_LIST_SHA256, f"seed_list_sha256 = {SEED_LIST_SHA256}")
    check(seeds_obj.get("seed_list_sha256") == SEED_LIST_SHA256, "seed_list_sha256 field matches computed hash")
    check(seeds_obj["seeds"] == list(range(400000, 400100)), "seeds are 400000-400099 inclusive")

    check(sha256(records) == RECORDS_SHA256, f"records.json sha256 = {RECORDS_SHA256}")
    check(sha256(scored) == SCORED_SHA256, f"committed SCREEN100_SCORED.json sha256 = {SCORED_SHA256}")
    check(sha256(analyzer) == ANALYZER_SHA256, f"analyze_screen.py sha256 = {ANALYZER_SHA256}")

    missing = [n for n, h in FROZEN_SCORER_SHAS.items() if not (STAGING_LADDER / n).is_file()]
    if missing:
        raise SystemExit(
            "FAIL: frozen scorer files not found at "
            f"{STAGING_LADDER} ({missing}). "
            "pins are in competition/ckpt50/pins.json."
        )
    for name, expected in FROZEN_SCORER_SHAS.items():
        got = sha256(STAGING_LADDER / name)
        check(got == expected, f"frozen {name} sha256 = {expected}")

    py = sys.executable
    # The analyser prepends /workspace/halo-staging/... paths that do not exist on a fresh clone; imports then resolve here.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(STAGING_LADDER), str(INTERP_ENV), os.environ.get("PYTHONPATH", "")]))
    # Self-test first (E0G records; the analyser prints the paired table then SELFTEST OK).
    self = subprocess.run(
        [py, str(analyzer), "--selftest", str(e0g)],
        cwd=str(screen),
        env=env,
        capture_output=True,
        text=True,
    )
    if self.returncode != 0 or "SELFTEST OK" not in (self.stdout + self.stderr):
        sys.stderr.write(self.stdout)
        sys.stderr.write(self.stderr)
        raise SystemExit(f"FAIL: analyze_screen.py --selftest rc={self.returncode}")
    print("OK: analyze_screen.py --selftest on grpo/e0g/records.json (SELFTEST OK)")

    with tempfile.TemporaryDirectory(prefix="ckpt50-screen-repro-") as td:
        out = Path(td)
        run = subprocess.run(
            [py, str(analyzer), str(records), str(screen / "out/result.json"), str(out)],
            cwd=str(screen),
            env=env,
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            sys.stderr.write(run.stdout)
            sys.stderr.write(run.stderr)
            raise SystemExit(f"FAIL: analyze_screen.py rc={run.returncode}")
        repro = out / "SCREEN100_SCORED.json"
        check(repro.is_file(), "analyser wrote SCREEN100_SCORED.json")
        if repro.read_bytes() != scored.read_bytes():
            raise SystemExit(
                "FAIL: reproduced SCREEN100_SCORED.json is not byte-identical to the committed file "
                f"({scored})"
            )
        print("OK: reproduced SCREEN100_SCORED.json is byte-identical to the committed file")

    data = json.loads(scored.read_text())
    ad, base = data["arms"]["adapter"], data["arms"]["base"]
    pf, ps = data["paired_finish"], data["paired_success"]
    check(ad["finished"] == REPORT_HEADLINES["adapter_finished"] and ad["n"] == 100, "adapter finished 46/100")
    check(ad["success"] == REPORT_HEADLINES["adapter_success"], "adapter success 35/100")
    check(base["finished"] == REPORT_HEADLINES["base_finished"], "base finished 29/100")
    check(base["success"] == REPORT_HEADLINES["base_success"], "base success 24/100")
    check(pf["diff_adapter_minus_base_pp"] == REPORT_HEADLINES["finish_diff_pp"], "finish +17.0 pp")
    check(ps["diff_adapter_minus_base_pp"] == REPORT_HEADLINES["success_diff_pp"], "success +11.0 pp")
    check(pf["mcnemar_exact_p_two_sided"] == REPORT_HEADLINES["mcnemar_finish_exact"], "McNemar finish p=0.002316")
    check(ps["mcnemar_exact_p_two_sided"] == REPORT_HEADLINES["mcnemar_success_exact"], "McNemar success p=0.043285")
    check(pf["paired_newcombe95_pp"] == REPORT_HEADLINES["paired_newcombe_finish_pp"], "paired Newcombe finish [6.84, 26.6]")
    check(ps["paired_newcombe95_pp"] == REPORT_HEADLINES["paired_newcombe_success_pp"], "paired Newcombe success [1.38, 20.39]")
    # Report writes 26.60; JSON stores 26.6. The rounded display p-values are 0.0023 and 0.0433.
    check(round(pf["mcnemar_exact_p_two_sided"], 4) == REPORT_HEADLINES["mcnemar_finish_report_rounded"], "report-rounded finish p=0.0023")
    check(round(ps["mcnemar_exact_p_two_sided"], 4) == REPORT_HEADLINES["mcnemar_success_report_rounded"], "report-rounded success p=0.0433")
    check(round(pf["paired_newcombe95_pp"][1], 2) == 26.60, "report-written upper finish CI 26.60 is 26.6 in JSON")

    print()
    print("VERIFIED: ckpt-50 screen scores and McNemar/Wilson/Newcombe figures match")
    print("committed SCREEN100_SCORED.json byte-for-byte. No Modal launch.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)

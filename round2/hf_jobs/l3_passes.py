#!/usr/bin/env python3
"""Run L3@2048 passes first_pass .. first_pass+M-1 of competition/l3_eval/l3_eval.py, unmodified, inside one job.

Usage:
    python3 round2/hf_jobs/l3_passes.py --adapter DIR --first-pass N [--passes M] --out DIR [--dry-run] [--records PATH]

The only change to l3_eval is the sampling seed: local pass k samples chunk c with l3_eval's own seed of pass k + first_pass,
i.e. (100 + c) + 1000*(k + first_pass), exactly what `l3_eval.py --seeds 3` uses for that pass. --first-pass 0 is the judges'
--seeds behaviour. Items, chunk plan, sampling, arm order, scorer and statistics are l3_eval's. Outputs are l3_eval's (passK
directories use the LOCAL pass index k); WRAPPER_META.json maps each local pass to its actual pass and seeds.
"""
import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
L3_DIR = REPO / "competition" / "l3_eval"
for _p in (str(L3_DIR), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l3_eval  # noqa: E402
import vendor_path  # noqa: E402

ORIG_SAMPLING_SEED = l3_eval.sampling_seed
N_CHUNKS = len(l3_eval.PLAN_SIZES)


def shifted_seed_fn(first_pass):
    """l3_eval.sampling_seed with the pass index shifted by first_pass."""
    if first_pass < 0:
        raise ValueError(f"first_pass must be >= 0, got {first_pass}")

    def patched(k, c):
        return ORIG_SAMPLING_SEED(k + first_pass, c)

    return patched


def check_shift(patched, first_pass):
    """Raises unless local pass 0 samples with (100 + c) + 1000*first_pass == l3_eval's seed of pass first_pass, for every chunk."""
    for c in range(N_CHUNKS):
        want = 100 + c + 1000 * first_pass
        got = patched(0, c)
        if got != want or got != ORIG_SAMPLING_SEED(first_pass, c):
            raise RuntimeError(f"seed shift broken: chunk {c} local pass 0 gives {got}, want {want} (= l3_eval pass {first_pass})")


@contextlib.contextmanager
def seed_shift(first_pass):
    """Install the shifted seed function on l3_eval for the duration of the block; always restores the original."""
    patched = shifted_seed_fn(first_pass)
    check_shift(patched, first_pass)
    l3_eval.sampling_seed = patched
    try:
        yield patched
    finally:
        l3_eval.sampling_seed = ORIG_SAMPLING_SEED


def pass_map(first_pass, n_passes):
    patched = shifted_seed_fn(first_pass)
    return [{"local_pass": k, "actual_pass": first_pass + k, "local_dir": f"pass{k}",
             "sampling_seeds": [patched(k, c) for c in range(N_CHUNKS)]} for k in range(n_passes)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_meta(out, args, started, ended, rc):
    meta = {"wrapper": "round2/hf_jobs/l3_passes.py", "first_pass": args.first_pass, "passes": args.passes,
            "adapter": args.adapter, "pass_map": pass_map(args.first_pass, args.passes),
            "l3_eval_sha256": sha256(l3_eval.__file__), "wrapper_sha256": sha256(__file__),
            "code_sha": os.environ.get("CODE_SHA"), "started_at": started, "ended_at": ended, "exit_code": rc,
            "note": "passK/ directories and summary.json are l3_eval's, named by LOCAL pass index; see pass_map"}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "WRAPPER_META.json").write_text(json.dumps(meta, indent=1))
    return meta


def l3_namespace(args):
    """The argparse namespace l3_eval.main would build for `--adapter A --seeds M --out O --records R [--dry-run]`."""
    return argparse.Namespace(adapter=args.adapter, seeds=args.passes, out=args.out, records=args.records, dry_run=args.dry_run)


def dry_run(args, mods):
    for row in pass_map(args.first_pass, args.passes):
        print(f"local pass {row['local_pass']} -> actual pass {row['actual_pass']}: sampling seeds {row['sampling_seeds']}")
    with seed_shift(args.first_pass):
        pass  # check_shift ran on entry
    print(f"OK:   shifted seeds equal l3_eval.sampling_seed({args.first_pass}, c) for c in 0..{N_CHUNKS - 1}")
    # l3_eval's own dry run, unpatched: it checks the judges' pass-0 seeds (100, 101, 102), which a shifted run would not show.
    rc = l3_eval.dry_run(l3_namespace(args), mods)
    if rc == 0:
        print("WRAPPER_DRYRUN_OK")
    return rc


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="local adapter dir with adapter_config.json")
    ap.add_argument("--first-pass", type=int, required=True, help="actual index of the first pass this job runs (0 = the screen)")
    ap.add_argument("--passes", type=int, default=1, help="number of passes this job runs (default 1)")
    ap.add_argument("--out", default=l3_eval.DEFAULT_OUT)
    ap.add_argument("--records", default=str(l3_eval.DEFAULT_RECORDS), help="records re-scored by --dry-run ('' to skip)")
    ap.add_argument("--dry-run", action="store_true", help="CPU check only: no model")
    args = ap.parse_args(argv)
    if args.first_pass < 0:
        ap.error("--first-pass must be >= 0")
    if args.passes < 1:
        ap.error("--passes must be >= 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    is_hub_id = not os.path.exists(args.adapter) and "/" in args.adapter and not args.adapter.startswith((".", "/"))
    if not args.dry_run or not is_hub_id or args.adapter == l3_eval.PLACEHOLDER_ADAPTER:
        adapter = l3_eval.resolve_adapter(args.adapter)   # refuse a placeholder or a dir without adapter_config.json first
    mods = vendor_path.load()
    if args.dry_run:
        try:
            return dry_run(args, mods)
        except Exception as e:  # a failed precondition is a dry-run failure, reported as such
            print(f"FAIL: {type(e).__name__}: {e}")
            print("DRYRUN_FAIL")
            return 1
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rc = 1
    try:
        with seed_shift(args.first_pass):
            rc = l3_eval.real_run(l3_namespace(args), mods, adapter)
    finally:
        write_meta(args.out, args, started, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())

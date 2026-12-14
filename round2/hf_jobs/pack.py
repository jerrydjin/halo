#!/usr/bin/env python3
"""Copy the minimal tree the TL-20 jobs run from to DIR/code/<sha>/ and write PACK_MANIFEST.json (path -> sha256, total bytes).

    python3 round2/hf_jobs/pack.py --out DIR [--git-sha SHA] [--allow-dirty]

Upload DIR/code/<sha>/ to the bucket as code/<sha>/. The pack refuses a working tree whose packed paths differ from the commit,
unless --allow-dirty, so <sha> names the code that runs.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACK_DIRS = ("competition/l3_eval", "competition/interp_env", "round2/pivot/screen100", "round2/hf_jobs")
HF_JOBS = "round2/hf_jobs"
HF_JOBS_EXCLUDE = {"tests", "state.json", "run", "eff"}  # eff: the efficiency shot packs itself (eff/eff_pack.py)
# What the job reads: l3_eval's dry run and real run, the wrapper, the harness and the entry script.
REQUIRED_FILES = ("competition/l3_eval/l3_eval.py", "competition/l3_eval/vendor_path.py", "competition/l3_eval/vendor/VENDOR_SHA256.txt",
                  "competition/l3_eval/vendor/screen_seeds.json", "round2/pivot/screen100/out/records.json",
                  "round2/pivot/screen100/out/SCREEN100_SCORED.json", "round2/hf_jobs/job_entry.sh", "round2/hf_jobs/l3_passes.py",
                  "round2/hf_jobs/general_check.py", "round2/hf_jobs/outsync.py", "round2/hf_jobs/sync_run.py",
                  "round2/hf_jobs/ifeval_vendor/__init__.py", "round2/hf_jobs/ifeval_vendor/utils.py")


def _excluded(rel):
    parts = rel.parts
    if "__pycache__" in parts or rel.suffix in (".pyc", ".pyo"):
        return True
    if rel.as_posix().startswith(HF_JOBS + "/"):
        sub = rel.relative_to(HF_JOBS).parts
        return sub[0] in HF_JOBS_EXCLUDE or sub[0].startswith("state.json")
    return False


def packed_files(repo=REPO):
    files = []
    for d in PACK_DIRS:
        root = repo / d
        if not root.is_dir():
            raise FileNotFoundError(f"pack dir {d} missing")
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(repo)
            if p.is_file() and not _excluded(rel):
                files.append(rel)
    return files


def required_files(repo=REPO):
    """Every file l3_eval's dry run and the jobs read, relative to the repo (vendored modules and interp_env modules included)."""
    vendor = repo / "competition/l3_eval/vendor"
    req = list(REQUIRED_FILES)
    for line in (vendor / "VENDOR_SHA256.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            req.append(f"competition/l3_eval/vendor/{line.split()[1]}")
    sys.path.insert(0, str(repo / "competition/l3_eval"))
    try:
        import vendor_path  # noqa: PLC0415  (module list only; importing it loads nothing heavy)
        req += [f"competition/interp_env/{m}.py" for m in vendor_path.INTERP_MODULES]
    finally:
        sys.path.remove(str(repo / "competition/l3_eval"))
    return sorted(set(req))


def self_check(code_dir, repo=REPO):
    """Raises if a file the jobs read is not in the pack."""
    missing = [r for r in required_files(repo) if not (Path(code_dir) / r).is_file()]
    for d in PACK_DIRS:
        if not (Path(code_dir) / d).is_dir():
            missing.append(d + "/")
    if missing:
        raise RuntimeError(f"pack is missing {missing}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, repo=REPO):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def build_pack(out, git_sha, repo=REPO):
    code_dir = Path(out) / "code" / git_sha
    if code_dir.exists():
        shutil.rmtree(code_dir)
    files, total = {}, 0
    for rel in packed_files(repo):
        dst = code_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, dst)
        files[rel.as_posix()] = sha256(dst)
        total += dst.stat().st_size
    manifest = {"git_sha": git_sha, "n_files": len(files), "total_bytes": total, "files": files}
    (code_dir / "PACK_MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    self_check(code_dir, repo)
    return code_dir, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--git-sha", default=None, help="default: git rev-parse HEAD")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    sha = args.git_sha or git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *PACK_DIRS)
    if dirty and not args.allow_dirty:
        raise SystemExit(f"error: packed paths differ from the commit:\n{dirty}\ncommit them or pass --allow-dirty")
    code_dir, m = build_pack(args.out, sha)
    print(f"packed {m['n_files']} files, {m['total_bytes']} bytes -> {code_dir}")
    print(f"upload: hf buckets sync {code_dir} hf://buckets/OWNER/NAME/code/{sha}")
    print("PACK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

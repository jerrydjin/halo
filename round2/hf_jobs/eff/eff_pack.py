#!/usr/bin/env python3
"""Pack the efficiency-shot job tree to DIR/code/<sha>/ (upload it to the private bucket as code/<sha>/), with PACK_MANIFEST.json.
Layout mirrors the Modal /code layout the pivot code expects (ST = two levels above round2/pivot):
  git (at the commit): competition/l3_eval, competition/interp_env, round2/hf_jobs (minus tests/state), round2/pivot (*.py, configs, tok, deps,
       pivot_seeds.json), scripts/training/grpo (fallback when the image has no /workspace/scripts);
  staging (/workspace/halo-staging, private, never in git): interp/, hcr/ (code), ladder/ (*.py, as Modal: no tok/json/txt/md/sh) + deps/items.json,
       scripts/interp_splits.py (from round2/pivot/deps), round2/r2_second_pass.py, round2/pivot/tok/{tokenizer.json, config.json, ...}.
    python3 round2/hf_jobs/eff/eff_pack.py --out DIR [--allow-dirty]"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
GIT_DIRS = ("competition/l3_eval", "competition/interp_env", "round2/hf_jobs", "round2/pivot", "scripts/training/grpo")
PIVOT_SKIP_DIRS = {"out", "run", "data", "__pycache__", "export", "vllm_ref", "probe", "fixtures"}
HFJ_SKIP = {"tests", "state.json", "run", "results", "ckpt3040"}   # ckpt3040 = prereg, analysis and dry-run scripts: never part of a job pack
EFF_OUT_KEEP = {"eff_seeds_chunk0.json", "eff_seeds_chunk1.json", "eff_seeds_chunk2.json", "eff_seeds_chunk3.json", "eff_seeds_smoke.json"}
REQUIRED = ("round2/hf_jobs/eff/eff_job_entry.sh", "round2/hf_jobs/eff/eff_sample_job.py", "round2/hf_jobs/eff/eff_train_job.py",
            "round2/hf_jobs/eff/eff_eval.py", "round2/hf_jobs/eff/eff_common.py", "round2/hf_jobs/eff/configs/eff-grpo-from-ckpt50.yaml",
            "round2/hf_jobs/eff/eff_retry.py", "round2/hf_jobs/eff/eff_tokens_job.py", "round2/hf_jobs/eff/eff_target_job.py", "round2/hf_jobs/eff/eff_c3040_stats.py", "round2/hf_jobs/eff/adapter_select.sh", "round2/hf_jobs/eff/configs/eff-retry-a2.yaml", "round2/pivot/grpo/logp_guard.py", "round2/pivot/grpo/grpo_callbacks.py",
            "round2/hf_jobs/sync_run.py", "round2/hf_jobs/outsync.py", "round2/pivot/grpo_r2/r2_sample_stage.py", "round2/pivot/grpo_r2/merge_adapter.py",
            "round2/pivot/grpo_r2/convert_adapter.py", "round2/pivot/forced_stop_train/fs_offline_grpo.py", "round2/pivot/forced_stop_train/fs_stage.py",
            "round2/pivot/pivot_items.py", "round2/pivot/pivot_filter.py", "round2/pivot/pivot_sample.py", "round2/pivot/tok/tokenizer.json",
            "interp/iprotocol.py", "ladder/build_ladder.py", "ladder/items.json", "round2/r2_second_pass.py", "scripts/interp_splits.py",
            "scripts/training/grpo/offline.py", "competition/l3_eval/vendor_path.py")


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout.strip()


def git_files(untracked=False):
    out = []
    for rel in git("ls-files", *(("-co", "--exclude-standard") if untracked else ()), *GIT_DIRS).splitlines():
        p = Path(rel); parts = p.parts
        if "__pycache__" in parts or p.suffix in (".pyc", ".pyo"): continue
        if rel.startswith("round2/hf_jobs/"):
            sub = p.relative_to("round2/hf_jobs").parts
            if sub[0] in HFJ_SKIP: continue
            if sub[0] == "eff" and len(sub) > 1 and sub[1] == "out" and sub[-1] not in EFF_OUT_KEEP: continue
        if rel.startswith("round2/pivot/"):
            sub = p.relative_to("round2/pivot").parts
            if any(s in PIVOT_SKIP_DIRS for s in sub[:-1]): continue
            if p.suffix not in (".py", ".yaml", ".jinja", ".json", ".sh") or (p.suffix == ".json" and sub[0] not in ("tok", "deps") and p.name != "pivot_seeds.json"):
                continue
        out.append((REPO / rel, rel))
    return out


def staging_files():
    out = []
    for d in ("interp", "hcr"):
        for p in sorted((STG / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc",) and not p.name.startswith("gt_") and p.name != "tools_r0.py" \
                    and not (d == "hcr" and p.suffix == ".json"):
                out.append((p, f"{d}/{p.relative_to(STG / d).as_posix()}"))
    for p in sorted((STG / "ladder").rglob("*")):
        rel = p.relative_to(STG / "ladder")
        if p.is_file() and "__pycache__" not in p.parts and rel.parts[0] != "tok" and p.suffix not in (".json", ".txt", ".md", ".sh", ".pyc"):
            out.append((p, f"ladder/{rel.as_posix()}"))
    out.append((REPO / "round2/pivot/deps/items.json", "ladder/items.json"))
    out.append((REPO / "round2/pivot/deps/interp_splits.py", "scripts/interp_splits.py"))
    out.append((STG / "round2/r2_second_pass.py", "round2/r2_second_pass.py"))
    for p in sorted((STG / "round2/pivot/tok").iterdir()):
        if p.is_file(): out.append((p, f"round2/pivot/tok/{p.name}"))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def build(out, sha, untracked=False):
    code = Path(out) / "code" / sha
    if code.exists(): shutil.rmtree(code)
    files, total = {}, 0
    for src, rel in git_files(untracked) + staging_files():
        dst = code / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
        files[rel] = sha256(dst); total += dst.stat().st_size
    missing = [r for r in REQUIRED if not (code / r).is_file()]
    if missing: raise SystemExit(f"error: pack misses {missing}")
    m = {"git_sha": sha, "n_files": len(files), "total_bytes": total, "files": files, "staging_root": str(STG)}
    (code / "PACK_MANIFEST.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return code, m


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)
    sha = git("rev-parse", "HEAD")
    rels = [rel for _, rel in git_files()]
    dirty = "\n".join(git("diff", "--name-only", "HEAD", "--", *rels[i:i + 200]) for i in range(0, len(rels), 200)).strip()
    if dirty and not a.allow_dirty: raise SystemExit(f"error: packed paths differ from the commit:\n{dirty}")
    code, m = build(a.out, sha, untracked=a.allow_dirty)
    print(f"packed {m['n_files']} files, {m['total_bytes']} bytes -> {code}")
    print(f"upload: hf buckets sync {code} hf://buckets/OWNER/NAME/code/{sha}")
    print("EFF_PACK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

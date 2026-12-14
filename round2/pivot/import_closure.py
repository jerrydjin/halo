#!/usr/bin/env python3
"""Static first-party import closure + Modal image coverage audit. CPU only, no Modal, no network, no GPU.

A first-party module is any `import` / `from ... import` (including function-local) whose top-level name is not in the
stdlib or the known third-party set below. `closure(entries, roots)` resolves each name against `roots` (directories
that stand in for the container sys.path). `mounts_from_source` parses add_local_dir / add_local_file in a modal_*.py
file (evaluating Path expressions with the same HERE/PIVOT/CODE_ROOT/REPO bindings the file uses). `coverage` reports
modules the stage imports that the image does not place on the container PATHS, including files dropped by `ignore=`."""
import ast, fnmatch, os, sys
from pathlib import Path

THIRD = frozenset({
    "modal", "torch", "transformers", "tokenizers", "numpy", "np", "yaml", "peft", "vllm", "pandas", "PIL", "sklearn",
    "accelerate", "datasets", "safetensors", "trl", "tqdm", "huggingface_hub", "einops", "triton", "flash_attn", "wandb",
})
STDLIB = frozenset(sys.stdlib_module_names) | {"_thread", "_io", "_socket"}

# Data files the stage body opens by path (not importable modules). Rel path is from the code root (halo-staging / repo).
VLLM_DATA = [("ladder/items.json", "/code/ladder/items.json")]
TRAIN_DATA = [
    ("round2/pivot/configs/interp-pivot-mini-lora.yaml", "/workspace/pivot.yaml"),
    ("round2/pivot/configs/sft_health_gate_pivot.yaml", "/workspace/competition/configs/sft_health_gate_pivot.yaml"),
    ("round2/pivot/tok/tokenizer.json", "/code/tok/tokenizer.json"),
]
EVAL_DATA = [
    ("round2/pivot/tok/tokenizer.json", "/code/tok/tokenizer.json"),
]

HERE_PIVOT = Path(__file__).resolve().parent
CODE_ROOT_DEFAULT = HERE_PIVOT.parent.parent          # halo-staging when run from the staging tree
REPO_DEFAULT = Path("/workspace/halo-pkg/repo")


def imports_of(path):
    tree = ast.parse(Path(path).read_text())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: out.append(a.name)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append(n.module)
    return out


def resolve(name, roots):
    parts = name.split(".")
    for root in roots:
        root = Path(root)
        p = root.joinpath(*parts).with_suffix(".py")
        if p.is_file(): return p
        p = root.joinpath(*parts, "__init__.py")
        if p.is_file(): return p
    return None


def closure(entries, roots):
    """Return (files: name->Path, missing: [name], seen). Walks AST recursively."""
    seen, missing, files, queue = set(), [], {}, list(entries)
    roots = [Path(r) for r in roots]
    while queue:
        name = queue.pop(0)
        top = name.split(".")[0]
        if top in STDLIB or top in THIRD or name in seen: continue
        seen.add(name)
        p = resolve(name, roots) or resolve(top, roots)
        if p is None:
            missing.append(name); continue
        files[name] = p
        for imp in imports_of(p):
            if imp.split(".")[0] in STDLIB or imp.split(".")[0] in THIRD: continue
            if imp not in seen: queue.append(imp)
    return files, missing, seen


def _ignored(rel, ignore):
    rel = rel.replace("\\", "/")
    base = os.path.basename(rel)
    for pat in ignore:
        pat = pat.rstrip("/")
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(base, pat) or fnmatch.fnmatch(rel, "**/" + pat):
            return True
        # also match a path segment (e.g. ignore "__pycache__")
        if pat in rel.split("/"): return True
    return False


def mounts_from_source(modal_src, bindings=None):
    """Parse add_local_dir / add_local_file calls. bindings override HERE, PIVOT, CODE_ROOT, REPO."""
    src = Path(modal_src).read_text()
    here = Path(modal_src).resolve().parent
    # Same bindings as modal_pivot_{vllm,eval,train}.py: HERE=modal/, PIVOT=pivot/, CODE_ROOT=repo-or-staging root (PIVOT.parent.parent).
    bind = {"Path": Path, "HERE": here, "PIVOT": here.parent,
            "CODE_ROOT": here.parent.parent.parent, "REPO": REPO_DEFAULT}
    if bindings: bind.update(bindings)
    dirs, files = [], []
    # crude scan: each add_local_* call as a single (possibly wrapped) line or a few lines
    import re
    for m in re.finditer(r"\.add_local_dir\(\s*str\((.+?)\)\s*,\s*\"([^\"]+)\"([^)]*)\)", src, re.S):
        local = eval(m.group(1), {"__builtins__": {}}, bind)
        ign = []
        im = re.search(r"ignore\s*=\s*(\[[^\]]*\])", m.group(3))
        if im: ign = eval(im.group(1), {"__builtins__": {}}, {})
        dirs.append((str(Path(local).resolve()), m.group(2), tuple(ign)))
    for m in re.finditer(r"\.add_local_file\(\s*str\((.+?)\)\s*,\s*\"([^\"]+)\"", src, re.S):
        local = eval(m.group(1), {"__builtins__": {}}, bind)
        files.append((str(Path(local).resolve()), m.group(2)))
    return {"dirs": dirs, "files": files}


def _sha(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()


def dest_for(local_file, mounts):
    """Container path that `local_file` is copied to, or None if unmounted / ignored."""
    local_file = str(Path(local_file).resolve())
    for src, dest in mounts["files"]:
        if str(Path(src).resolve()) == local_file: return dest
    hits = []
    for src, dest, ign in mounts["dirs"]:
        src = str(Path(src).resolve())
        if local_file == src or local_file.startswith(src + os.sep):
            rel = os.path.relpath(local_file, src)
            if _ignored(rel, ign): continue
            hits.append(dest.rstrip("/") + "/" + rel.replace("\\", "/"))
    if hits: return hits[0]
    # Vendored copy: a different local path with identical bytes, mounted to a container dest, counts as coverage
    # (deps/interp_splits.py and deps/items.json are byte-identical to the canonical scripts/ and ladder/ files).
    try: want = _sha(local_file)
    except OSError: return None
    for src, dest in mounts["files"]:
        try:
            if Path(src).is_file() and _sha(src) == want: return dest
        except OSError: continue
    return None


def importable_on(dest, paths):
    if dest is None: return False
    parent = os.path.dirname(dest)
    return any(parent == p or parent.startswith(p.rstrip("/") + "/") for p in paths)


def coverage(entries, local_roots, modal_src, container_paths, data=()):
    """Audit: every first-party import of `entries` (plus each data file) is on the image and on PATHS."""
    files, missing, _ = closure(entries, local_roots)
    mounts = mounts_from_source(modal_src)
    report = {"missing_on_box": missing, "unmounted": [], "ignored_by_mount": [], "not_on_paths": [], "ok": [], "data": []}
    for name, path in sorted(files.items(), key=lambda kv: str(kv[0])):
        dest = dest_for(path, mounts)
        if dest is None:
            # distinguish "in a mount dir but ignored" vs "not in any mount"
            hidden = False
            for src, d, ign in mounts["dirs"]:
                src = str(Path(src).resolve()); lf = str(Path(path).resolve())
                if lf.startswith(src + os.sep) and _ignored(os.path.relpath(lf, src), ign):
                    report["ignored_by_mount"].append({"name": name, "local": str(path), "dir": d}); hidden = True; break
            if not hidden: report["unmounted"].append({"name": name, "local": str(path)})
        elif not importable_on(dest, container_paths):
            report["not_on_paths"].append({"name": name, "local": str(path), "dest": dest})
        else:
            report["ok"].append({"name": name, "local": str(path), "dest": dest})
    code_root = Path(local_roots[0]).resolve()
    # local_roots may start with the pivot or interp dir; find a root that contains the data file
    def find_data(rel):
        for r in [CODE_ROOT_DEFAULT, REPO_DEFAULT] + [Path(x) for x in local_roots]:
            p = (r / rel) if not Path(rel).is_absolute() else Path(rel)
            # also try r / .. / rel walking up a few times
            q = Path(r)
            for _ in range(4):
                cand = q / rel
                if cand.is_file(): return cand
                q = q.parent
        return None
    for rel, dest in data:
        p = find_data(rel)
        rec = {"rel": rel, "dest": dest, "local": str(p) if p else None}
        if p is None:
            rec["status"] = "missing_on_box"; report["unmounted"].append(rec)
        else:
            got = dest_for(p, mounts)
            if got is None: rec["status"] = "unmounted_or_ignored"; report["unmounted"].append(rec)
            elif got != dest and os.path.normpath(got) != os.path.normpath(dest):
                rec["status"] = "dest_mismatch"; rec["got"] = got; report["not_on_paths"].append(rec)
            else: rec["status"] = "ok"; report["ok"].append(rec)
        report["data"].append(rec)
    report["pass"] = not (report["missing_on_box"] or report["unmounted"] or report["ignored_by_mount"] or report["not_on_paths"])
    return report


def preflight_closure(entries, roots):
    """In-container check: every first-party import resolves against the container sys.path (`roots`)."""
    files, missing, _ = closure(entries, roots)
    return {"ok": not missing, "missing": missing, "resolved": sorted(str(k) for k in files)}


if __name__ == "__main__":
    import json
    st = CODE_ROOT_DEFAULT
    roots_v = [st / "round2" / "pivot", st / "round2" / "pivot" / "modal", st / "round2", st / "interp", st / "ladder", st / "hcr", st / "scripts"]
    r = coverage(["pivot_stage_vllm", "pivot_modal_lib", "pivot_seeds", "pivot_filter"], roots_v,
                 HERE_PIVOT / "modal" / "modal_pivot_vllm.py",
                 ["/code/interp", "/code/ladder", "/code/round2", "/code/round2/pivot", "/code/round2/pivot/modal", "/code/hcr", "/code/scripts"],
                 data=VLLM_DATA)
    print(json.dumps({"vllm_pass": r["pass"], "unmounted": r["unmounted"], "ignored": r["ignored_by_mount"], "not_on_paths": r["not_on_paths"], "missing": r["missing_on_box"]}, indent=1))

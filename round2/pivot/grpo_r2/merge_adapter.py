"""Merge the release-named ckpt-50 LoRA (convert_adapter.py's output) into a copy of the Inkling-2-Mini release weights, in place: W' = W + scale * (B @ A)
on the attention projections, everything else bit-identical. The base shard's safetensors header is parsed by hand and only the target tensors are read;
the shard is stream-copied and the target byte ranges overwritten (same sizes, so header and offsets are unchanged), then verified. MERGE_DONE.json is
written last and makes a re-run a no-op. torch and numpy are imported lazily (numpy-only fallback where torch is absent), so the module imports anywhere.
CLI: python merge_adapter.py BASE_DIR ADAPTER_DIR DST_DIR (or --preflight BASE_DIR ADAPTER_DIR TMP_DIR)."""
import hashlib, json, os, random, re, shutil, sys, time
from pathlib import Path

import convert_adapter as CA

SHARD = "model-00001-of-00001.safetensors"
INDEX = "model.safetensors.index.json"
MARKER, STATS_FILE = "MERGE_DONE.json", "MERGE_STATS.json"
ADAPTER_PREFIX = "base_model.model."
ADAPTER_KEY_RE = re.compile(r"^base_model\.model\.(model\.llm\.layers\.(0|[1-9]\d*)\.attn\.(\w+))\.(lora_A|lora_B)\.weight$")
N_TARGETS = CA.N_LAYERS * len(CA.TARGET_MODULES)                       # 120
# W [d_out, d_in] per target module, from the adapter's expected lora_B [d_out, r] / lora_A [r, d_in]
TARGET_SHAPES = {m: [CA.EXPECTED_SHAPES[(m, "lora_B")][0], CA.EXPECTED_SHAPES[(m, "lora_A")][1]] for m in CA.TARGET_MODULES}
CHUNK = 64 << 20
WINDOW = 4 << 20
N_RANDOM_WINDOWS, WINDOW_SEED = 3, 20261208
_ITEMSIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1,
             "F8_E4M3": 1, "F8_E5M2": 1}


class MergeError(ValueError):
    pass


# ---- safetensors header -------------------------------------------------------------------------------------------------------------------
def parse_header(path):
    """(raw header bytes incl. the 8-byte length, {name: {dtype, shape, data_offsets}}, data start, data end). Reads only the header; checks that
    every entry's byte span matches its shape and dtype (dtypes of unknown width are accepted unchecked) and lies inside the file."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head8 = f.read(8)
        if len(head8) != 8: raise MergeError(f"{path}: shorter than a safetensors length prefix")
        n = int.from_bytes(head8, "little")
        if n <= 0 or 8 + n > size: raise MergeError(f"{path}: header length {n} does not fit a {size}-byte file")
        raw = f.read(n)
    try: hdr = json.loads(raw)
    except ValueError as e: raise MergeError(f"{path}: header is not JSON ({e})") from None
    hdr.pop("__metadata__", None)
    start, end = 8 + n, 8 + n
    for k, e in hdr.items():
        b, en = e["data_offsets"]
        numel = 1
        for d in e["shape"]: numel *= d
        if e["dtype"] in _ITEMSIZE and en - b != numel * _ITEMSIZE[e["dtype"]]:
            raise MergeError(f"{path}: {k} data_offsets {e['data_offsets']} do not hold {e['shape']} x {e['dtype']}")
        if not 0 <= b <= en or start + en > size: raise MergeError(f"{path}: {k} data_offsets {e['data_offsets']} run past the file end")
        end = max(end, start + en)
    return head8 + raw, hdr, start, end


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""): h.update(b)
    return h.hexdigest()


# ---- adapter ------------------------------------------------------------------------------------------------------------------------------
def read_adapter(adapter_dir, scale=None):
    """(cfg, scale, {target name: (A (dtype, shape, raw), B (dtype, shape, raw))}). Raises MergeError on a config PEFT would not merge as
    W + (alpha / r) * B @ A, an unknown key, an unpaired lora_A/lora_B, a non-float dtype, a rank mismatch or a non-finite value."""
    p = Path(adapter_dir)
    cfg = json.loads((p / CA.CONFIG_FILE).read_text())
    for k in ("use_rslora", "use_dora", "fan_in_fan_out"):
        if cfg.get(k, False) is not False:
            raise MergeError(f"adapter_config {k} = {cfg.get(k)!r}: this merge implements only W + (alpha / r) * B @ A; refusing")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not isinstance(r, int) or r <= 0 or not isinstance(alpha, (int, float)):
        raise MergeError(f"adapter_config r = {r!r}, lora_alpha = {alpha!r}: cannot derive the merge scale")
    if scale is None: scale = float(alpha) / r
    tensors, _ = CA.read_safetensors(p / CA.ADAPTER_FILE)
    pairs = {}
    for k, v in tensors.items():
        m = ADAPTER_KEY_RE.match(k)
        if not m: raise MergeError(f"adapter key not of the release form base_model.model.model.llm.layers.N.attn.<mod>.lora_A|B.weight: {k}"
                                   " (run convert_adapter.convert first)")
        pairs.setdefault(m.group(1) + ".weight", {})[m.group(4)] = v
    out = {}
    for name, ab in sorted(pairs.items()):
        if set(ab) != {"lora_A", "lora_B"}: raise MergeError(f"{name}: has {sorted(ab)} only; lora_A and lora_B are both required")
        (da, sa, _), (db, sb, _) = ab["lora_A"], ab["lora_B"]
        if da not in ("BF16", "F32") or db not in ("BF16", "F32"): raise MergeError(f"{name}: adapter dtypes {da}/{db}; BF16 or F32 expected")
        if len(sa) != 2 or len(sb) != 2 or sa[0] != r or sb[1] != r:
            raise MergeError(f"{name}: lora_A {sa} / lora_B {sb} are not [r, d_in] / [d_out, r] with r = {r}")
        for which in ("lora_A", "lora_B"):
            bad = int((~_np().isfinite(_to_f32(*ab[which]))).sum())
            if bad: raise MergeError(f"{name}: {which} holds {bad} non-finite values")
        out[name] = (ab["lora_A"], ab["lora_B"])
    if not out: raise MergeError(f"{adapter_dir}: no LoRA tensors")
    return cfg, float(scale), out


# ---- numerics -----------------------------------------------------------------------------------------------------------------------------
def _np():
    import numpy as np
    return np


def _torch():
    try:
        import torch  # noqa: PLC0415
        return torch
    except ImportError:
        return None


def _to_f32(dtype, shape, raw):
    """float32 numpy array of a BF16 or F32 tensor's raw little-endian bytes (bf16 widened exactly)."""
    np = _np()
    if dtype == "BF16": a = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view("<f4")
    elif dtype == "F32": a = np.frombuffer(raw, "<f4").copy()
    else: raise MergeError(f"dtype {dtype} is not BF16/F32")
    return a.reshape(shape)


def f32_to_bf16_bits(x):
    """Round-to-nearest-even float32 -> bf16 bit patterns (uint16), as torch's .to(torch.bfloat16) does for finite values."""
    np = _np()
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def merged_bytes(w_raw, w_shape, a, b, scale, backend=None):
    """(new bf16 bytes, stats) for W' = bf16(float32(W) + scale * (float32(B) @ float32(A))). backend 'torch' (default when importable) or 'numpy'.
    Raises MergeError on a non-finite delta or result."""
    np = _np(); torch = _torch() if backend in (None, "torch") else None
    if backend == "torch" and torch is None: raise MergeError("backend 'torch' requested but torch does not import")
    w_bits = np.frombuffer(w_raw, "<u2").reshape(w_shape)
    if torch is not None:
        def tt(t):
            if t[0] == "BF16": return torch.from_numpy(np.frombuffer(t[2], "<i2").copy()).view(torch.bfloat16).reshape(t[1]).float()
            return torch.from_numpy(_to_f32(*t))
        W = torch.from_numpy(w_bits.view("<i2").copy()).view(torch.bfloat16).float()
        delta = scale * (tt(b) @ tt(a))
        new = (W + delta).to(torch.bfloat16)
        if not bool(torch.isfinite(delta).all()) or not bool(torch.isfinite(new).all()): raise MergeError("non-finite delta or merged weight")
        new_bits = new.view(torch.int16).numpy().view("<u2")
        absw, absd = W.abs(), delta.abs()
        stats = {"mean_abs_w": float(absw.mean()), "mean_abs_delta": float(absd.mean()), "max_abs_delta": float(absd.max())}
        used = "torch"
    else:
        W = _to_f32("BF16", w_shape, w_raw)
        delta = np.float32(scale) * (_to_f32(*b) @ _to_f32(*a))
        new_f = W + delta
        if not np.isfinite(delta).all() or not np.isfinite(new_f).all(): raise MergeError("non-finite delta or merged weight")
        new_bits = f32_to_bf16_bits(new_f).reshape(w_shape)
        if not np.isfinite(_to_f32("BF16", w_shape, new_bits.tobytes())).all(): raise MergeError("merged weight overflows bf16")
        stats = {"mean_abs_w": float(np.abs(W).mean(dtype=np.float64)), "mean_abs_delta": float(np.abs(delta).mean(dtype=np.float64)),
                 "max_abs_delta": float(np.abs(delta).max())}
        used = "numpy"
    stats["frac_changed"] = float((new_bits != w_bits).mean())
    stats["numel"] = int(w_bits.size)
    return new_bits.astype("<u2").tobytes(), stats, used


# ---- plan / copy / verify -----------------------------------------------------------------------------------------------------------------
def _shard_name(base_dir, targets):
    """The one shard file holding every target (index weight_map when present, else SHARD). Raises when they span several files."""
    idx = Path(base_dir) / INDEX
    if idx.exists():
        wm = json.loads(idx.read_text()).get("weight_map", {})
        files = {wm[t] for t in targets if t in wm}                          # a target absent from the map is reported by plan_targets
        if not files: raise MergeError(f"{INDEX}: no target is in the weight_map, e.g. {sorted(targets)[:3]}")
        if len(files) != 1: raise MergeError(f"targets span {len(files)} shard files {sorted(files)}; this merge patches one shard")
        return files.pop()
    return SHARD


def plan_targets(hdr, data_start, adapter):
    """[(name, abs_start, abs_end, shape, A, B)] in file order; raises MergeError naming a missing target, a non-BF16 one or a shape mismatch."""
    plan = []
    for name, (a, b) in adapter.items():
        e = hdr.get(name)
        if e is None: raise MergeError(f"target {name} is not in the base shard")
        if e["dtype"] != "BF16": raise MergeError(f"target {name} has dtype {e['dtype']}; BF16 expected")
        want = [b[1][0], a[1][1]]
        if list(e["shape"]) != want: raise MergeError(f"target {name} has shape {e['shape']}; the adapter's B @ A is {want}")
        s, en = e["data_offsets"]
        plan.append((name, data_start + s, data_start + en, list(e["shape"]), a, b))
    return sorted(plan, key=lambda t: t[1])


def _copy_stream(src, dst, log):
    n, t0 = 0, time.time()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for b in iter(lambda: fi.read(CHUNK), b""):
            fo.write(b); n += len(b)
            if n % (CHUNK * 32) == 0: log(f"[merge] copied {n / 2**30:.1f} GiB ({n / max(time.time() - t0, 1e-9) / 2**20:.0f} MiB/s)")
        fo.flush(); os.fsync(fo.fileno())
    return n


def copy_base(base_dir, dst_dir, shard, log):
    """Copy every entry of base_dir (symlinks resolved) into dst_dir; the shard by chunked streaming. Returns (bytes copied, other files)."""
    total, others = 0, []
    for p in sorted(Path(base_dir).iterdir()):
        if p.name in (MARKER, STATS_FILE): continue
        src, dst = p.resolve(), Path(dst_dir) / p.name
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=False, dirs_exist_ok=True)
            for f in sorted(x for x in dst.rglob("*") if x.is_file()):
                total += f.stat().st_size; others.append(str(f.relative_to(dst_dir)))
        elif p.name == shard:
            total += _copy_stream(src, dst, log)
        else:
            if dst.is_symlink() or dst.exists(): dst.unlink()
            shutil.copyfile(src, dst); total += dst.stat().st_size; others.append(p.name)
    return total, others


def _outside(a, b, ranges):
    """Sub-intervals of [a, b) not covered by the sorted (start, end) `ranges`."""
    out, cur = [], a
    for s, e in ranges:
        if e <= cur or s >= b: continue
        if s > cur: out.append((cur, s))
        cur = max(cur, e)
    if cur < b: out.append((cur, b))
    return out


def _resolve_rel(base_dir, rel):
    """base_dir/rel with the top-level entry's symlink resolved (entries inside a copied directory resolve through the directory)."""
    first, *rest = Path(rel).parts
    return (Path(base_dir) / first).resolve().joinpath(*rest)


def verify(src_shard, dst_shard, header, plan, new, base_dir, dst_dir, others):
    """Header bytes, every patched range, first/last/3 seeded 4 MiB windows outside the targets, and every other copied file's sha256."""
    v = {}
    size = os.path.getsize(src_shard)
    v["size_identical"] = os.path.getsize(dst_shard) == size
    with open(src_shard, "rb") as fs, open(dst_shard, "rb") as fd:
        v["header_identical"] = fd.read(len(header)) == header
        mism = []
        for name, s, e, *_ in plan:
            fd.seek(s)
            if fd.read(e - s) != new[name]: mism.append(name)
        v["patched_ranges_match"] = not mism; v["n_patched_checked"] = len(plan)
        if mism: v["patched_mismatch"] = mism[:5]
        w = min(WINDOW, size); rng = random.Random(WINDOW_SEED)
        starts = [0, size - w] + [rng.randrange(0, size - w + 1) for _ in range(N_RANDOM_WINDOWS)]
        ranges = [(s, e) for _, s, e, *_ in plan]; wins = []
        for a in starts:
            segs = _outside(a, a + w, ranges); same = True; nb = 0
            for s, e in segs:
                fs.seek(s); fd.seek(s); same &= fs.read(e - s) == fd.read(e - s); nb += e - s
            wins.append({"start": a, "bytes_compared": nb, "identical": bool(same)})
        v["windows"] = wins; v["windows_identical"] = all(x["identical"] for x in wins)
    diff = [f for f in others if _sha256_file(_resolve_rel(base_dir, f)) != _sha256_file(Path(dst_dir) / f)]
    v["other_files_identical"] = not diff; v["n_other_files"] = len(others)
    if diff: v["other_files_differ"] = diff[:5]
    v["ok"] = bool(v["size_identical"] and v["header_identical"] and v["patched_ranges_match"] and v["windows_identical"] and v["other_files_identical"])
    return v


def _summ(stats):
    n = sum(s["numel"] for s in stats)
    return {"n": len(stats), "numel": n, "mean_abs_w": sum(s["mean_abs_w"] * s["numel"] for s in stats) / n,
            "mean_abs_delta": sum(s["mean_abs_delta"] * s["numel"] for s in stats) / n, "max_abs_delta": max(s["max_abs_delta"] for s in stats),
            "frac_changed": sum(s["frac_changed"] * s["numel"] for s in stats) / n}


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=1)); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def read_marker(dst_dir):
    try: return json.loads((Path(dst_dir) / MARKER).read_text())
    except (OSError, ValueError): return None


def merge(base_dir, adapter_dir, dst_dir, scale=None, log=print, expect_targets=N_TARGETS, backend=None):
    """base_dir (release snapshot) + adapter_dir (release-named LoRA) -> dst_dir, a full copy with the targets merged. Returns the report (also
    MERGE_DONE.json's content). A dst_dir whose MERGE_DONE.json names the same adapter sha256 and scale is returned as is (reused=True).
    Raises MergeError on any failed check; MERGE_DONE.json is then absent."""
    t0 = time.time(); dst = Path(dst_dir)
    adapter_sha = _sha256_file(Path(adapter_dir) / CA.ADAPTER_FILE)
    cfg, scale, adapter = read_adapter(adapter_dir, scale)
    done = read_marker(dst)
    if done and done.get("adapter_sha256") == adapter_sha and done.get("scale") == scale and done.get("verified", {}).get("ok"):
        log(f"[merge] {dst}/{MARKER} matches adapter sha256 {adapter_sha[:12]}: reusing"); return {**done, "reused": True}
    dst.mkdir(parents=True, exist_ok=True)
    for f in (MARKER, STATS_FILE):
        if (dst / f).exists(): (dst / f).unlink()                          # a stale or mismatched merge is redone from scratch
    shard = _shard_name(base_dir, list(adapter))
    src_shard = (Path(base_dir) / shard).resolve()
    header, hdr, data_start, data_end = parse_header(src_shard)
    if os.path.getsize(src_shard) != data_end: raise MergeError(f"{shard}: file size {os.path.getsize(src_shard)} != data end {data_end}")
    plan = plan_targets(hdr, data_start, adapter)
    if len(plan) != expect_targets: raise MergeError(f"{len(plan)} targets, expected {expect_targets}")
    new, stats, backends = {}, {}, set()
    with open(src_shard, "rb") as f:
        for name, s, e, shape, a, b in plan:
            f.seek(s); raw = f.read(e - s)
            try: new[name], stats[name], used = merged_bytes(raw, shape, a, b, scale, backend)
            except MergeError as ex: raise MergeError(f"{name}: {ex}") from None
            if len(new[name]) != e - s: raise MergeError(f"{name}: merged size {len(new[name])} != {e - s}")
            backends.add(used)
    log(f"[merge] computed {len(plan)} merged targets (scale {scale}, {'/'.join(sorted(backends))}); copying {base_dir} -> {dst}")
    copied, others = copy_base(base_dir, dst, shard, log)
    dst_shard = dst / shard
    with open(dst_shard, "r+b") as f:
        for name, s, e, *_ in plan:
            f.seek(s); f.write(new[name])
        f.flush(); os.fsync(f.fileno())
    ver = verify(src_shard, dst_shard, header, plan, new, base_dir, dst, others)
    ver["n_targets_ok"] = len(plan) == expect_targets; ver["ok"] = bool(ver["ok"] and ver["n_targets_ok"])
    if not ver["ok"]: raise MergeError(f"verification failed: {json.dumps({k: v for k, v in ver.items() if k != 'windows'})[:600]}")
    mod = lambda n: n.rsplit(".", 2)[-2]
    per_module = {m: sum(mod(n) == m for n in stats) for m in sorted({mod(n) for n in stats})}
    rep = {"base_dir": str(base_dir), "adapter_dir": str(adapter_dir), "dst_dir": str(dst), "shard": shard, "adapter_sha256": adapter_sha,
           "scale": scale, "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"), "backend": "/".join(sorted(backends)),
           "n_targets": len(plan), "per_module": per_module,
           "stats": {"aggregate": _summ(list(stats.values())), "per_module": {m: _summ([s for n, s in stats.items() if mod(n) == m]) for m in per_module}},
           "bytes_copied": copied, "verified": ver, "secs": round(time.time() - t0, 1)}
    _write_json(dst / STATS_FILE, stats)
    _write_json(dst / MARKER, rep)                                        # last: its presence means a complete, verified merge
    log(f"[merge] done in {rep['secs']} s: {len(plan)} targets, frac_changed {rep['stats']['aggregate']['frac_changed']:.3f}")
    return rep


# ---- preflight ----------------------------------------------------------------------------------------------------------------------------
def _write_shard(path, tensors):
    """tensors {name: (dtype, shape, raw)} in the given order -> safetensors file (same format as the release: u64 length + JSON + data)."""
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for k, (dt, shape, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}; off += len(raw)
    h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little")); f.write(h)
        for _, _, raw in tensors.values(): f.write(raw)


def build_synthetic(tmp_dir, rank=2, alpha=4, seed=0):
    """A tiny release-like snapshot (one shard: 2 BF16 targets among other tensors, an index, a symlinked config) and a matching release-named
    adapter under tmp_dir. Returns (base_dir, adapter_dir, the two target names)."""
    np = _np(); rs = np.random.RandomState(seed); t = Path(tmp_dir)
    base, blobs, ad = t / "base", t / "blobs", t / "adapter"
    for d in (base, blobs, ad): d.mkdir(parents=True, exist_ok=True)
    bf = lambda a: ("BF16", list(a.shape), f32_to_bf16_bits(a.astype(np.float32)).tobytes())
    q, o = "model.llm.layers.0.attn.wq_du.weight", "model.llm.layers.1.attn.wo_ud.weight"
    tensors = {"model.llm.embed.weight": bf(rs.randn(16, 8)), q: bf(rs.randn(12, 8) * 0.05),
               "model.llm.layers.0.attn.k_sconv.weight": ("F32", [4, 1, 4], rs.randn(16).astype("<f4").tobytes()),
               "model.llm.layers.0.mlp.experts.w13_weight.weight_packed": ("U8", [64, 32], rs.randint(0, 255, 64 * 32).astype("u1").tobytes()),
               o: bf(rs.randn(8, 12) * 0.05), "model.llm.norm.weight": bf(rs.randn(8))}
    _write_shard(blobs / "shard-blob", tensors)
    if (base / SHARD).is_symlink() or (base / SHARD).exists(): (base / SHARD).unlink()
    os.symlink(blobs / "shard-blob", base / SHARD)
    (blobs / "cfg-blob").write_text(json.dumps({"architectures": ["Synthetic"]}))
    if (base / "config.json").is_symlink() or (base / "config.json").exists(): (base / "config.json").unlink()
    os.symlink(blobs / "cfg-blob", base / "config.json")
    (base / INDEX).write_text(json.dumps({"weight_map": {k: SHARD for k in tensors}}))
    (base / "tiktoken").mkdir(exist_ok=True); (base / "tiktoken" / "vocab.txt").write_text("a b c\n")
    lora = {}
    for name, (d_out, d_in) in ((q, (12, 8)), (o, (8, 12))):
        stem = ADAPTER_PREFIX + name[:-len(".weight")]
        lora[stem + ".lora_A.weight"] = bf(rs.randn(rank, d_in) * 0.3)
        lora[stem + ".lora_B.weight"] = bf(rs.randn(d_out, rank) * 0.3)
    CA.write_safetensors(ad / CA.ADAPTER_FILE, lora)
    (ad / CA.CONFIG_FILE).write_text(json.dumps({"r": rank, "lora_alpha": alpha, "use_rslora": False, "use_dora": False, "fan_in_fan_out": False,
                                                 "target_modules": list(CA.TARGET_MODULES)}))
    return str(base), str(ad), [q, o]


def expected_merge(base_dir, adapter_dir, name, scale=None):
    """Independent numpy reference for one target: bf16_rne(f32(W) + scale * f32(B) @ f32(A)) bit patterns (uint16 array)."""
    np = _np()
    cfg = json.loads((Path(adapter_dir) / CA.CONFIG_FILE).read_text()); s = scale if scale is not None else cfg["lora_alpha"] / cfg["r"]
    sh = (Path(base_dir) / SHARD).resolve(); _, hdr, start, _ = parse_header(sh)
    e = hdr[name]; b0, b1 = e["data_offsets"]
    with open(sh, "rb") as f: f.seek(start + b0); raw = f.read(b1 - b0)
    ten, _ = CA.read_safetensors(Path(adapter_dir) / CA.ADAPTER_FILE); stem = ADAPTER_PREFIX + name[:-len(".weight")]
    A, B = _to_f32(*ten[stem + ".lora_A.weight"]), _to_f32(*ten[stem + ".lora_B.weight"])
    return f32_to_bf16_bits(_to_f32("BF16", e["shape"], raw) + np.float32(s) * (B @ A)).reshape(e["shape"])


def check_real_header(base_dir, adapter_dir=None):
    """Read-only: the real base shard's header holds all N_TARGETS targets as BF16 with TARGET_SHAPES, the file size equals the data end, and (when
    adapter_dir is given) the adapter passes read_adapter and plan_targets against it. Never raises."""
    rep = {"base_dir": str(base_dir)}
    try:
        targets = [f"model.llm.layers.{n}.attn.{m}.weight" for n in range(CA.N_LAYERS) for m in CA.TARGET_MODULES]
        shard = _shard_name(base_dir, targets); p = (Path(base_dir) / shard).resolve()
        _, hdr, start, end = parse_header(p); size = os.path.getsize(p)
        rep.update(shard=shard, resolved=str(p), file_size=size, data_end=end, size_ok=size == end, n_tensors=len(hdr))
        bad = [(t, hdr.get(t, {}).get("dtype"), hdr.get(t, {}).get("shape")) for t in targets
               if t not in hdr or hdr[t]["dtype"] != "BF16" or list(hdr[t]["shape"]) != TARGET_SHAPES[t.rsplit(".", 2)[-2]]]
        rep["n_targets_found"] = len(targets) - len(bad); rep["bad_targets"] = bad[:5]
        rep["targets_ok"] = not bad and len(targets) == N_TARGETS
        if adapter_dir is not None:
            _, scale, ad = read_adapter(adapter_dir); plan = plan_targets(hdr, start, ad)
            rep["adapter"] = {"scale": scale, "n_targets": len(plan), "ok": len(plan) == N_TARGETS}
        rep["ok"] = bool(rep["size_ok"] and rep["targets_ok"] and rep.get("adapter", {"ok": True})["ok"])
    except Exception as e:
        rep.update(ok=False, error=repr(e)[:400])
    return rep


def preflight_merge(base_dir, adapter_dir, tmp_dir, log=print):
    """The real merge() end to end on a synthetic shard in tmp_dir (bit-exact against an independent reference, non-targets and header identical,
    second run reused), plus check_real_header(base_dir, adapter_dir). Never raises."""
    rep = {}
    t0 = time.time()
    try:
        sb, sa, names = build_synthetic(Path(tmp_dir) / "synthetic")
        dst = Path(tmp_dir) / "synthetic" / "merged"
        r1 = merge(sb, sa, dst, log=log, expect_targets=2)
        r2 = merge(sb, sa, dst, log=log, expect_targets=2)
        np = _np(); _, hdr, start, _ = parse_header(dst / SHARD)
        exact = {}
        with open(dst / SHARD, "rb") as f:
            for n in names:
                b0, b1 = hdr[n]["data_offsets"]; f.seek(start + b0)
                got = np.frombuffer(f.read(b1 - b0), "<u2").reshape(hdr[n]["shape"]); want = expected_merge(sb, sa, n)
                # torch's fp32 matmul may sum in another order than numpy's: allow a 1-ulp bf16 difference there, exact under numpy
                exact[n] = int(np.abs(got.astype(np.int32) - want.astype(np.int32)).max())
        rep["synthetic"] = {"ok": bool(r1["verified"]["ok"] and r2.get("reused") and r1["n_targets"] == 2 and max(exact.values()) <= 1
                                       and (r1["backend"] == "torch" or max(exact.values()) == 0)),
                            "max_ulp_diff": exact, "backend": r1["backend"], "reused": bool(r2.get("reused")), "frac_changed": r1["stats"]["aggregate"]["frac_changed"]}
    except Exception as e:
        rep["synthetic"] = {"ok": False, "error": repr(e)[:400]}
    rep["synthetic"]["secs"] = round(time.time() - t0, 2)
    rep["real_header"] = check_real_header(base_dir, adapter_dir)
    rep["ok"] = bool(rep["synthetic"]["ok"] and rep["real_header"]["ok"])
    return rep


def main(argv):
    if len(argv) == 4 and argv[0] == "--preflight":
        print(json.dumps(preflight_merge(*argv[1:]), indent=1)); return
    if len(argv) != 3: sys.exit("usage: merge_adapter.py BASE_DIR ADAPTER_DIR DST_DIR | merge_adapter.py --preflight BASE_DIR ADAPTER_DIR TMP_DIR")
    print(json.dumps(merge(*argv), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])

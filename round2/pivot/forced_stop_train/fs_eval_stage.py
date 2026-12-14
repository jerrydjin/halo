"""Multi-adapter eval stage body for the forced-stop round (dev pick on L3 seeds 20000-20029, then the preregistered 2 x 100-seed screen).
One model load; every adapter arm is a named PEFT adapter on the same PeftModel and the base arm runs inside `disable_adapter()`. Chunks are run
ARM-INTERLEAVED (chunk k: every arm in order, same sampling seed) so a deadline cut still leaves a paired subset; records/result are committed after
every pass. An adapter identity guard (lora_B abs-sum read from each adapter file vs the live, active adapter) refuses swapped or duplicate adapters
before any generation. Pure python: CPU-importable, no modal import; the eval/ladder packages are imported lazily (the default loader only)."""
import contextlib, json, os, struct, sys, tempfile, time
from pathlib import Path

try:
    import pivot_stage_eval as E
except ImportError:                                   # local checkout: the stage library sits in ../modal (in the container it is /code)
    sys.path.append(str(Path(__file__).resolve().parent.parent / "modal"))
    import pivot_stage_eval as E

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MAX_B = 34
TEMP = 1.0
SEED_BASE = 100
FIRST_ADAPTER_NAME = "default"                        # PEFT's name for the adapter the loader attaches
FP_REL_TOL = 1e-3                                     # file vs live lora_B abs-sum agreement
FP_DISTINCT_REL = 1e-6                                # two adapters closer than this are the same adapter
_ST_DTYPES = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1", "U8": "u1"}


def read_safetensors(path):
    """{name: float64 ndarray} for every tensor of a .safetensors file (format: u64-le header length, JSON header, raw little-endian data)."""
    import numpy as np
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); buf = f.read()
    out = {}
    for name, meta in hdr.items():
        if name == "__metadata__": continue
        b, e = meta["data_offsets"]; raw = buf[b:e]
        if meta["dtype"] == "BF16": a = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif meta["dtype"] in _ST_DTYPES: a = np.frombuffer(raw, _ST_DTYPES[meta["dtype"]])
        else: raise ValueError(f"unsupported safetensors dtype {meta['dtype']} for {name} in {path}")
        out[name] = a.astype(np.float64).reshape(meta["shape"])
    return out


def file_fingerprint(adapter_dir):
    """(sum |lora_B|, number of lora_B tensors) read from adapter_dir/adapter_model.safetensors."""
    import numpy as np
    ts = read_safetensors(os.path.join(adapter_dir, "adapter_model.safetensors"))
    bs = [v for k, v in ts.items() if ".lora_B." in k]
    return float(sum(np.abs(v).sum() for v in bs)), len(bs)


def _abs_sum(t):
    if hasattr(t, "detach"): return float(t.detach().float().abs().sum().item())
    import numpy as np
    return float(np.abs(np.asarray(t, dtype=np.float64)).sum())


def live_fingerprint(model, adapter_name):
    """(sum |lora_B|, number of lora_B tensors) of one named adapter of a loaded PeftModel."""
    needle = f".lora_B.{adapter_name}."; vals = [_abs_sum(p) for n, p in model.named_parameters() if needle in n]
    return float(sum(vals)), len(vals)


def _close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-30)


def _duplicates(fps):
    names = list(fps); return [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if _close(fps[a], fps[b], FP_DISTINCT_REL)]


def _arms_error(arms):
    names = [n for n, _ in arms]
    if len(set(names)) != len(names): return f"arm names not unique: {names}"
    ads = [n for n, d in arms if d is not None]
    if not ads: return "no adapter arm: at least one arm needs an adapter (the loader attaches the first one)"
    if FIRST_ADAPTER_NAME in ads[1:]: return f"arm name {FIRST_ADAPTER_NAME!r} is reserved for the first adapter arm"
    return None


def _active_ok(model, name):
    act = getattr(model, "active_adapter", None)
    return act is None or act == name or act == [name]


def default_loader(temp=TEMP):
    def load(adapter_dir):
        import run_eval
        return run_eval.load_generate(MODEL_ID, adapter_dir, {"temperature": temp, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}}, "eager")
    return load


def run_multi(launch, fn_timeout, dl, volume, items, arms, out_root, kind, max_b=MAX_B, loader=None, log=print, temp=TEMP, seed_base=SEED_BASE):
    """Generate every item once per arm (arms = ordered [(name, adapter_dir | None)]), chunk-interleaved, one model load.
    Writes Path(out_root)/kind/{records.json,result.json} and commits the volume after every pass. Returns the result dict
    (with `error` and no generation when an adapter is missing or the identity guard fails)."""
    t_fn = time.time(); deadline = min(launch + dl - 12, t_fn + fn_timeout - 12)
    arms = [(str(n), (str(d) if d is not None else None)) for n, d in arms]
    out = Path(out_root) / kind; out.mkdir(parents=True, exist_ok=True)
    res = {"kind": kind, "boot_s_since_launch": round(t_fn - launch, 1), "arms": [[n, d] for n, d in arms], "temperature": temp, "max_b": max_b,
           "seed_base": seed_base, "n_items": len(items), "fingerprints": {}, "chunks": [], "done": False}
    recs = {n: {} for n, _ in arms}

    def flush():
        (out / "result.json").write_text(json.dumps(res, indent=1)); (out / "records.json").write_text(json.dumps(recs)); volume.commit()

    def fail(msg):
        res["error"] = msg; log("[fs_eval] ERROR", msg); flush(); return res

    err = _arms_error(arms)
    if err: return fail(err)
    ad_arms = [(n, d) for n, d in arms if d is not None]
    for n, d in ad_arms:
        if not os.path.isfile(os.path.join(d, "adapter_config.json")): return fail(f"adapter missing: {n}: {d}")
        if not os.path.isfile(os.path.join(d, "adapter_model.safetensors")): return fail(f"adapter weights missing: {n}: {d}/adapter_model.safetensors")
    peft_name = {n: (FIRST_ADAPTER_NAME if i == 0 else n) for i, (n, _) in enumerate(ad_arms)}
    file_fp = {}
    for n, d in ad_arms:
        fp, k = file_fingerprint(d); file_fp[n] = fp
        res["fingerprints"][n] = {"adapter_dir": d, "peft_name": peft_name[n], "file_lora_B_abs_sum": fp, "file_lora_B_tensors": k}
        if k == 0 or fp <= 0: return fail(f"adapter {n} has no non-zero lora_B tensors in {d} (a zero adapter is the base model)")
    dup = _duplicates(file_fp)
    if dup: return fail(f"identical adapter fingerprints (file): {dup}")

    loader = loader or default_loader(temp)
    generate, tok = loader(ad_arms[0][1]); model = generate.model
    for n, d in ad_arms[1:]: model.load_adapter(d, adapter_name=n)
    res["load_done_since_launch"] = round(time.time() - launch, 1)
    live_fp = {}
    for n, _ in ad_arms:
        model.set_adapter(peft_name[n])
        if not _active_ok(model, peft_name[n]): return fail(f"set_adapter({peft_name[n]!r}) left active adapter {getattr(model, 'active_adapter', None)!r}")
        fp, k = live_fingerprint(model, peft_name[n]); live_fp[n] = fp
        res["fingerprints"][n].update({"live_lora_B_abs_sum": fp, "live_lora_B_tensors": k})
        if k != res["fingerprints"][n]["file_lora_B_tensors"] or not _close(fp, file_fp[n], FP_REL_TOL):
            return fail(f"adapter {n}: live fingerprint {fp} ({k} tensors) != file {file_fp[n]} ({res['fingerprints'][n]['file_lora_B_tensors']} tensors), rel tol {FP_REL_TOL}")
    dup = _duplicates(live_fp)
    if dup: return fail(f"identical adapter fingerprints (live): {dup}")
    flush()

    lens = [len(tok(generate.render(it["prompt"], {"reasoning_effort": 0.1}), add_special_tokens=False)["input_ids"]) for it in items]
    plan = E.chunk(lens, max_b=max_b); res["plan"] = [{"n": len(c), "max_len": max(lens[i] for i in c)} for c in plan]; log("[fs_eval] plan", res["plan"])
    for ci, idx in enumerate(plan):
        for n, d in arms:
            left = deadline - time.time() - 3
            if left < 5: res["chunks"].append({"chunk": ci, "arm": n, "skipped_deadline": len(idx)}); flush(); continue
            if d is None: ctx = model.disable_adapter()
            else:
                model.set_adapter(peft_name[n]); ctx = contextlib.nullcontext()
                if not _active_ok(model, peft_name[n]): return fail(f"chunk {ci} arm {n}: active adapter {getattr(model, 'active_adapter', None)!r} != {peft_name[n]!r}")
            sp = {"temperature": temp, "top_p": 1.0, "max_new_tokens": E.CAP, "chat_template_kwargs": {"reasoning_effort": 0.1}, "max_time": left}   # NO stop_frac
            t0 = time.time()
            with ctx: outp = generate([items[i]["prompt"] for i in idx], seed_base + ci, sp)       # same sampling seed for every arm of a chunk
            fin = sum(1 for o in outp if o[2]); tcut = sum(1 for o in outp if (not o[2]) and o[1] < E.CAP)
            for i, o in zip(idx, outp): recs[n][items[i]["id"]] = {"id": items[i]["id"], "text": o[0], "n_tokens": o[1], "finished": o[2]}
            res["chunks"].append({"chunk": ci, "arm": n, "n": len(idx), "max_len": max(lens[i] for i in idx), "secs": round(time.time() - t0, 1),
                                  "finished": fin, "time_cut": tcut, "since_launch": round(time.time() - launch, 1)})
            log("[fs_eval]", res["chunks"][-1], flush=True); flush()
    res["done"] = not any("skipped_deadline" in c for c in res["chunks"]); res["since_launch_s"] = round(time.time() - launch, 1); flush(); return res


# ---------------------------------------------------------------- CPU twin (fake model; the REAL run_multi body)

def _save_safetensors_np(tensors, path):
    """Same on-disk format as safetensors.torch.save_file, for float32 numpy arrays (used when safetensors/torch are not installed)."""
    import numpy as np
    hdr, blobs, off = {}, [], 0
    for k in sorted(tensors):
        b = np.ascontiguousarray(tensors[k], dtype="<f4").tobytes(); hdr[k] = {"dtype": "F32", "shape": list(tensors[k].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as f: f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _write_fake_adapter(d, scale):
    import numpy as np
    os.makedirs(d, exist_ok=True)
    json.dump({"peft_type": "LORA", "r": 16, "lora_alpha": 32, "base_model_name_or_path": MODEL_ID}, open(os.path.join(d, "adapter_config.json"), "w"))
    rng = np.random.default_rng(0)
    ts = {f"base_model.model.layers.{i}.self_attn.q_proj.lora_{ab}.weight": (rng.standard_normal((4, 3)) * (scale if ab == "B" else 1.0)).astype("float32")
          for i in range(2) for ab in "AB"}
    try:
        import torch
        from safetensors.torch import save_file
        save_file({k: torch.from_numpy(v) for k, v in ts.items()}, os.path.join(d, "adapter_model.safetensors"))
    except ImportError:
        _save_safetensors_np(ts, os.path.join(d, "adapter_model.safetensors"))


class _FakePeft:
    """PeftModel stand-in: named adapters from safetensors files, set_adapter/active_adapter, disable_adapter context, named_parameters with PEFT's key layout."""
    def __init__(self, first_dir, events, live_scale):
        self.events, self.live_scale = events, live_scale; self.adapters = {}; self.active = None; self.disabled = False
        self._attach(first_dir, FIRST_ADAPTER_NAME); self.active = FIRST_ADAPTER_NAME

    def _attach(self, d, name):
        s = self.live_scale.get(name, 1.0)
        self.adapters[name] = {k: (v * s if ".lora_B." in k else v) for k, v in read_safetensors(os.path.join(d, "adapter_model.safetensors")).items()}

    @property
    def active_adapter(self): return self.active

    def load_adapter(self, d, adapter_name):
        self.events.append(("load", adapter_name)); self._attach(d, adapter_name)

    def set_adapter(self, name):
        assert name in self.adapters, name; self.events.append(("set", name)); self.active = name

    @contextlib.contextmanager
    def disable_adapter(self):
        self.events.append(("disable",)); self.disabled = True
        try: yield
        finally: self.disabled = False; self.events.append(("enable",))

    def named_parameters(self):
        import numpy as np
        yield "base_model.model.layers.0.self_attn.q_proj.base_layer.weight", np.ones((3, 3))
        for name, ts in self.adapters.items():
            for k, v in ts.items(): yield k.replace(".lora_A.", f".lora_A.{name}.").replace(".lora_B.", f".lora_B.{name}."), v


class _FakeGenerate:
    def __init__(self, model, events): self.model, self.events, self.calls = model, events, []

    def render(self, p, kw): return p

    def __call__(self, prompts, seed, sp):
        state = "base" if self.model.disabled else self.model.active
        self.events.append(("gen", state)); self.calls.append({"state": state, "seed": seed, "n": len(prompts), "sp": dict(sp)})
        return [(f"{state}|{seed}|{p[:6]}", 900 if seed % 2 == 0 else E.CAP, seed % 2 == 0) for p in prompts]


class _Vol:
    def __init__(self): self.n = 0

    def commit(self): self.n += 1


def multi_twin():
    """Run the REAL run_multi with a fake loader/generate/PeftModel and fake adapter files. No model, no GPU, no network."""
    items = [{"id": f"it{i:02d}", "prompt": f"p{i:02d} " + "x" * (40 + 4 * i)} for i in range(12)]
    tok = lambda s, add_special_tokens=False: {"input_ids": list(range(len(s) // 4))}
    quiet = lambda *a, **k: None
    out = {}

    def harness(td, arms, kind, live_scale=None, fn_timeout=600, dl=588):
        events, st = [], {"loads": 0, "gen": None}
        def loader(first_dir):
            st["loads"] += 1; m = _FakePeft(first_dir, events, live_scale or {}); st["gen"] = _FakeGenerate(m, events); return st["gen"], tok
        vol = _Vol()
        r = run_multi(time.time(), fn_timeout, dl, vol, items, arms, td, kind, max_b=6, loader=loader, log=quiet)
        return r, events, st, vol

    with tempfile.TemporaryDirectory() as td:
        a1, a2, a3 = (os.path.join(td, n) for n in ("ckpt50", "grpo50", "combined50"))
        _write_fake_adapter(a1, 1.0); _write_fake_adapter(a2, 2.0); _write_fake_adapter(a3, 3.0)
        arms = [("ckpt50", a1), ("base", None), ("grpo50", a2)]
        r, events, st, vol = harness(td, arms, "mix")
        calls = st["gen"].calls if st["gen"] else []
        want_state = {"ckpt50": FIRST_ADAPTER_NAME, "base": "base", "grpo50": "grpo50"}
        out["interleaved_3x2_chunks"] = [(c["chunk"], c["arm"]) for c in r.get("chunks", [])] == [(k, n) for k in (0, 1) for n, _ in arms]
        out["one_load_two_adapters"] = st["loads"] == 1 and [e for e in events if e[0] == "load"] == [("load", "grpo50")]
        rec = json.load(open(os.path.join(td, "mix", "records.json")))
        out["records_complete_every_arm"] = (r.get("done") is True and all(set(rec[n]) == {it["id"] for it in items} for n, _ in arms)
                                             and all(set(v) == {"id", "text", "n_tokens", "finished"} for n, _ in arms for v in rec[n].values()) and vol.n >= 6)
        out["arm_text_matches_arm"] = all(rec[n][i]["text"].startswith(want_state[n] + "|") for n, _ in arms for i in rec[n])
        out["same_seed_per_chunk"] = [c["seed"] for c in calls] == [100, 100, 100, 101, 101, 101]
        out["T1_no_stop_frac"] = len(calls) == 6 and all(c["sp"]["temperature"] == 1.0 and c["sp"]["top_p"] == 1.0 and "stop_frac" not in c["sp"] and c["sp"]["max_new_tokens"] == E.CAP
                                                         and c["sp"]["chat_template_kwargs"] == {"reasoning_effort": 0.1} and c["sp"]["max_time"] > 0 for c in calls)
        gi = [i for i, e in enumerate(events) if e[0] == "gen"]
        out["set_adapter_before_each_pass"] = (len(gi) == 6 and all(events[i] == ("gen", want_state[arms[k % 3][0]]) for k, i in enumerate(gi))
                                               and all(events[i - 1] == ("set", want_state[arms[k % 3][0]]) for k, i in enumerate(gi) if arms[k % 3][1] is not None))
        out["base_inside_disable_adapter"] = all(events[i - 1] == ("disable",) and events[i + 1] == ("enable",) for k, i in enumerate(gi) if arms[k % 3][1] is None)
        fps = r.get("fingerprints", {})
        out["fingerprints_recorded"] = (set(fps) == {"ckpt50", "grpo50"} and all(_close(f["file_lora_B_abs_sum"], f["live_lora_B_abs_sum"], 1e-9) for f in fps.values())
                                        and _close(fps["grpo50"]["file_lora_B_abs_sum"], 2 * fps["ckpt50"]["file_lora_B_abs_sum"], 1e-6))
        r3, ev3, st3, _ = harness(td, [("ckpt50", a1), ("grpo50", a2), ("combined50", a3)], "dev3")
        out["three_adapters"] = r3.get("done") is True and [c["state"] for c in st3["gen"].calls] == [FIRST_ADAPTER_NAME, "grpo50", "combined50"] * 2

        dup = os.path.join(td, "dup"); _write_fake_adapter(dup, 2.0)
        rd, _, std, _ = harness(td, [("ckpt50", a1), ("grpo50", a2), ("copy", dup)], "dup")
        out["identical_fingerprint_refused"] = "identical adapter fingerprints" in rd.get("error", "") and std["loads"] == 0 and "error" in json.load(open(os.path.join(td, "dup", "result.json")))
        rm, _, stm, _ = harness(td, [("ckpt50", a1), ("grpo50", a2)], "mismatch", live_scale={"grpo50": 1.01})
        out["file_live_mismatch_refused"] = "live fingerprint" in rm.get("error", "") and stm["gen"].calls == []
        rx, _, stx, _ = harness(td, [("ckpt50", a1), ("grpo50", os.path.join(td, "nope"))], "missing")
        out["missing_adapter_refused"] = "adapter missing" in rx.get("error", "") and stx["loads"] == 0 and "error" in json.load(open(os.path.join(td, "missing", "result.json")))
        rn, _, stn, _ = harness(td, [("base", None)], "nobody")
        out["no_adapter_arm_refused"] = "no adapter arm" in rn.get("error", "") and stn["loads"] == 0
        rt, _, stt, _ = harness(td, arms, "late", fn_timeout=20, dl=8)                     # deadline already past
        out["deadline_skip"] = (rt.get("done") is False and stt["gen"].calls == [] and len(rt["chunks"]) == 6
                                and all(c.get("skipped_deadline") == 6 for c in rt["chunks"]) and json.load(open(os.path.join(td, "late", "result.json")))["done"] is False)
    out["ok"] = all(out.values()); return out


if __name__ == "__main__":
    print(json.dumps(multi_twin(), indent=1))

"""Modal app `interp-armc-train`: FULL arm C (curriculum GRPO) train + merge wiring, Part 4 of round2/fullswing/CLOUD_SPEC_ARM_C.md.
WRITTEN, NOT LAUNCHED by its author. Importable without modal (app = None); every body is a plain function the tests drive on CPU.
  train    (H200, T_FN 2000 s, cap (2000 + 100) x $0.001414 = $2.97; amendment A1 of PREREG_ARM_C_CURRICULUM): fs_stage.run_fs (grpo_r2's stage body,
           wrapper fs_offline_grpo.py, same health gate file) on armc-grpo.yaml with init_adapter = the stage's policy adapter (sha checked),
           max_steps = save_steps = ceil(groups x 4 / 8) (one epoch over every mixed group; each group is 4 completion rows, accumulation 8),
           output_dir /mnt/halo/checkpoints/interp-armc-s<stage>-lora; then the A1 instrumentation gate: (a) mean per-completion |new - init| log-prob per
           token > 0.02 on the fixed 64 held-out completions (data/heldout_gate.jsonl), (b) effective-delta relative change vs init >= 5%.
  merge    (CPU): modal_r2_sample.convert_adapter_report + merge_adapter.merge, the calls modal_r2_merge.merge_body makes, on this stage's adapter
           -> /mnt/halo/fullswing/armc/merged_s<stage>/ (MERGE_DONE.json names the release-renamed adapter sha the rollout's --expect-merge-sha takes).
  hfscore  (H100): hf_score_stage.run_hf_score on the stage adapter (fixed hf_ref.json 1,024-token sequence); vscore (A100-80GB):
           r2_sample_stage.run_smoke_merged on merged_s<stage>; strength (CPU): compare_lp.compare_strength_files, pass iff STRENGTH_MATCH.
Merge + gate worst case: $0.049 + $0.296 + $0.250 = $0.595 <= $0.60 (prereg section 5)."""
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE
for _d in (str(REPO / "round2" / "pivot" / "grpo_r2"), "/code/round2/pivot/grpo_r2"):
    if Path(_d).is_dir() and _d not in sys.path:
        sys.path.insert(0, _d)
import compare_lp as CL  # noqa: E402
import modal_r2_hfscore as MH  # noqa: E402
import modal_r2_merge as M  # noqa: E402
import modal_r2_sample as S  # noqa: E402

APP_NAME = "interp-armc-train"
STAGES = (1, 2, 3)
T_FN = 2000
RATE = 0.001414                 # H200 $/s
CAP_USD = 2.97
LOGPROB_MIN_LEFT_S = 300        # train stops this early so the log-prob gate has its HF load + 6 forwards
MAX_STEPS_CAP = 160            # A1: ceil(282 x 4 / 8) = 141 for stage 1; a larger stage must fit T_FN (8.3 s/step measured)
WEIGHT_REL_MIN = 0.05           # A1 gate (b)
HELDOUT = "/workspace/round2/fullswing/armc/data/heldout_gate.jsonl"
HELDOUT_SHA = "9a237fa0fba54e193a518709e73ef4abd84bc766503ac2cf4b198506cd446c86"
HELDOUT_N = 64
GROUPS_PER_STEP = 8
EFFECT_MIN = 0.02
MIN_STEPS_HEALTH = 20          # grpo_callbacks.MIN_STEPS, the step floor in run_fs's health verdict
K_GROUP = 4
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
CKPT50_SHA = "11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598"
PI1_MERGED = S.MERGED_C
PI1_MERGE_SHA = "493f037c91176c76aa4c92fc8584c9452f5f43fba10be2153f46c1620bf2b10a"
CKPT_ROOT_FMT = "/mnt/halo/checkpoints/interp-armc-s{stage}-lora"
MERGED_FMT = "/mnt/halo/fullswing/armc/merged_s{stage}"
RUN_FMT = "/mnt/halo/fullswing/armc/s{stage}/{what}"
CONFIG_LOCAL = HERE / "configs" / "armc-grpo.yaml"
CONFIG = "/workspace/round2/fullswing/armc/configs/armc-grpo.yaml"
GATE = "/workspace/round2/pivot/forced_stop_train/configs/fs_health_gate.yaml"     # grpo_r2's (modal_preflight_train.GATE_IMG source)
WRAPPER = "/workspace/round2/pivot/forced_stop_train/fs_offline_grpo.py"
ROWS_PREFIX = "round2/fullswing/armc/"
MERGE = {"timeout": 300, "cpu": 4.0, "memory": 32768}           # measured merge 42.8 s (grpo_r2 out/merge/MERGE_DONE.json)
HFSCORE = {"timeout": MH.KINDS["hfscore"]["timeout"], "deadline": MH.KINDS["hfscore"]["deadline"], "gpu": "H100", "rate": 0.001097}
VSCORE = {"timeout": 260, "deadline": 248, "gpu": "A100-80GB", "rate": 0.000694}  # measured: server ready 132.5 s, score first
GATE_CAP_USD = 0.60
START_OVERHEAD_S = 100
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------- literals and paths
def ckpt_root(stage):
    assert stage in STAGES, f"stage {stage!r} not in {STAGES}"
    return CKPT_ROOT_FMT.format(stage=stage)


def merged_dir(stage):
    assert stage in STAGES, f"stage {stage!r} not in {STAGES}"
    return MERGED_FMT.format(stage=stage)


def run_dir(stage, what):
    assert stage in STAGES and what in ("train", "merge", "hfscore", "vscore", "strength"), (stage, what)
    return RUN_FMT.format(stage=stage, what=what)


def train_worst_usd():
    return (T_FN + START_OVERHEAD_S) * RATE


def gate_worst_usd():
    """merge (CPU) + hfscore (H100) + vscore (A100-80GB) worst cases, each (timeout + start overhead) x rate."""
    merge = M.worst_case_usd(MERGE["timeout"], MERGE["cpu"], MERGE["memory"])
    return {"merge": merge, "hfscore": (HFSCORE["timeout"] + START_OVERHEAD_S) * HFSCORE["rate"],
            "vscore": (VSCORE["timeout"] + START_OVERHEAD_S) * VSCORE["rate"]}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _under(path, root):
    p = os.path.normpath(str(path))
    return p == root or p.startswith(root + "/")


def resolve_init(stage, init_dir="", init_sha=""):
    """-> (init_dir, init_sha) of the stage's policy adapter. Stage 1: ckpt-50 (an empty or equal argument). Stage s >= 2: a dir under stage s-1's
    output root and its adapter_model.safetensors sha256, both required. Raises AssertionError otherwise."""
    assert stage in STAGES, f"stage {stage!r} not in {STAGES}"
    if stage == 1:
        assert init_dir in ("", CKPT50), f"stage 1 starts from ckpt-50 ({CKPT50}), not {init_dir!r}"
        assert init_sha in ("", CKPT50_SHA), f"stage 1 init sha must be ckpt-50's {CKPT50_SHA[:12]}..., not {init_sha[:12]!r}"
        return CKPT50, CKPT50_SHA
    prev = ckpt_root(stage - 1)
    assert init_dir and _under(init_dir, prev), f"stage {stage} init adapter must sit under stage {stage - 1}'s {prev}, got {init_dir!r}"
    assert SHA_RE.match(init_sha or ""), f"stage {stage} needs --init-sha (sha256 of {init_dir}/adapter_model.safetensors)"
    return os.path.normpath(init_dir), init_sha


def check_adapter_sha(adapter_dir, want_sha):
    """{"path", "sha256", "ok"}: the adapter's adapter_model.safetensors hashes to want_sha. Never raises."""
    f = Path(adapter_dir) / "adapter_model.safetensors"
    got = sha256_file(f) if f.is_file() else None
    return {"path": str(f), "sha256": got, "want": want_sha, "ok": got is not None and got == want_sha}


def max_steps_for(n_groups):
    """A1: ceil(groups x K / 8) = one epoch over every mixed group (a group row expands to K = 4 completion rows; accumulation 8 completion rows
    per step), at most MAX_STEPS_CAP. Raises AssertionError under one step of groups or over the cap (the run would not fit T_FN)."""
    assert isinstance(n_groups, int) and n_groups >= GROUPS_PER_STEP, f"{n_groups!r} groups: fewer than one step of {GROUPS_PER_STEP}"
    steps = -(-n_groups * K_GROUP // GROUPS_PER_STEP)
    assert steps <= MAX_STEPS_CAP, f"{n_groups} groups need {steps} steps > cap {MAX_STEPS_CAP}"
    return steps


def stage_config(base, stage, n_groups, init_dir):
    """The stage's config dict from armc-grpo.yaml's: init_adapter, max_steps, save_steps = ceil(max_steps / 2) (A2 midpoint), output_dir. Every other key is base's."""
    c = dict(base)
    ms = max_steps_for(n_groups)
    c.update(init_adapter=str(init_dir), max_steps=ms, save_steps=-(-ms // 2), output_dir=ckpt_root(stage))   # A2: midpoint checkpoint; the trainer also saves at the last step
    return c


def write_stage_config(src, dst, stage, n_groups, init_dir):
    import yaml
    c = stage_config(yaml.safe_load(Path(src).read_text()), stage, n_groups, init_dir)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(yaml.safe_dump(c, sort_keys=False))
    return c


# ---------------------------------------------------------------- rows
def read_rows(path):
    return [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]


def check_rows(rows):
    """Pre-rendered GRPO groups as build_r2_groups writes them: str prompt (not opening with '['), K_GROUP str completions, K_GROUP float
    rewards not all equal. Raises AssertionError on the first bad row; -> number of rows."""
    assert rows, "no rows"
    for i, r in enumerate(rows):
        assert isinstance(r.get("prompt"), str) and r["prompt"] and not r["prompt"].lstrip().startswith("["), f"row {i}: prompt is not a pre-rendered str"
        cs, rw = r.get("completions"), r.get("rewards")
        assert isinstance(cs, list) and len(cs) == K_GROUP and all(isinstance(c, str) for c in cs), f"row {i}: needs {K_GROUP} str completions"
        assert isinstance(rw, list) and len(rw) == K_GROUP and all(isinstance(x, (int, float)) for x in rw), f"row {i}: needs {K_GROUP} rewards"
        assert len(set(rw)) > 1, f"row {i}: all {K_GROUP} rewards equal (build_groups drops these)"
    return len(rows)


def check_local_rows(path, expect_sha, expect_rows):
    """Raises AssertionError unless the rows file sits under round2/fullswing/armc/, has this sha256 and this many non-empty lines."""
    rel = os.path.relpath(os.path.abspath(path), REPO)
    assert rel.startswith(ROWS_PREFIX) and rel.endswith(".jsonl"), f"rows {rel} must be a .jsonl under {ROWS_PREFIX} (mounted into the image)"
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest(); n = sum(1 for ln in data.splitlines() if ln.strip())
    assert (sha, n) == (expect_sha, int(expect_rows)), f"local rows {sha[:16]}/{n} differ from --expect-sha/--expect-rows"
    return rel, sha, n


def prompt_lengths(rows, tok, max_prompt):
    """Token counts of each row's prompt (no special tokens added); ok iff every one is <= max_prompt (Halo would otherwise cut it)."""
    n = [len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) for r in rows]
    return {"max": max(n), "mean": round(sum(n) / len(n), 1), "limit": max_prompt, "over": sum(x > max_prompt for x in n), "ok": max(n) <= max_prompt}


def heldout_rows(path=None, expect_sha=HELDOUT_SHA, expect_n=HELDOUT_N):
    """The fixed A1 held-out set; raises AssertionError unless its sha256 and row count are the amendment's."""
    path = path or (HELDOUT if Path(HELDOUT).is_file() else str(HERE / "data" / "heldout_gate.jsonl"))
    data = Path(path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == expect_sha, f"{path}: sha256 differs from the amendment's {expect_sha[:12]}"
    rows = [json.loads(ln) for ln in data.splitlines() if ln.strip()]
    assert len(rows) == expect_n and all({"prompt", "completion", "seed", "turn"} <= set(r) for r in rows), f"{path}: expected {expect_n} rows"
    return rows


def _read_safetensors_f32(path):
    """-> {key: float32 ndarray}; pure numpy (BF16 widened by hand), so the check needs neither torch nor a GPU."""
    import numpy as np
    b = Path(path).read_bytes()
    n = int.from_bytes(b[:8], "little"); head = json.loads(b[8:8 + n]); base = 8 + n; out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        s0, e0 = v["data_offsets"]
        raw = np.frombuffer(b[base + s0:base + e0], dtype=np.uint16 if v["dtype"] == "BF16" else np.float32)
        out[k] = ((raw.astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16" else raw).reshape(v["shape"]).astype(np.float32)
    return out


def weight_delta_rel(new_dir, init_dir, scale=2.0):
    """A1 gate (b): ||dW_new - dW_init||_F / ||dW_init||_F over all LoRA modules, dW = (alpha/r) B A (scale 2.0 = 32/16). Frobenius norms are summed
    over modules before the root, so the ratio is global."""
    import numpy as np
    a = _read_safetensors_f32(Path(new_dir) / "adapter_model.safetensors"); b = _read_safetensors_f32(Path(init_dir) / "adapter_model.safetensors")
    assert set(a) == set(b), "adapter key sets differ"
    mods = sorted({k.rsplit(".lora_", 1)[0] for k in a})
    num = den = 0.0
    for m in mods:
        w_new = scale * a[m + ".lora_B.weight"].astype(np.float64) @ a[m + ".lora_A.weight"].astype(np.float64)
        w_old = scale * b[m + ".lora_B.weight"].astype(np.float64) @ b[m + ".lora_A.weight"].astype(np.float64)
        num += float(((w_new - w_old) ** 2).sum()); den += float((w_old ** 2).sum())
    assert den > 0, "init adapter has a zero effective delta"
    return {"modules": len(mods), "rel_change": (num ** 0.5) / (den ** 0.5), "norm_delta_init": den ** 0.5, "norm_delta_new_minus_init": num ** 0.5}


def logprob_verdict(per, weights, effect_min=EFFECT_MIN, weight_min=WEIGHT_REL_MIN):
    """A1 instrumentation gate. per: [{new, off, init}] mean per-token log-probs per held-out completion. (a) mean_i |new_i - init_i| > effect_min,
    (b) weights["rel_change"] >= weight_min. adapter_effect_ok iff both. |new - off| and the signed means are reported, not gated."""
    n = len(per)
    mean = {k: sum(p[k] for p in per) / n for k in ("new", "off", "init")}
    a = sum(abs(p["new"] - p["init"]) for p in per) / n
    off = sum(abs(p["new"] - p["off"]) for p in per) / n
    b = float(weights["rel_change"])
    return {"n": n, "mean": mean, "mean_abs_new_minus_init": a, "mean_abs_new_minus_off": off, "weight_rel_change": b, "weights": weights,
            "effect_min": effect_min, "weight_min": weight_min, "gate_a": a > effect_min, "gate_b": b >= weight_min,
            "adapter_effect_ok": bool(a > effect_min and b >= weight_min)}


def strength_verdict(smoke, hf_score):
    """compare_lp.compare_strength_files plus pass: r in [0.8, 1.2] and the 95% CI holds 1 (= verdict STRENGTH_MATCH)."""
    rep = CL.compare_strength_files(smoke or {}, hf_score or {})
    rep["pass"] = rep["verdict"] == "STRENGTH_MATCH"
    return rep


# ---------------------------------------------------------------- container bodies
def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=1)); os.replace(tmp, path)


def _train_paths():
    sys.path[:0] = ["/workspace/round2/fullswing", "/workspace", "/workspace/competition/interp_env", "/workspace/competition/repro",
                    "/workspace/round2/pivot/forced_stop_train", "/workspace/round2/pivot/modal", "/workspace/round2/pivot/grpo", "/workspace/round2/fullcap"]


def logprob_gate(adapter_dir, init_dir, rows=None, effect_min=EFFECT_MIN):
    """A1 gate (docs: PREREG amendment A1). HF + PEFT (eval_interp.HFBackend, as fsw_train_lib.logprob_check): new adapter ('default'), disable_adapter(),
    init adapter ('init') on the fixed held-out completions (heldout_rows); mean per-token log-prob via fsw_train_lib.mean_logprob. `rows` (the train
    rows) is unused: the set is fixed. Plus the weight-space check (weight_delta_rel)."""
    import argparse
    import eval_interp as EV
    import fsw_train_lib as FL
    t0 = time.time()
    held = heldout_rows()
    weights = weight_delta_rel(adapter_dir, init_dir)
    a = argparse.Namespace(model=EV.MODEL_ID, revision=EV.MODEL_REV, loader="multimodal", attn="eager", adapter=adapter_dir, effort=0.1)
    be = EV.HFBackend(a, log=print)
    be.model.load_adapter(init_dir, adapter_name="init")
    per = []
    for g in held:
        be.model.set_adapter("default"); new, nt = FL.mean_logprob(be, g["prompt"], g["completion"])
        with be.model.disable_adapter():
            off, _ = FL.mean_logprob(be, g["prompt"], g["completion"])
        be.model.set_adapter("init"); ini, _ = FL.mean_logprob(be, g["prompt"], g["completion"])
        be.model.set_adapter("default")
        per.append({"seed": g["seed"], "turn": g["turn"], "completion_tokens": nt, "new": new, "off": off, "init": ini})
    return {"per_completion": per, **logprob_verdict(per, weights, effect_min), "secs": round(time.time() - t0, 1)}


def _health_at(metrics_path, max_steps):
    """grpo_callbacks.grpo_health_verdict (grpo_r2's verdict) on run_fs's metrics with min_steps = max_steps."""
    import grpo_callbacks as C
    met = json.loads(Path(metrics_path).read_text()) if Path(metrics_path).is_file() else {}
    return C.grpo_health_verdict(met, min_steps=max_steps) if met else {"ok": False, "reasons": ["no grpo_metrics.json"]}


def train_body(launch, stage, init_dir, init_sha, rows_img, expect_sha, expect_rows, *, volume=None, run_fs=None, gate_fn=None, tokenizer=None,
               health_fn=None, out_root=None, config=CONFIG, clock=time.time):
    """Refuse (result.json written first) on a bad stage / init adapter / rows; else fs_stage.run_fs on the stage config, then the log-prob gate.
    verdict: REFUSED_*, the run_fs verdict, or PASS when training is healthy and the gate's adapter_effect_ok. run_fs's health verdict needs
    grpo_callbacks.MIN_STEPS (20) steps; a stage with max_steps < 20 is re-judged by the same verdict with min_steps = max_steps."""
    t_fn = clock()
    out = Path(out_root or run_dir(stage, "train")); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": stage, "app": APP_NAME, "boot_s_since_launch": round(t_fn - launch, 1), "rows_img": rows_img}

    def done(v):
        res["verdict"] = v; res["since_launch_s"] = round(clock() - launch, 1)
        (out / "result.json").write_text(json.dumps(res, indent=1))
        if volume is not None: volume.commit()
        return res
    try:
        init_dir, init_sha = resolve_init(stage, init_dir, init_sha)
    except AssertionError as e:
        res["error"] = str(e); return done("REFUSED_init_args")
    res.update(init_adapter=init_dir, init_sha_expected=init_sha)
    res["init_sha"] = check_adapter_sha(init_dir, init_sha)
    if not res["init_sha"]["ok"]:
        return done("REFUSED_init_sha")
    if not Path(rows_img).is_file():
        return done("REFUSED_rows_missing")
    rows = read_rows(rows_img)
    res["rows_sha256"] = sha256_file(rows_img); res["rows"] = len(rows)
    if (res["rows_sha256"], len(rows)) != (expect_sha, int(expect_rows)):
        return done("REFUSED_rows_sha")
    try:
        check_rows(rows); res["max_steps"] = max_steps_for(len(rows))
    except AssertionError as e:
        res["error"] = str(e); return done("REFUSED_rows_format")
    import yaml
    base = yaml.safe_load(Path(config).read_text())
    if tokenizer is not None:
        res["prompt_lengths"] = prompt_lengths(rows, tokenizer, int(base["max_prompt_length"]))
        if not res["prompt_lengths"]["ok"]:
            return done("REFUSED_prompt_too_long")
    cfg_src = out / "armc_stage.yaml"
    res["config"] = {k: v for k, v in write_stage_config(config, cfg_src, stage, len(rows), init_dir).items()
                     if k in ("init_adapter", "max_steps", "save_steps", "output_dir", "max_prompt_length", "learning_rate", "loss_type")}
    if run_fs is None:
        import fs_stage as G
        run_fs = G.run_fs
    tr = run_fs(launch, T_FN - LOGPROB_MIN_LEFT_S, T_FN - 12 - LOGPROB_MIN_LEFT_S, gate_cfg=GATE, data=rows_img, cfg_src=str(cfg_src),
                cfg_dst=str(out / "armc_run.yaml"), out_dir=str(out / "fs"), ckpt=ckpt_root(stage), wrapper=WRAPPER, volume=volume,
                expect_sha=expect_sha, expect_rows=int(expect_rows), init_adapter=init_dir)
    res["train"] = {k: tr.get(k) for k in ("verdict", "rc", "wall_s", "adapter", "health", "metrics_summary", "deadline_stop", "init_adapter_line", "tail")}
    verdict = tr.get("verdict") or "FAILED"
    if verdict == "TRAINED_UNHEALTHY" and res["max_steps"] < MIN_STEPS_HEALTH:
        res["health_stage"] = (health_fn or _health_at)(out / "fs" / "grpo_metrics.json", res["max_steps"])
        if res["health_stage"].get("ok"):
            verdict = "TRAINED_HEALTHY"
    res["train_verdict"] = verdict
    if verdict != "TRAINED_HEALTHY" or not tr.get("adapter"):
        return done(verdict)
    if not str(tr["adapter"]).rstrip("/").endswith(f"checkpoint-{res['max_steps']}"):    # A2: the midpoint checkpoint must never be taken for the final adapter
        res["error"] = f"adapter {tr['adapter']} is not the last-step checkpoint-{res['max_steps']}"
        return done("TRAINED_WRONG_CKPT")
    res["adapter_dir"] = tr["adapter"]
    res["adapter_sha256"] = sha256_file(Path(tr["adapter"]) / "adapter_model.safetensors") if Path(tr["adapter"], "adapter_model.safetensors").is_file() else None
    _write_json(out / "result.json", dict(res, verdict="TRAINED_GATE_PENDING"))
    if volume is not None: volume.commit()
    left = launch + T_FN - 12 - clock()
    if left < LOGPROB_MIN_LEFT_S - 60:
        res["logprob_check"] = {"skipped": f"{left:.0f} s left"}; return done("TRAINED_NO_GATE")
    try:
        res["logprob_check"] = (gate_fn or logprob_gate)(tr["adapter"], init_dir, rows)
    except Exception as e:  # noqa: BLE001 - recorded, never raised: the adapter stays on the volume
        res["logprob_check"] = {"error": repr(e)[:400]}
    return done("PASS" if (res["logprob_check"] or {}).get("adapter_effect_ok") else "FAIL_logprob_gate")


def merge_body(launch, stage, adapter_dir, adapter_sha, volume=None, *, convert=None, merge=None, out_root=None, release_dir=None, dst=None):
    """Convert + merge the stage's trained adapter, as modal_r2_merge.merge_body does for ckpt-50, into merged_s<stage>. verdict DONE iff the
    merge's adapter sha equals the conversion's; result["release_sha256"] is the --expect-merge-sha for the rollout and vscore."""
    out = Path(out_root or run_dir(stage, "merge")); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": stage, "kind": "merge", "adapter_dir": adapter_dir, "base": M.BASE_SNAPSHOT, "dst": dst or merged_dir(stage)}

    def done(v):
        res["verdict"] = v; res["since_launch_s"] = round(time.time() - launch, 1)
        _write_json(out / "result.json", res)
        if volume is not None: volume.commit()
        return res
    if not _under(adapter_dir, ckpt_root(stage)):
        res["error"] = f"adapter must sit under {ckpt_root(stage)}"; return done("REFUSED_adapter_path")
    res["adapter_sha"] = check_adapter_sha(adapter_dir, adapter_sha)
    if not res["adapter_sha"]["ok"]:
        return done("REFUSED_adapter_sha")
    conv = (convert or S.convert_adapter_report)(adapter_dir, release_dir or f"/tmp/armc_s{stage}_release")
    res["adapter_conversion"] = conv
    if not conv.get("ok"):
        return done("STOP_convert_failed")
    try:
        if merge is None:
            sys.path[:0] = S.PATHS
            import merge_adapter as MA
            merge = MA.merge
        rep = merge(M.BASE_SNAPSHOT, conv["dst"], res["dst"], log=lambda m: print(m, flush=True))
        res["merge"] = {k: rep.get(k) for k in ("n_targets", "per_module", "stats", "bytes_copied", "verified", "secs", "scale", "adapter_sha256",
                                                "backend", "reused")}
        res["release_sha256"] = conv["sha256"]
        return done("DONE" if rep.get("adapter_sha256") == conv["sha256"] else "FAIL_adapter_sha")
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:800]; return done("FAIL_merge")


def hfscore_body(launch, stage, adapter_dir, adapter_sha, volume=None, *, run_hf_score=None, score=None, out_root=None):
    """hf_score_stage.run_hf_score on the stage's adapter (hf_ref.json's fixed sequence): hf_score.json {hf_base_lp, hf_lora_lp} in hfscore/."""
    out = Path(out_root or run_dir(stage, "hfscore")); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": stage, "kind": "hfscore", "adapter_dir": adapter_dir}
    if not _under(adapter_dir, ckpt_root(stage)):
        res["verdict"] = "REFUSED_adapter_path"; _write_json(out / "result.json", res); return res
    res["adapter_sha"] = check_adapter_sha(adapter_dir, adapter_sha)
    if not res["adapter_sha"]["ok"]:
        res["verdict"] = "REFUSED_adapter_sha"; _write_json(out / "result.json", res); return res
    if run_hf_score is None:
        sys.path[:0] = MH.PATHS
        import hf_score_stage as H
        run_hf_score = H.run_hf_score
    score = score if score is not None else json.loads(Path(MH.HF_REF_C).read_text())["score"]
    r = run_hf_score(launch, HFSCORE["timeout"], HFSCORE["deadline"], volume, score, str(out), adapter_dir=adapter_dir)
    res.update({k: r.get(k) for k in ("n_cont", "error", "lora_error", "base_error", "skipped", "fingerprint", "since_launch_s")})
    res["verdict"] = "DONE" if not (r.get("error") or r.get("lora_error") or r.get("base_error")) else "FAIL_hfscore"
    _write_json(out / "result.json", res)
    return res


def vscore_body(launch, stage, merge_sha, volume=None, *, run_smoke_merged=None, ref=None, merged_report=None, out_root=None):
    """r2_sample_stage.run_smoke_merged on merged_s<stage> (refused unless MERGE_DONE.json names merge_sha): smoke_result.json score in vscore/."""
    out = Path(out_root or run_dir(stage, "vscore")); out.mkdir(parents=True, exist_ok=True)
    res = {"stage": stage, "kind": "vscore", "merged": merged_dir(stage)}
    mrep = (merged_report or S.merged_dir_report)(merged_dir(stage), merge_sha)
    res["merged_report"] = mrep
    if not SHA_RE.match(merge_sha or "") or not mrep.get("ok"):
        res["verdict"] = "STOP_merged_missing"; _write_json(out / "result.json", res); return res
    if run_smoke_merged is None:
        sys.path[:0] = S.PATHS
        import r2_sample_stage as R
        run_smoke_merged = R.run_smoke_merged
    ref = ref if ref is not None else json.loads(Path(S.HF_REF_C).read_text())
    _write_json(out / "result.json", dict(res, verdict="STARTED"))
    r = run_smoke_merged(launch, VSCORE["timeout"], VSCORE["deadline"], volume, ref["prompts"], ref["ref"], str(out), merged_dir(stage),
                         tokdir=S.TOKDIR, score=ref.get("score"))
    res.update(verdict=r.get("verdict"), n_score=len(((r.get("score") or {}).get("vllm_merged_lp")) or []))
    _write_json(out / "result.json", res)
    return res


def strength_body(stage, *, root=None):
    """compare the stage's vscore/smoke_result.json with hfscore/hf_score.json; strength.json with pass iff STRENGTH_MATCH."""
    vs = Path(root, "vscore") if root else Path(run_dir(stage, "vscore"))
    hs = Path(root, "hfscore") if root else Path(run_dir(stage, "hfscore"))
    out = Path(root, "strength") if root else Path(run_dir(stage, "strength")); out.mkdir(parents=True, exist_ok=True)
    try:
        smoke = json.loads((vs / "smoke_result.json").read_text()); hf = json.loads((hs / "hf_score.json").read_text())
        rep = strength_verdict(smoke, hf)
    except Exception as e:  # noqa: BLE001
        rep = {"verdict": "INCONCLUSIVE", "pass": False, "error": repr(e)[:300]}
    rep["stage"] = stage
    _write_json(out / "strength.json", rep)
    return rep


# ---------------------------------------------------------------- preflights (CPU, report, never raise)
def _try(rep, key, fn):
    try:
        rep[key] = fn()
    except Exception as e:  # noqa: BLE001
        rep[key] = {"ok": False, "error": repr(e)[:500]}
    return rep[key]


def literals_report():
    g = gate_worst_usd()
    rep = {"T_FN": T_FN, "train_worst_usd": round(train_worst_usd(), 4), "CAP_USD": CAP_USD, "gate_worst_usd": {k: round(v, 4) for k, v in g.items()},
           "gate_total_usd": round(sum(g.values()), 4), "GATE_CAP_USD": GATE_CAP_USD, "MAX_STEPS_CAP": MAX_STEPS_CAP, "EFFECT_MIN": EFFECT_MIN, "WEIGHT_REL_MIN": WEIGHT_REL_MIN, "HELDOUT_N": HELDOUT_N,
           "STRENGTH_MATCH": list(CL.STRENGTH_MATCH), "PI1_MERGED": PI1_MERGED, "PI1_MERGE_SHA": PI1_MERGE_SHA}
    rep["ok"] = (train_worst_usd() <= CAP_USD and sum(g.values()) <= GATE_CAP_USD and tuple(CL.STRENGTH_MATCH) == (0.8, 1.2)
                 and VSCORE["deadline"] == VSCORE["timeout"] - 12 and HFSCORE["deadline"] == HFSCORE["timeout"] - 12)
    return rep


def preflight_train_body(stage, rows_img, expect_sha, expect_rows, init_dir, init_sha):
    _train_paths()
    import pivot_modal_lib as P
    rep = P.preflight_report(["numpy", "yaml", "torch", "transformers", "peft", "trl", "datasets", "safetensors", "halo", "fs_offline_grpo", "fs_stage",
                              "fs_common", "grpo_callbacks", "sft_health_gate", "fsw_train_lib", "eval_interp", "adapter_keycheck",
                              "halo.configs.grpo_offline"], extra_paths=[CONFIG, GATE, WRAPPER, "/workspace/scripts/training/grpo/offline.py"])
    rep["literals"] = literals_report()
    _try(rep, "init", lambda: dict(zip(("dir", "sha"), resolve_init(stage, init_dir, init_sha)), ok=True))
    if rep["init"].get("ok"):
        rep["init_sha"] = check_adapter_sha(rep["init"]["dir"], rep["init"]["sha"])

    def rows_check():
        rows = read_rows(rows_img)
        got = (sha256_file(rows_img), len(rows))
        n = check_rows(rows)
        import fsw_train_lib as FL
        import yaml
        tok = FL.load_mini_tokenizer()
        pl = prompt_lengths(rows, tok, int(yaml.safe_load(Path(CONFIG).read_text())["max_prompt_length"]))
        return {"ok": got == (expect_sha, int(expect_rows)) and pl["ok"], "rows": n, "max_steps": max_steps_for(n), "prompt_lengths": pl,
                "heldout": {"n": len(heldout_rows()), "sha256": HELDOUT_SHA, "ok": True}}
    _try(rep, "rows", rows_check)

    def parse():
        import fs_offline_grpo as W
        work = Path(tempfile.mkdtemp(prefix="armc_pf_"))
        c = write_stage_config(CONFIG, work / "stage.yaml", stage, max(rep["rows"].get("rows") or 8, 8), (rep.get("init") or {}).get("dir") or CKPT50)
        (sa, cfg, mc, pa), popped = W.parse_config(str(work / "stage.yaml"))
        ok = (cfg.loss_type == "dapo" and cfg.policy_gradient_formulation == "prob_weighted" and cfg.max_steps == c["max_steps"] and cfg.save_steps == c["save_steps"] == -(-c["max_steps"] // 2)
              and cfg.output_dir == ckpt_root(stage) and mc.lora_r == 16 and popped.get("init_adapter") == c["init_adapter"])
        return {"ok": ok, "max_steps": cfg.max_steps, "output_dir": cfg.output_dir, "max_prompt_length": cfg.max_prompt_length, "popped": popped}
    _try(rep, "config_parse", parse)

    def twin():
        import fs_stage as G
        return G.stage_twin(CONFIG, tempfile.mkdtemp(prefix="armc_twin_"), WRAPPER)
    _try(rep, "stage_twin", twin)
    rep["ok"] = bool(rep["ok"] and rep["literals"]["ok"] and rep["init"].get("ok") and (rep.get("init_sha") or {}).get("ok")
                     and rep["rows"].get("ok") and rep["config_parse"].get("ok") and rep["stage_twin"].get("ok"))
    return rep


def preflight_gate_body(what, stage, adapter_dir, adapter_sha, merge_sha):
    """merge / vscore (vLLM image) and hfscore (halo image) preflights: imports, literals, paths, sha arguments, the fixed score sequence."""
    if what == "hfscore":
        sys.path[:0] = MH.PATHS
    else:
        sys.path[:0] = S.PATHS
    import pivot_modal_lib as P
    mods = {"merge": ["numpy", "torch", "convert_adapter", "merge_adapter", "modal_r2_sample", "compare_lp"],
            "vscore": ["numpy", "transformers", "vllm", "r2_sample_stage", "modal_r2_sample", "compare_lp"],
            "hfscore": ["torch", "transformers", "peft", "run_eval", "hf_score_stage", "compare_lp"]}[what]
    rep = P.preflight_report(mods)
    rep["what"] = what; rep["literals"] = literals_report()
    gates = [rep["ok"], rep["literals"]["ok"]]
    if what in ("merge", "hfscore"):
        rep["adapter_path_ok"] = _under(adapter_dir, ckpt_root(stage))
        rep["adapter_sha"] = check_adapter_sha(adapter_dir, adapter_sha)
        gates += [rep["adapter_path_ok"], rep["adapter_sha"]["ok"]]
    if what == "merge":
        rep["base_files"] = {f: (Path(M.BASE_SNAPSHOT) / f).exists() for f in M.BASE_FILES}
        gates.append(all(rep["base_files"].values()))
        if rep["adapter_sha"]["ok"]:
            import merge_adapter as MA
            conv = S.convert_adapter_report(adapter_dir, f"/tmp/armc_pf_s{stage}_release")
            rep["adapter_conversion"] = conv
            rep["merge_preflight"] = MA.preflight_merge(M.BASE_SNAPSHOT, conv["dst"], tempfile.mkdtemp(prefix="armc_merge_pf_")) if conv["ok"] else {"ok": False}
            gates += [conv["ok"], rep["merge_preflight"].get("ok")]
    if what == "hfscore":
        _try(rep, "score", lambda: MH.score_report(json.loads(Path(MH.HF_REF_C).read_text())["score"]))
        gates.append(rep["score"].get("ok"))
    if what == "vscore":
        import r2_sample_stage as R
        rep["merged"] = S.merged_dir_report(merged_dir(stage), merge_sha)
        rep["vllm_flags"] = P.vllm_cli_has_flags([a for a in R.vllm_merged_cmd(merged_dir(stage), P.VLLM_PORT, enforce_eager=True) if a.startswith("--")])
        _try(rep, "hf_ref", lambda: S.hf_ref_report(json.loads(Path(S.HF_REF_C).read_text())))
        gates += [S.merged_gate(rep["merged"]), rep["vllm_flags"].get("ok"), rep["hf_ref"].get("ok")]
    rep["ok"] = bool(all(gates))
    return rep


# ---------------------------------------------------------------- Modal
modal = S.modal
HAS_MODAL = S.HAS_MODAL
app = volume = None
if HAS_MODAL:
    ENV = {"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "CUDA_DEVICE_MAX_CONNECTIONS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "WANDB_MODE": "disabled", "TMPDIR": "/tmp"}
    IGN = ["**/__pycache__", "**/.ruff_cache", "**/*.pyc"]
    PIVOT_FILES = ("round2/pivot/forced_stop_train/fs_offline_grpo.py", "round2/pivot/forced_stop_train/fs_common.py",
                   "round2/pivot/forced_stop_train/fs_stage.py", "round2/pivot/forced_stop_train/adapter_keycheck.py",
                   "round2/pivot/forced_stop_train/configs/fs_health_gate.yaml", "round2/pivot/modal/pivot_modal_lib.py",
                   "round2/pivot/modal/pivot_tiny_model.py", "round2/pivot/grpo/grpo_callbacks.py", "round2/fullcap/fullcap_lib.py")
    R2_PY = sorted((REPO / "round2" / "pivot" / "grpo_r2").glob("*.py"))

    def _with_r2(img):
        """Every image carries grpo_r2's modules at /code/round2/pivot/grpo_r2: this module imports them at load in every container."""
        for f in R2_PY:
            img = img.add_local_file(str(f), f"/code/round2/pivot/grpo_r2/{f.name}", copy=True)
        return img

    train_image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(ENV)
                   .add_local_dir(str(REPO / "halo"), "/workspace/halo", copy=True, ignore=IGN)
                   .add_local_dir(str(REPO / "scripts"), "/workspace/scripts", copy=True, ignore=IGN)
                   .add_local_dir(str(REPO / "competition"), "/workspace/competition", copy=True, ignore=IGN + ["interp_env/tests"])
                   .add_local_dir(str(REPO / "round2" / "fullswing"), "/workspace/round2/fullswing", copy=True, ignore=IGN))
    for _rel in PIVOT_FILES:
        train_image = train_image.add_local_file(str(REPO / _rel), f"/workspace/{_rel}", copy=True)
    train_image = _with_r2(train_image)
    vllm_image = S._build_image()               # already holds grpo_r2/*.py at /code/round2/pivot/grpo_r2
    hf_image = _with_r2(MH.image)
    volume = S.volume
    app = modal.App(APP_NAME)
    KW = dict(volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)

    @app.function(gpu="H200", timeout=2000, image=train_image, **KW)
    def train(launch: float, stage: int, init_dir: str, init_sha: str, rows_img: str, expect_sha: str, expect_rows: int) -> dict:
        for d in ("checkpoints", "fullswing", "hf/datasets", "tmp"):
            Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
        _train_paths()
        import fsw_train_lib as FL
        return train_body(launch, stage, init_dir, init_sha, rows_img, expect_sha, expect_rows, volume=volume, tokenizer=FL.load_mini_tokenizer())

    @app.function(timeout=300, cpu=4.0, memory=32768, image=vllm_image, **KW)
    def merge(launch: float, stage: int, adapter_dir: str, adapter_sha: str) -> dict:
        return merge_body(launch, stage, adapter_dir, adapter_sha, volume)

    @app.function(timeout=170, gpu="H100", image=hf_image, **KW)
    def hfscore(launch: float, stage: int, adapter_dir: str, adapter_sha: str) -> dict:
        return hfscore_body(launch, stage, adapter_dir, adapter_sha, volume)

    @app.function(timeout=260, gpu="A100-80GB", image=vllm_image, **KW)
    def vscore(launch: float, stage: int, merge_sha: str) -> dict:
        return vscore_body(launch, stage, merge_sha, volume)

    @app.function(timeout=120, cpu=1.0, memory=2048, image=vllm_image, **KW)
    def strength(stage: int) -> dict:
        res = strength_body(stage); volume.commit(); return res

    @app.function(timeout=900, cpu=4.0, memory=32768, image=train_image, **KW)
    def preflight_train(stage: int, rows_img: str, expect_sha: str, expect_rows: int, init_dir: str, init_sha: str) -> dict:
        return preflight_train_body(stage, rows_img, expect_sha, expect_rows, init_dir, init_sha)

    @app.function(timeout=420, cpu=4.0, memory=32768, image=vllm_image, **KW)
    def preflight_vllm(what: str, stage: int, adapter_dir: str, adapter_sha: str, merge_sha: str) -> dict:
        return preflight_gate_body(what, stage, adapter_dir, adapter_sha, merge_sha)

    @app.function(timeout=420, cpu=2.0, memory=8192, image=hf_image, **KW)
    def preflight_hf(stage: int, adapter_dir: str, adapter_sha: str) -> dict:
        return preflight_gate_body("hfscore", stage, adapter_dir, adapter_sha, "")

    def _print_pf(rep):
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
        print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def preflight_main(what: str, stage: int, rows: str = "", expect_sha: str = "", expect_rows: int = 0, init_dir: str = "", init_sha: str = "",
                       adapter_dir: str = "", adapter_sha: str = "", merge_sha: str = ""):
        assert what in ("train", "merge", "hfscore", "vscore"), "what must be train|merge|hfscore|vscore"
        if what == "train":
            rel, _, _ = check_local_rows(rows, expect_sha, expect_rows)
            _print_pf(preflight_train.remote(stage, f"/workspace/{rel}", expect_sha, int(expect_rows), init_dir, init_sha))
        elif what == "hfscore":
            _print_pf(preflight_hf.remote(stage, adapter_dir, adapter_sha))
        else:
            _print_pf(preflight_vllm.remote(what, stage, adapter_dir, adapter_sha, merge_sha))

    @app.local_entrypoint()
    def main(what: str, stage: int, rows: str = "", expect_sha: str = "", expect_rows: int = 0, init_dir: str = "", init_sha: str = "",
             adapter_dir: str = "", adapter_sha: str = "", merge_sha: str = ""):
        """Spawns (never .remote()) one of train | merge | hfscore | vscore | strength for a stage."""
        assert literals_report()["ok"], "literal caps broken"
        launch = time.time()
        if what == "train":
            resolve_init(stage, init_dir, init_sha)
            rel, sha, n = check_local_rows(rows, expect_sha, expect_rows)
            check_rows(read_rows(rows)); max_steps_for(n)
            call = train.spawn(launch, stage, init_dir, init_sha, f"/workspace/{rel}", sha, n)
        elif what == "merge":
            call = merge.spawn(launch, stage, adapter_dir, adapter_sha)
        elif what == "hfscore":
            call = hfscore.spawn(launch, stage, adapter_dir, adapter_sha)
        elif what == "vscore":
            assert SHA_RE.match(merge_sha), "--merge-sha: the merge's release_sha256"
            call = vscore.spawn(launch, stage, merge_sha)
        elif what == "strength":
            call = strength.spawn(stage)
        else:
            raise SystemExit("what must be train|merge|hfscore|vscore|strength")
        print(f"[armc] spawned {what} stage={stage} launch={int(launch)} call_id {call.object_id}", flush=True)

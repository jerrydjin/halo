"""Round-2 GRPO sampler on Modal (app `pivot-r2-sample`): kinds `smoke` (A100-80GB), `sample` (H200) and `a2sample` (H200; arm A2,
grpo_a2/PREREG_GRPO_A2.md: max_tokens 4096 within vLLM's 8192 context, seeds grpo_a2/out/a2_seeds.json, a partial result.json and a volume commit
every CHECKPOINT_EVERY_S) and `a2sample2` (a2sample on grpo_a2/out/a2_seeds2.json, pool items 600-1199, into its own out dir; PREREG_GRPO_A2.md
amendment 2), Inkling-2-Mini + ckpt50 LoRA on vLLM.
House rules as modal_pivot_vllm.py: hard-coded decorator timeouts (test_r2_sample.py pins them to KINDS), retries=0, max_containers=1, spawn only for
GPU functions, the CPU `preflight` uses the same image and volume spec minus the GPU and must pass first; local entrypoints read PIVOT_DEADLINE_S /
PIVOT_LAUNCH_TS. Importable without modal (app = None). Outputs: /mnt/halo/pivot/r2_<kind>/. vLLM serves the ckpt50 adapter renamed to the
release's module names (convert_adapter.py, into ADAPTER_RELEASE_C) before the server starts; a failed conversion stops the run (STOP_convert_failed).
MERGED_MODE (default on; PIVOT_R2_MERGED=0 turns it off): vLLM serves MERGED_C, the weights modal_r2_merge.py merged with the converted adapter, as
"ckpt50" with no LoRA code path; the run stops (STOP_merged_missing) before vLLM starts unless MERGED_C/MERGE_DONE.json names the adapter's sha256."""
import json, os, sys, time
from pathlib import Path

try:
    import modal
    HAS_MODAL = True
except ImportError:
    modal = None
    HAS_MODAL = False

HERE = Path(__file__).resolve().parent                                   # repo round2/pivot/grpo_r2
PIVOT = HERE.parent                                                      # repo round2/pivot
CODE_ROOT = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))   # interp/, hcr/, ladder/, round2/ and the staging tok
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
SAMPLE_T = 2700
SAMPLE_K = 4
A2_T, A2_MAX_TOKENS, A2_MAX_MODEL_LEN, CHECKPOINT_EVERY_S = 2200, 4096, 8192, 60
SEEDS_LOCAL, SEEDS_C = HERE / "out" / "r2_seeds.json", "/code/r2_seeds.json"
SEEDS_A2_LOCAL, SEEDS_A2_C = PIVOT / "grpo_a2" / "out" / "a2_seeds.json", "/code/a2_seeds.json"
SEEDS_A2S2_LOCAL, SEEDS_A2S2_C = PIVOT / "grpo_a2" / "out" / "a2_seeds2.json", "/code/a2_seeds2.json"
_A2 = {"timeout": A2_T, "deadline": A2_T - 12, "gpu": "H200", "k": SAMPLE_K, "max_tokens": A2_MAX_TOKENS, "max_model_len": A2_MAX_MODEL_LEN,
       "checkpoint_every_s": CHECKPOINT_EVERY_S}
KINDS = {"smoke": {"timeout": 330, "deadline": 318, "gpu": "A100-80GB"},
         "sample": {"timeout": SAMPLE_T, "deadline": SAMPLE_T - 12, "gpu": "H200", "k": SAMPLE_K},
         "a2sample": {**_A2, "seeds": SEEDS_A2_C},
         "a2sample2": {**_A2, "seeds": SEEDS_A2S2_C}}
A2_KINDS = ("a2sample", "a2sample2")
SAMPLE_KINDS = ("sample",) + A2_KINDS
HF_REF_LOCAL, HF_REF_C = HERE / "out" / "hf_ref.json", "/code/hf_ref.json"
TOKDIR = "/code/round2/pivot/tok"
PATHS = ["/code/interp", "/code/ladder", "/code/round2", "/code/round2/pivot", "/code/round2/pivot/modal", "/code/round2/pivot/grpo_r2", "/code/hcr",
         "/code/scripts"]
ADAPTER_C = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
ADAPTER_RELEASE_C = "/tmp/ckpt50_release"                                # ADAPTER_C renamed to the release names vLLM validates against
MERGED_C = "/mnt/halo/pivot/r2_merged/ckpt50"                           # modal_r2_merge.py's output: the release with ckpt50 merged in
MERGED_MODE = os.environ.get("PIVOT_R2_MERGED", "1") != "0"
OUT_ROOT = "/mnt/halo/pivot"
RESULT_FILE = {"smoke": "smoke_result.json", "sample": "result.json", "a2sample": "result.json", "a2sample2": "result.json"}
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MIN_SCORE_CONT = 128                                                     # the shortest continuation the smoke's scoring accepts
SYMLINK_PY = ("set -e; P=$(head -1 $(which vllm) | sed -e 's/^#!//' -e 's/ .*//'); "
              "case \"$P\" in ''|/usr/bin/env*) P=$(ls /opt/uv/python/*/bin/python3 2>/dev/null | head -1);; esac; "
              "[ -x \"$P\" ] || P=$(find /opt/uv/python -name 'python3.*' -path '*/bin/*' -type f 2>/dev/null | head -1); "
              "echo vllm-interpreter=$P; test -x \"$P\"; ln -sf \"$P\" /usr/local/bin/python; ln -sf \"$P\" /usr/local/bin/python3; "
              "python --version; python -c \"import importlib.util as u; assert u.find_spec('vllm') and u.find_spec('transformers') and u.find_spec('numpy')\"")
volume = None
app = None


def _build_image():
    img = (modal.Image.from_registry(VLLM_IMAGE).run_commands(SYMLINK_PY).entrypoint([])
           .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "TOKENIZERS_PARALLELISM": "false", "VLLM_LOGGING_LEVEL": "INFO"})
           .add_local_dir(str(CODE_ROOT / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
           .add_local_dir(str(CODE_ROOT / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
           .add_local_dir(str(CODE_ROOT / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
           .add_local_file(str(CODE_ROOT / "round2" / "r2_second_pass.py"), "/code/round2/r2_second_pass.py", copy=True)
           .add_local_dir(str(CODE_ROOT / "round2" / "pivot" / "tok"), TOKDIR, copy=True)
           .add_local_file(str(PIVOT / "deps" / "interp_splits.py"), "/code/scripts/interp_splits.py", copy=True)
           .add_local_file(str(PIVOT / "deps" / "items.json"), "/code/ladder/items.json", copy=True)
           .add_local_file(str(PIVOT / "pivot_seeds.json"), "/code/round2/pivot/pivot_seeds.json", copy=True))
    for src, dst in ([(f, "/code/round2/pivot") for f in sorted(PIVOT.glob("*.py"))] + [(f, "/code/round2/pivot/modal") for f in sorted((PIVOT / "modal").glob("*.py"))]
                     + [(f, "/code/round2/pivot/grpo_r2") for f in sorted(HERE.glob("*.py"))]):
        img = img.add_local_file(str(src), f"{dst}/{src.name}", copy=True)
    if SEEDS_LOCAL.is_file(): img = img.add_local_file(str(SEEDS_LOCAL), SEEDS_C, copy=True)
    if SEEDS_A2_LOCAL.is_file(): img = img.add_local_file(str(SEEDS_A2_LOCAL), SEEDS_A2_C, copy=True)
    if SEEDS_A2S2_LOCAL.is_file(): img = img.add_local_file(str(SEEDS_A2S2_LOCAL), SEEDS_A2S2_C, copy=True)
    if HF_REF_LOCAL.is_file(): img = img.add_local_file(str(HF_REF_LOCAL), HF_REF_C, copy=True)
    return img


def convert_adapter_report(src=None, dst=None):
    """convert_adapter.convert(src or ADAPTER_C, dst or ADAPTER_RELEASE_C)'s report plus ok=True, or {"ok": False, "error"}; never raises."""
    import convert_adapter as CA
    src, dst = src or ADAPTER_C, dst or ADAPTER_RELEASE_C
    try:
        return {"ok": True, **CA.convert(src, dst)}
    except Exception as e:
        return {"ok": False, "src": src, "dst": dst, "error": repr(e)[:600]}


def merged_dir_report(path=MERGED_C, adapter_sha256=None):
    """The merged directory's contract: state "done" (MERGE_DONE.json present, verified, its adapter sha256 equal to `adapter_sha256` and the
    shard and config.json on disk), "pending" (no marker yet), "mismatch" (marker for another adapter) or "error". ok only when done. Never raises."""
    import merge_adapter as MA
    p = Path(path); mk = p / MA.MARKER; rep = {"path": str(path), "adapter_sha256_expected": adapter_sha256}
    if not mk.is_file():
        rep.update(state="pending", ok=False, reason=f"{mk} absent: run modal_r2_merge.py first"); return rep
    try:
        d = json.loads(mk.read_text())
    except Exception as e:
        rep.update(state="error", ok=False, reason=f"{MA.MARKER} unreadable: {e!r}"[:300]); return rep
    rep.update(adapter_sha256=d.get("adapter_sha256"), n_targets=d.get("n_targets"), scale=d.get("scale"), verified=bool((d.get("verified") or {}).get("ok")),
               frac_changed=((d.get("stats") or {}).get("aggregate") or {}).get("frac_changed"))
    files = {f: (p / f).is_file() for f in ("config.json", d.get("shard") or MA.SHARD)}
    rep["files"] = files
    if adapter_sha256 is not None and d.get("adapter_sha256") != adapter_sha256:
        rep.update(state="mismatch", ok=False, reason="MERGE_DONE.json was written for another adapter: re-run modal_r2_merge.py"); return rep
    ok = bool(adapter_sha256 and rep["verified"] and all(files.values()) and d.get("n_targets") == MA.N_TARGETS)
    rep.update(state="done" if ok else "error", ok=ok, **({} if ok else {"reason": "marker incomplete (no adapter sha to match, unverified, a file "
                                                                                  f"missing or n_targets != {MA.N_TARGETS})"}))
    return rep


def merged_gate(rep):
    """Preflight gate on merged_dir_report: a done merge passes, and so does a pending one (the merge may not have run yet; the smoke and sample
    bodies refuse to start without it). A mismatch or an error fails."""
    return rep.get("state") in ("done", "pending")


def sample_run_kwargs(kind):
    """run_sample's per-kind arguments: kind `sample` passes none (its defaults: max_tokens 2048, no fit check, no checkpoint writer)."""
    cfg = KINDS[kind]
    if kind == "sample": return {}
    assert served_max_model_len() == cfg["max_model_len"], f"vLLM --max-model-len {served_max_model_len()} != {cfg['max_model_len']} for kind {kind}"
    return {"kind": kind, "max_tokens": cfg["max_tokens"], "max_model_len": cfg["max_model_len"], "checkpoint_every_s": cfg["checkpoint_every_s"]}


def seeds_path(kind):
    return KINDS[kind].get("seeds", SEEDS_C)


def out_dir(kind):
    """The kind's volume directory; each kind writes only its own (a2sample2 never into r2_a2sample)."""
    return f"{OUT_ROOT}/r2_{kind}"


def served_max_model_len():
    """--max-model-len of the vLLM command this module launches (merged or LoRA)."""
    import r2_sample_stage as R
    return R.vllm_max_model_len(R.vllm_merged_cmd(MERGED_C) if MERGED_MODE else R.vllm_lora_cmd())


def _body(kind, launch):
    sys.path[:0] = PATHS
    import r2_sample_stage as R
    cfg, out = KINDS[kind], out_dir(kind)
    conv = convert_adapter_report()                                       # CPU, seconds; before anything can start vLLM
    if not conv["ok"]:
        res = {"kind": kind, "verdict": "STOP_convert_failed", "adapter_conversion": conv, "since_launch_s": round(time.time() - launch, 1)}
        Path(out).mkdir(parents=True, exist_ok=True); R._write_json(Path(out) / RESULT_FILE[kind], res)
        volume.commit()
        return res
    merged_path = None
    if MERGED_MODE:
        mrep = merged_dir_report(MERGED_C, conv.get("sha256"))
        if not mrep["ok"]:
            res = {"kind": kind, "verdict": "STOP_merged_missing", "merged": mrep, "adapter_conversion": conv, "since_launch_s": round(time.time() - launch, 1)}
            Path(out).mkdir(parents=True, exist_ok=True); R._write_json(Path(out) / RESULT_FILE[kind], res)
            volume.commit()
            return res
        merged_path = MERGED_C
    if kind == "smoke":
        ref = json.loads(Path(HF_REF_C).read_text())
        res = R.run_smoke(launch, cfg["timeout"], cfg["deadline"], volume, ref["prompts"], ref["ref"], out, tokdir=TOKDIR, score=ref.get("score"),
                          lora_path=ADAPTER_RELEASE_C, adapter_conversion=conv, merged_path=merged_path)
        keys = ("kind", "mode", "verdict", "ok", "checks", "server_ready_since_launch", "requests", "skipped", "throughput", "since_launch_s")
    else:
        items = R.build_seed_items(R.read_seeds(seeds_path(kind)))
        res = R.run_sample(launch, cfg["timeout"], cfg["deadline"], volume, items, cfg["k"], out, tokdir=TOKDIR,
                           lora_path=ADAPTER_RELEASE_C, adapter_conversion=conv, merged_path=merged_path, **sample_run_kwargs(kind))
        keys = ("kind", "verdict", "n_items", "k", "requests", "errors", "finished", "complete_items", "mean_n_tokens", "throughput",
                "deadline_hit", "server_ready_since_launch", "per_stratum", "sampling_params", "since_launch_s")
        keys += () if kind == "sample" else ("context_fit", "checkpoint_writes")
    volume.commit()
    return {k: res.get(k) for k in keys + ("adapter_conversion",)}


def lora_support_report(hf_home="/mnt/halo/hf", repo="thinkingmachines/Inkling-2-Mini", rev=MODEL_REV):
    """Offline: the release's architecture from the cached config at `rev`, and whether vLLM's registered class for it supports LoRA. Never raises."""
    rep = {"supported": None}
    cfg_path = Path(hf_home) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text()); archs = cfg.get("architectures") or []
        rep.update(config=str(cfg_path), architectures=archs, model_type=cfg.get("model_type"))
    except Exception as e:
        rep.update(error="config: " + repr(e)[:200]); return rep
    try:
        from vllm.model_executor.models import ModelRegistry
        supported = set(ModelRegistry.get_supported_archs())
        rep["registered"] = {a: a in supported for a in archs}
        arch = next((a for a in archs if a in supported), None); rep["arch"] = arch
        if arch is None: rep["error"] = "no architecture of the release is registered in vLLM"; return rep
    except Exception as e:
        rep["error"] = "registry: " + repr(e)[:200]; return rep
    try:
        from vllm.model_executor.models.interfaces import supports_lora
        cls = ModelRegistry._try_load_model_cls(arch)
        if cls is not None:
            rep.update(cls=f"{cls.__module__}.{cls.__qualname__}", supported=bool(supports_lora(cls)), how="ModelRegistry._try_load_model_cls + interfaces.supports_lora")
            return rep
        rep["load_cls"] = "None"
    except Exception as e:
        rep["load_cls_error"] = repr(e)[:200]
    try:   # CPU boxes may not import model modules (vllm._C needs libcuda): read the class definition from the registry's module map
        import importlib.util, re
        from vllm.model_executor.models.registry import _VLLM_MODELS
        mod, clsname = _VLLM_MODELS[arch]
        src = Path(importlib.util.find_spec("vllm.model_executor.models").submodule_search_locations[0], f"{mod}.py").read_text()
        m = re.search(r"^class\s+" + re.escape(clsname) + r"\s*\(([^)]*)\)", src, re.M | re.S)
        rep.update(cls=f"vllm.model_executor.models.{mod}.{clsname}", how="static: class bases in the registry module source",
                   supported=bool(m and "SupportsLoRA" in m.group(1)), bases=(m.group(1).split() if m else None))
    except Exception as e:
        rep["static_error"] = repr(e)[:200]
    return rep


def adapter_report(path=ADAPTER_C):
    """Adapter files, adapter_config (r == 16, target_modules) and the key form of its weights (safetensors header only)."""
    p = Path(path); rep = {"path": path, "files": sorted(x.name for x in p.iterdir()) if p.is_dir() else None}
    try:
        cfg = json.loads((p / "adapter_config.json").read_text())
        rep.update(r=cfg.get("r"), lora_alpha=cfg.get("lora_alpha"), target_modules=cfg.get("target_modules"), base=cfg.get("base_model_name_or_path"))
    except Exception as e:
        rep["config_error"] = repr(e)[:200]
    try:
        with open(p / "adapter_model.safetensors", "rb") as f:
            n = int.from_bytes(f.read(8), "little"); keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
        rep["n_keys"] = len(keys); rep["key_sample"] = sorted(keys)[:3]
        # vLLM reads the release's names (llm.layers.N.attn.wq_du); a Halo save keys the live tree (language_model...self_attn...linear)
        rep["key_form"] = "live_tree" if any("self_attn" in k for k in keys) else ("engine" if any(".attn." in k for k in keys) else "unknown")
    except Exception as e:
        rep["weights_error"] = repr(e)[:200]
    rep["ok"] = bool(rep.get("files") and "adapter_config.json" in rep["files"] and "adapter_model.safetensors" in rep["files"]
                     and rep.get("r") == 16 and rep.get("target_modules"))
    return rep


def lora_gate(lora_rep):
    """Report-only: fails only on an explicit `supported is False`. None (class not loadable on CPU, source not found) passes; the smoke's
    lora_logprobs_differ check is the functional test, since a vLLM that registers LoRA support can still load an adapter and ignore it."""
    return lora_rep.get("supported") is not False


def hf_ref_report(ref):
    """smoke reference: 3 prompts matching `ref` ids, and a score sequence of n_score_cont_ids >= MIN_SCORE_CONT continuation ids after a non-empty
    prompt. Also reports which base log-probs the merged check will compare against (r2_sample_stage.merged_reference); a skip is not a failure."""
    import r2_sample_stage as R
    sc = ref.get("score") or {}
    rep = {"n_prompts": len(ref["prompts"]), "n_score_prompt_ids": len(sc.get("prompt_ids") or []), "n_score_cont_ids": len(sc.get("cont_ids") or [])}
    mr = R.merged_reference(sc)
    rep["merged_reference"] = {"source": mr["ref_base_source"], "n": len(mr["ref_base_lp"]) if mr["ref_base_lp"] is not None else None,
                               "skip_reason": mr["ref_skip_reason"]}
    rep["ok"] = (len(ref["prompts"]) == 3 and {p["id"] for p in ref["prompts"]} == set(ref["ref"])
                 and rep["n_score_prompt_ids"] > 0 and rep["n_score_cont_ids"] >= MIN_SCORE_CONT
                 and rep["merged_reference"]["n"] in (None, rep["n_score_cont_ids"]))
    return rep


def _preflight_body(kind, dl):
    sys.path[:0] = PATHS
    import convert_adapter as CA, pivot_modal_lib as L, r2_sample_stage as R, time as _t
    rep = L.preflight_report(["numpy", "transformers", "tokenizers", "vllm", "pivot_items", "pivot_sample", "pivot_modal_lib", "r2_sample_stage",
                              "convert_adapter", "merge_adapter"],
                             extra_paths=[TOKDIR + "/tokenizer.json", TOKDIR + "/chat_template.jinja", "/code/ladder/items.json"])
    rep["args"] = {"kind": kind, "dl": dl, "table_dl": KINDS[kind]["deadline"], "match": dl == KINDS[kind]["deadline"]}
    try:
        import vllm; rep["vllm_version"] = getattr(vllm, "__version__", "?")
    except Exception as e:
        rep["vllm_version"] = "FAIL " + repr(e)[:120]
    rep["merged_mode"] = MERGED_MODE
    cmd = R.vllm_merged_cmd(MERGED_C, L.VLLM_PORT, enforce_eager=True) if MERGED_MODE else R.vllm_lora_cmd(enforce_eager=True)
    rep["vllm_flags"] = L.vllm_cli_has_flags([a for a in cmd if a.startswith("--")])
    rep["lora_supported"] = lora_support_report()
    rep["adapter"] = adapter_report()
    rep["adapter_conversion"] = convert_adapter_report()
    rep["vllm_name_check"] = (CA.vllm_name_check(ADAPTER_RELEASE_C, original_dir=ADAPTER_C, arch=rep["lora_supported"].get("arch"))
                              if rep["adapter_conversion"]["ok"] else {"ok": False, "error": "adapter conversion failed: nothing to check"})
    gates = [rep["ok"], rep["args"]["match"], rep["vllm_flags"].get("ok"), rep["adapter"]["ok"], rep["adapter_conversion"]["ok"]]
    if MERGED_MODE:                                                       # no LoRA code path: LoRA support and vLLM's name check are report-only
        rep["merged"] = merged_dir_report(MERGED_C, rep["adapter_conversion"].get("sha256"))
        gates.append(merged_gate(rep["merged"]))
    else:
        gates += [lora_gate(rep["lora_supported"]), rep["vllm_name_check"]["ok"]]
    if kind in SAMPLE_KINDS:
        try:
            seeds = R.read_seeds(seeds_path(kind)); first = R.build_seed_items(seeds[:1])[0]
            rep["seeds"] = {"ok": len(seeds) > 0, "path": seeds_path(kind), "n_items": len(seeds), "sha_ok": True, "strata": R._count(s["stratum"] for s in seeds),
                            "first_id": first["id"]}
        except Exception as e:
            rep["seeds"] = {"ok": False, "path": seeds_path(kind), "error": repr(e)[:300]}
        gates.append(rep["seeds"]["ok"])
        kw = {}
        if kind in A2_KINDS:
            try:
                kw = sample_run_kwargs(kind); import pivot_sample as ps
                rend = ps.Renderer(TOKDIR)
                rep["context_fit"] = R.fit_report([len(rend.ids(it["prompt"])) for it in R.build_seed_items(R.read_seeds(seeds_path(kind)))],
                                                  kw["max_tokens"], kw["max_model_len"])
            except Exception as e:
                rep["context_fit"] = {"ok": False, "error": repr(e)[:300]}
            gates.append(rep["context_fit"]["ok"])
        t0 = _t.time(); rep["stage_twin"] = R.stage_twin_sample(TOKDIR, 18782, merged=MERGED_MODE, **kw); rep["stage_twin"]["secs"] = round(_t.time() - t0, 1)
    else:
        try:
            rep["hf_ref"] = hf_ref_report(json.loads(Path(HF_REF_C).read_text()))
        except Exception as e:
            rep["hf_ref"] = {"ok": False, "error": repr(e)[:300]}
        gates.append(rep["hf_ref"]["ok"])
        t0 = _t.time(); rep["stage_twin"] = R.stage_twin_smoke(TOKDIR, 18781, merged=MERGED_MODE); rep["stage_twin"]["secs"] = round(_t.time() - t0, 1)
    gates.append(rep["stage_twin"].get("ok"))
    rep["ok"] = bool(all(gates))
    return rep


if HAS_MODAL:
    image = _build_image()
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    app = modal.App("pivot-r2-sample")
    KW = dict(volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10, image=image)

    @app.function(timeout=330, gpu="A100-80GB", **KW)
    def remote_smoke(launch: float) -> dict:
        return _body("smoke", launch)

    @app.function(timeout=2700, gpu="H200", **KW)
    def remote_sample(launch: float) -> dict:
        return _body("sample", launch)

    @app.function(timeout=2200, gpu="H200", **KW)
    def remote_a2sample(launch: float) -> dict:
        return _body("a2sample", launch)

    @app.function(timeout=2200, gpu="H200", **KW)
    def remote_a2sample2(launch: float) -> dict:
        return _body("a2sample2", launch)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW)
    def preflight(kind: str, dl: int) -> dict:
        return _preflight_body(kind, dl)

    @app.local_entrypoint()
    def preflight_main(kind: str):
        assert kind in KINDS, "kind must be smoke|sample|a2sample|a2sample2"
        dl = float(os.environ.get("PIVOT_DEADLINE_S", KINDS[kind]["deadline"]))      # the launcher's value; the body checks it against KINDS
        rep = preflight.remote(kind, dl)
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
        print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def main(kind: str):
        assert kind in KINDS, "kind must be smoke|sample|a2sample|a2sample2"
        assert float(os.environ["PIVOT_DEADLINE_S"]) == KINDS[kind]["deadline"], "launcher deadline != hard-coded deadline"
        launch = float(os.environ["PIVOT_LAUNCH_TS"])
        call = {"smoke": remote_smoke, "sample": remote_sample, "a2sample": remote_a2sample,
                "a2sample2": remote_a2sample2}[kind].spawn(launch)      # spawn, never .remote()
        print(f"[pivot] spawned r2 kind={kind} call_id {call.object_id}", flush=True)

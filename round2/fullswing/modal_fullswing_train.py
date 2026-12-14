"""Modal app `interp-fullswing-train`: FULL swing arm (a), Halo SFT (this repo's halo/ + scripts/training/sft.py through fsw_sft.py) continued
from ckpt-50 on the scripted-expert rows (round2/fullswing/data/sft_rows.jsonl), one H200. WRITTEN, NOT LAUNCHED by its author.
Spend: train timeout T_FN = 1,950 s, worst case (1950 + 100) x $0.001414 = $2.90 <= $3.00 cap (prereg section 6); the training child is
SIGTERMed 90 s before the timeout so result.json is written; a health-gate abort writes result.json, commits, then `modal app stop`s.
    modal run round2/fullswing/modal_fullswing_train.py::preflight_main          (CPU, exact image/volume/KW0, no GPU)
    modal run round2/fullswing/modal_fullswing_train.py::main --expect-sha <sha> --expect-rows <n>    (spawns the GPU train)"""
import json, sys, tempfile, time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), "/workspace/round2/fullswing"]

T_FN = 1950
RATE = 0.001414
CAP_USD = 3.00
INIT = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
INIT_SHA = "11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598"
INIT_MODE = "peft_model"      # fsw_sft.py init-adapter mode; the preflight's tiny run proves this mode on Halo's real trainer (load_state = fallback)
EXPECT_SHA = "863b9a324fdf5ec70bbcfe73f894cc9c5c27492cf9ee9242c20d5354095171d7"   # round2/fullswing/data/sft_rows.jsonl (build_sft_data.py, n=240)
EXPECT_ROWS = 1031
CONFIG = "/workspace/round2/fullswing/configs/fullswing-sft-from-ckpt50.yaml"
DATA_SRC = "/workspace/round2/fullswing/data/sft_rows.jsonl"
DATA_DST = "/workspace/fsw_data/sft_rows.jsonl"
LEAK_REPORT = "/workspace/round2/fullswing/data/leak_report.json"
GATE = "/workspace/round2/fullswing/configs/fullswing_health_gate.yaml"   # amendment 2 (was competition/configs/sft_health_gate.yaml)
CKPT_ROOT = "/mnt/halo/checkpoints/interp-fullswing-sft-lora"
RUN_ROOT = "/mnt/halo/fullswing"
HF_HOME = "/mnt/halo/hf"
LIT = dict(T_FN=T_FN, INIT=INIT, INIT_SHA=INIT_SHA, INIT_MODE=INIT_MODE, EXPECT_SHA=EXPECT_SHA, EXPECT_ROWS=EXPECT_ROWS, CONFIG=CONFIG,
           DATA_SRC=DATA_SRC, DATA_DST=DATA_DST, GATE=GATE, CKPT_ROOT=CKPT_ROOT, RUN_ROOT=RUN_ROOT)

ENV = {"HF_HOME": HF_HOME, "HF_HUB_CACHE": "/mnt/halo/hf/hub", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HF_HUB_OFFLINE": "1",
       "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
       "CUDA_DEVICE_MAX_CONNECTIONS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "WANDB_MODE": "disabled", "TMPDIR": "/tmp"}
IGN = ["**/__pycache__", "**/.ruff_cache", "**/*.pyc"]
PIVOT_FILES = {"round2/pivot/forced_stop_train/fs_offline_grpo.py", "round2/pivot/forced_stop_train/fs_common.py",
               "round2/pivot/forced_stop_train/adapter_keycheck.py", "round2/pivot/modal/pivot_modal_lib.py", "round2/pivot/modal/pivot_tiny_model.py",
               "round2/fullcap/fullcap_lib.py"}
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env(ENV)
         .add_local_dir(str(REPO / "halo"), "/workspace/halo", copy=True, ignore=IGN)
         .add_local_dir(str(REPO / "scripts"), "/workspace/scripts", copy=True, ignore=IGN)
         .add_local_dir(str(REPO / "competition"), "/workspace/competition", copy=True, ignore=IGN + ["interp_env/tests"])
         .add_local_dir(str(REPO / "round2" / "fullswing"), "/workspace/round2/fullswing", copy=True, ignore=IGN))
for _rel in sorted(PIVOT_FILES):
    image = image.add_local_file(str(REPO / _rel), f"/workspace/{_rel}", copy=True)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("interp-fullswing-train")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # the CPU preflight uses exactly this


def _lib():
    sys.path[:0] = ["/workspace/round2/fullswing", "/workspace", "/workspace/competition/interp_env", "/workspace/competition/repro",
                    "/workspace/round2/pivot/forced_stop_train", "/workspace/round2/pivot/modal", "/workspace/round2/fullcap"]
    import fsw_train_lib as L
    return L


@app.function(gpu="H200", timeout=1950, **KW0)
def train(launch: float, expect_sha: str, expect_rows: int) -> dict:
    t_start = time.time()
    for d in ("checkpoints", "fullswing", "hf/datasets"):
        Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
    L = _lib()
    return L.train_body(launch, expect_sha, expect_rows, lit=LIT, volume=volume, t_start=t_start)


def _try(rep, key, fn):
    try:
        rep[key] = fn()
    except Exception as e:  # noqa: BLE001 - the preflight reports every failure instead of stopping at the first
        rep[key] = {"ok": False, "error": repr(e)[:500]}
    return rep[key]


def preflight_body() -> dict:
    """Runs IN the container on CPU. Reports, never raises."""
    L = _lib()
    import pivot_modal_lib as P
    rep = P.preflight_report(["numpy", "yaml", "torch", "transformers", "peft", "trl", "datasets", "safetensors", "halo", "fsw_sft", "fsw_train_lib",
                              "fs_offline_grpo", "adapter_keycheck", "sft_health_gate", "train_with_gate", "fullcap_lib", "pivot_tiny_model",
                              "halo.trainers.sft", "halo.data.pipeline.text_rows"],
                             extra_paths=[CONFIG, DATA_SRC, LEAK_REPORT, GATE, "/workspace/scripts/training/sft.py", "/workspace/round2/fullswing/fsw_sft.py",
                                          "/workspace/round2/fullswing/tiny_sft_body.py"])
    try:
        import halo
        rep["halo_file"] = halo.__file__; rep["halo_from_repo"] = halo.__file__.startswith("/workspace/halo/")
    except Exception as e:  # noqa: BLE001
        rep["halo_file"] = repr(e)[:200]; rep["halo_from_repo"] = False
    rep["init_sha"] = {"path": INIT, "sha256": L.sha256_file(Path(INIT) / "adapter_model.safetensors") if Path(INIT, "adapter_model.safetensors").is_file() else None}
    rep["init_sha"]["ok"] = rep["init_sha"]["sha256"] == INIT_SHA
    rep["data"] = L.stage_data(DATA_SRC, DATA_DST, EXPECT_SHA, EXPECT_ROWS)
    rep["leak_report"] = L.leak_report_ok(LEAK_REPORT)

    def parse():
        import fsw_sft
        (sa, cfg, mc, pa), popped = fsw_sft.parse_config(CONFIG)
        got = {"lora_r": mc.lora_r, "lora_alpha": mc.lora_alpha, "lora_target_modules": mc.lora_target_modules, "lr": cfg.learning_rate,
               "max_steps": cfg.max_steps, "num_train_epochs": cfg.num_train_epochs, "warmup_steps": cfg.warmup_steps, "save_steps": cfg.save_steps,
               "save_strategy": str(cfg.save_strategy), "eval_strategy": str(cfg.eval_strategy), "packing": cfg.packing, "max_length": cfg.max_length,
               "accum": cfg.gradient_accumulation_steps, "batch": cfg.per_device_train_batch_size, "seed": cfg.seed, "output_dir": cfg.output_dir,
               "dataset": sa.dataset, "train_on_completions_only": sa.train_on_completions_only,
               "train_on_last_assistant_only": sa.train_on_last_assistant_only, "reasoning_effort_field": sa.reasoning_effort_field, "popped": popped}
        ok = (mc.lora_r, mc.lora_alpha, cfg.max_steps, cfg.gradient_accumulation_steps, cfg.output_dir) == (16, 32, 23, 16, CKPT_ROOT)
        return dict(got, ok=ok)
    _try(rep, "config_parse", parse)

    def keycheck():
        import adapter_keycheck as K
        ck = K.check(INIT, "thinkingmachines/Inkling-2-Mini", revision=L.MODEL_REV)
        import yaml
        want = yaml.safe_load(Path(CONFIG).read_text())["lora_target_modules"]
        held = json.loads(Path(INIT, "adapter_config.json").read_text())["target_modules"]
        ck["config_regex_equals_adapter_regex"] = want == held
        ck["ok"] = bool(ck.get("ok") and ck["config_regex_equals_adapter_regex"])
        return ck
    _try(rep, "adapter_keycheck", keycheck)

    def packing_rules():
        from transformers import AutoConfig
        from halo.models.segment_markers import reject_unmarked_sequence_mixer_rows
        mc = AutoConfig.from_pretrained("thinkingmachines/Inkling-2-Mini", revision=L.MODEL_REV, trust_remote_code=True)
        reject_unmarked_sequence_mixer_rows(mc, "packing", allow_cross_document_linear_attention=False)
        return {"ok": True, "model_type": getattr(mc, "model_type", None)}
    _try(rep, "packing_rules", packing_rules)
    rep["render_check"] = L.rendering_check(CONFIG, DATA_DST)
    tokdir = L.mini_tokdir(HF_HOME)
    rep["tokdir"] = str(tokdir) if tokdir else None
    work = Path(tempfile.mkdtemp(prefix="fsw_tiny_"))
    if tokdir:
        rep["tiny"] = {INIT_MODE: L.tiny_dry_run(work / INIT_MODE, CONFIG, DATA_DST, tokdir, INIT_MODE, GATE)}
        if not rep["tiny"][INIT_MODE].get("ok"):
            other = "load_state" if INIT_MODE == "peft_model" else "peft_model"
            rep["tiny"][other] = L.tiny_dry_run(work / other, CONFIG, DATA_DST, tokdir, other, GATE)
        rep["init_mode_recommended"] = next((m for m, r in rep["tiny"].items() if r.get("ok")), None)
    else:
        rep["tiny"] = {INIT_MODE: {"ok": False, "error": "no Mini tokenizer snapshot in the volume HF cache"}}
        rep["init_mode_recommended"] = None
    rep["literals"] = {k: v for k, v in LIT.items()} | {"RATE": RATE, "CAP_USD": CAP_USD, "worst_case_usd": round((T_FN + 100) * RATE, 4),
                                                       "app": "interp-fullswing-train", "gpu": "H200"}
    rep["ok"] = bool(rep["ok"] and rep.get("halo_from_repo") and rep["init_sha"]["ok"] and rep["data"]["ok"] and rep["leak_report"]["ok"]
                     and rep["config_parse"].get("ok") and rep["adapter_keycheck"].get("ok") and rep["packing_rules"].get("ok")
                     and rep["render_check"].get("ok") and rep["tiny"][INIT_MODE].get("ok"))
    return rep


@app.function(timeout=900, cpu=4.0, memory=32768, **KW0)
def preflight() -> dict:
    return preflight_body()


@app.local_entrypoint()
def preflight_main():
    rep = preflight.remote()
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(expect_sha: str, expect_rows: int):
    assert (T_FN + 100) * RATE <= CAP_USD, "timeout literal exceeds the $3.00 cap"
    assert (expect_sha, int(expect_rows)) == (EXPECT_SHA, EXPECT_ROWS), "expect_sha/expect_rows differ from the frozen literals"
    import hashlib
    local = REPO / "round2" / "fullswing" / "data" / "sft_rows.jsonl"
    sha = hashlib.sha256(local.read_bytes()).hexdigest(); rows = sum(1 for ln in local.open() if ln.strip())
    assert (sha, rows) == (EXPECT_SHA, EXPECT_ROWS), f"local rows {sha[:16]}/{rows} differ from the frozen literals"
    launch = time.time()
    call = train.spawn(launch, expect_sha, int(expect_rows))
    print(f"[fullswing] spawned train launch={int(launch)} call_id {call.object_id}", flush=True)

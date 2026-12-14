"""Modal app `interp-fullswing-dagger-train`: FULL swing arm (b), DAgger-1. Halo SFT (this repo's halo/ + scripts/training/sft.py through
fsw_sft.py) continued from ckpt-50 on the relabelled rows (round2/fullswing/data/dagger/rows.jsonl, build_dagger_data.py), one H200.
Same shape and body as modal_fullswing_train.py (fsw_train_lib.train_body). WRITTEN, NOT LAUNCHED by its author.
Spend: train timeout T_FN = 900 s, worst case (900 + 100) x $0.001414 = $1.414 <= $1.42 cap (prereg section 6 states $1.41 rounded).
The data sha/rows are not frozen literals here (the rows are built after this file): main checks the local file against the arguments,
the GPU body checks the staged copy against them.
    modal run round2/fullswing/modal_dagger_train.py::preflight_main --expect-sha <sha> --expect-rows <n>   (CPU, no GPU)
    modal run round2/fullswing/modal_dagger_train.py::main --expect-sha <sha> --expect-rows <n>            (spawns the GPU train)"""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import modal
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), "/workspace/round2/fullswing"]
from dagger_leakcheck import dagger_leak_report_ok  # noqa: E402

T_FN = 900
RATE = 0.001414
CAP_USD = 1.42
INIT = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
INIT_SHA = "11c18727043533bd90ef3ed92e638e2a81a57394de0b8ba4a722b991e7832598"
INIT_MODE = "peft_model"
EXPECT_SHA = None      # no frozen data literal: main(expect_sha, expect_rows) checks the local rows before spawning
EXPECT_ROWS = None
CONFIG = "/workspace/round2/fullswing/configs/fullswing-dagger-from-ckpt50.yaml"
DATA_SRC = "/workspace/round2/fullswing/data/dagger/rows.jsonl"
DATA_LOCAL = "round2/fullswing/data/dagger/rows.jsonl"
DATA_DST = "/workspace/fsw_data/dagger_rows.jsonl"
LEAK_REPORT = "/workspace/round2/fullswing/data/dagger/leak_report.json"
GATE = "/workspace/round2/fullswing/configs/fullswing_health_gate.yaml"
CKPT_ROOT = "/mnt/halo/checkpoints/interp-fullswing-dagger-lora"
RUN_ROOT = "/mnt/halo/fullswing"
HF_HOME = "/mnt/halo/hf"
EFFECT_MIN = 0.02      # prereg amendment 1: |new - off| > 0.02 AND |new - ckpt-50| > 0.02 (nats/token)
MAX_STEPS_CAP = 12     # prereg section 3: one epoch, max_steps <= 12
ARM_A_MAX_STEPS = 23
LIT = dict(T_FN=T_FN, INIT=INIT, INIT_SHA=INIT_SHA, INIT_MODE=INIT_MODE, EXPECT_SHA=EXPECT_SHA, EXPECT_ROWS=EXPECT_ROWS, CONFIG=CONFIG,
           DATA_SRC=DATA_SRC, DATA_DST=DATA_DST, GATE=GATE, CKPT_ROOT=CKPT_ROOT, RUN_ROOT=RUN_ROOT, EFFECT_MIN=EFFECT_MIN)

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
app = modal.App("interp-fullswing-dagger-train")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)


def check_max_steps(max_steps, save_steps, steps_per_epoch_est):
    """Raises AssertionError unless max_steps <= min(12, steps_per_epoch_est), max_steps < 23 (arm (a)) and save_steps == max_steps."""
    assert isinstance(steps_per_epoch_est, int) and steps_per_epoch_est >= 1, f"steps_per_epoch_est {steps_per_epoch_est!r} is not a positive int"
    assert max_steps <= min(MAX_STEPS_CAP, steps_per_epoch_est), (
        f"max_steps {max_steps} > min({MAX_STEPS_CAP}, steps_per_epoch_est {steps_per_epoch_est}): set it to that minimum")
    assert max_steps < ARM_A_MAX_STEPS, f"max_steps {max_steps} >= arm (a)'s {ARM_A_MAX_STEPS}"
    assert save_steps == max_steps, f"save_steps {save_steps} != max_steps {max_steps}: the eval picks the newest checkpoint"
    return {"ok": True, "max_steps": max_steps, "steps_per_epoch_est": steps_per_epoch_est, "final_max_steps": min(MAX_STEPS_CAP, steps_per_epoch_est)}


def check_local_rows(path, expect_sha, expect_rows):
    """Raises AssertionError unless the local rows file has this sha256 and this many non-empty lines."""
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest(); rows = sum(1 for ln in data.splitlines() if ln.strip())
    assert (sha, rows) == (expect_sha, int(expect_rows)), f"local rows {sha[:16]}/{rows} differ from --expect-sha/--expect-rows"
    return sha, rows


def _lib():
    sys.path[:0] = ["/workspace/round2/fullswing", "/workspace", "/workspace/competition/interp_env", "/workspace/competition/repro",
                    "/workspace/round2/pivot/forced_stop_train", "/workspace/round2/pivot/modal", "/workspace/round2/fullcap"]
    import fsw_train_lib as L
    return L


@app.function(gpu="H200", timeout=900, **KW0)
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


def preflight_body(expect_sha: str, expect_rows: int) -> dict:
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
    rep["data"] = L.stage_data(DATA_SRC, DATA_DST, expect_sha, int(expect_rows))
    rep["leak_report"] = dagger_leak_report_ok(LEAK_REPORT)

    def parse():
        import fsw_sft
        (sa, cfg, mc, pa), popped = fsw_sft.parse_config(CONFIG)
        got = {"lora_r": mc.lora_r, "lora_alpha": mc.lora_alpha, "lora_target_modules": mc.lora_target_modules, "lr": cfg.learning_rate,
               "max_steps": cfg.max_steps, "num_train_epochs": cfg.num_train_epochs, "warmup_steps": cfg.warmup_steps, "save_steps": cfg.save_steps,
               "save_strategy": str(cfg.save_strategy), "eval_strategy": str(cfg.eval_strategy), "packing": cfg.packing, "max_length": cfg.max_length,
               "accum": cfg.gradient_accumulation_steps, "batch": cfg.per_device_train_batch_size, "seed": cfg.seed, "output_dir": cfg.output_dir,
               "dataset": sa.dataset, "train_on_completions_only": sa.train_on_completions_only,
               "train_on_last_assistant_only": sa.train_on_last_assistant_only, "reasoning_effort_field": sa.reasoning_effort_field, "popped": popped}
        ok = ((mc.lora_r, mc.lora_alpha, cfg.gradient_accumulation_steps, cfg.output_dir, cfg.learning_rate, cfg.warmup_steps)
              == (16, 32, 8, CKPT_ROOT, 5.0e-05, 1) and cfg.save_steps == cfg.max_steps and list(sa.dataset) == [DATA_DST])
        return dict(got, ok=ok)
    _try(rep, "config_parse", parse)

    def keycheck():
        import adapter_keycheck as K
        ck = K.check(INIT, "thinkingmachines/Inkling-2-Mini", revision=L.MODEL_REV)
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
    lengths = rep["render_check"].get("lengths") or {}
    _try(rep, "max_steps_rule", lambda: check_max_steps(lengths.get("max_steps"), (rep.get("config_parse") or {}).get("save_steps"),
                                                         lengths.get("steps_per_epoch_est")))
    tokdir = L.mini_tokdir(HF_HOME)
    rep["tokdir"] = str(tokdir) if tokdir else None
    work = Path(tempfile.mkdtemp(prefix="fsw_dagger_tiny_"))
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
                                                       "app": "interp-fullswing-dagger-train", "gpu": "H200"}
    rep["ok"] = bool(rep["ok"] and rep.get("halo_from_repo") and rep["init_sha"]["ok"] and rep["data"]["ok"] and rep["leak_report"]["ok"]
                     and rep["config_parse"].get("ok") and rep["adapter_keycheck"].get("ok") and rep["packing_rules"].get("ok")
                     and rep["render_check"].get("ok") and rep["max_steps_rule"].get("ok") and rep["tiny"][INIT_MODE].get("ok"))
    return rep


@app.function(timeout=900, cpu=4.0, memory=32768, **KW0)
def preflight(expect_sha: str, expect_rows: int) -> dict:
    return preflight_body(expect_sha, expect_rows)


@app.local_entrypoint()
def preflight_main(expect_sha: str, expect_rows: int):
    check_local_rows(REPO / DATA_LOCAL, expect_sha, expect_rows)
    rep = preflight.remote(expect_sha, int(expect_rows))
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(expect_sha: str, expect_rows: int):
    assert (T_FN + 100) * RATE <= CAP_USD, "timeout literal exceeds the $1.42 cap"
    check_local_rows(REPO / DATA_LOCAL, expect_sha, expect_rows)
    cfg = yaml.safe_load((REPO / "round2" / "fullswing" / "configs" / "fullswing-dagger-from-ckpt50.yaml").read_text())
    assert cfg["max_steps"] <= MAX_STEPS_CAP and cfg["max_steps"] < ARM_A_MAX_STEPS and cfg["save_steps"] == cfg["max_steps"], \
        "config max_steps/save_steps break the prereg (<= 12, save_steps = max_steps); the preflight also bounds it by one epoch"
    launch = time.time()
    call = train.spawn(launch, expect_sha, int(expect_rows))
    print(f"[fullswing-dagger] spawned train launch={int(launch)} call_id {call.object_id}", flush=True)

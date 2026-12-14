"""Stop-token probe on Modal (app pivot-fs-probe): one H100, one model load, arms grpo50 / ckpt50 / base / combined50 (that order, so a deadline cut
drops the least important). Inputs = probe/probe_inputs.json (48 token-id lists built on CPU by build_probe_inputs.py).
Timeout 170 s (measured: boot 17 s + load 39 s on H200; 192 forwards of <= 3.4k tokens). Worst (170 + 100) x $0.001097 (H100) = $0.296 <= $0.30."""
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; MODAL_DIR = PIVOT / "modal"
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": "/tmp"}
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
T_FN, DL = 170, 158
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
GRPO50 = "/mnt/halo/checkpoints/interp-pivot-fs-grpo50-lora/checkpoint-50"
COMB50 = "/mnt/halo/checkpoints/interp-pivot-fs-combined50-lora/checkpoint-50"
PATHS = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]
OUT = "/mnt/halo/pivot/fs_probe"


def gpu_body(launch, volume):
    sys.path[:0] = PATHS
    import fs_probe as P, fs_eval_stage as S, pivot_modal_lib as L
    deadline_end = min(launch + DL - 12, time.time() + T_FN - 12)
    guard = L.Guard(volume, deadline_end).start()
    try:
        inputs = json.load(open("/code/probe_inputs.json"))
        import run_eval
        gen, tok = run_eval.load_generate(MODEL_ID, CKPT50, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 1}, "eager")
        model = gen.model
        model.load_adapter(GRPO50, adapter_name="grpo50"); model.load_adapter(COMB50, adapter_name="combined50")
        fps = {}
        for n, pn, d in [("ckpt50", "default", CKPT50), ("grpo50", "grpo50", GRPO50), ("combined50", "combined50", COMB50)]:
            f = S.file_fingerprint(d)[0]; model.set_adapter(pn); l = S.live_fingerprint(model, pn)[0]; fps[n] = [f, l]
            assert abs(f - l) <= 1e-3 * f, f"fingerprint mismatch {n}"
        print("[probe] loaded", round(time.time() - launch, 1), fps, flush=True)
        res = P.run_probe(model, inputs, [("grpo50", "grpo50"), ("ckpt50", "default"), ("base", None), ("combined50", "combined50")], OUT, deadline_end, volume.commit)
        res["fingerprints"] = fps; res["since_launch_s"] = round(time.time() - launch, 1)
        Path(OUT, "probe_result.json").write_text(json.dumps(res)); volume.commit(); return {k: res[k] for k in ("summary", "done", "since_launch_s")}
    finally:
        guard.close()


def preflight_body(dl):
    sys.path[:0] = PATHS
    import pivot_modal_lib as L
    rep = L.preflight_report(["torch", "transformers", "peft", "run_eval", "fs_probe", "fs_eval_stage", "pivot_modal_lib"], extra_paths=["/code/probe_inputs.json"])
    import fs_probe as P, fs_eval_stage as S
    rep["dl_match"] = dl == DL; rep["twin"] = P.probe_twin()
    inp = json.load(open("/code/probe_inputs.json")); rep["n_inputs"] = len(inp)
    rep["adapters"] = {d: os.path.isfile(os.path.join(d, "adapter_model.safetensors")) for d in (CKPT50, GRPO50, COMB50)}
    rep["ok"] = bool(rep["ok"] and rep["dl_match"] and rep["twin"]["ok"] and len(inp) == 48 and all(rep["adapters"].values()))
    return rep


try:
    import modal
except ImportError:
    modal = None
HAS_MODAL = modal is not None and hasattr(modal, "App") and hasattr(modal, "Image")
app = volume = None
if HAS_MODAL:
    image = (modal.Image.from_registry(IMAGE_REF).entrypoint([]).env(ENV)
             .add_local_dir(str(STG / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
             .add_local_dir(str(STG / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
             .add_local_dir(str(STG / "eval"), "/code/eval", copy=True, ignore=["__pycache__"])
             .add_local_dir(str(STG / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
             .add_local_file(str(MODAL_DIR / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_stage_eval.py"), "/code/pivot_stage_eval.py", copy=True)
             .add_local_file(str(HERE / "fs_eval_stage.py"), "/code/fs_eval_stage.py", copy=True)
             .add_local_file(str(HERE / "fs_probe.py"), "/code/fs_probe.py", copy=True)
             .add_local_file(str(HERE / "probe" / "probe_inputs.json"), "/code/probe_inputs.json", copy=True))
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    app = modal.App("pivot-fs-probe")
    KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)

    @app.function(timeout=170, gpu="H100", **KW0)
    def remote_probe(launch: float) -> dict:
        return gpu_body(launch, volume)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW0)
    def preflight(dl: int) -> dict:
        return preflight_body(dl)

    @app.local_entrypoint()
    def preflight_main(kind: str = "probe"):
        assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == DL
        rep = preflight.remote(DL)
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def main(kind: str = "probe"):
        assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == DL
        call = remote_probe.spawn(float(os.environ.get("PIVOT_LAUNCH_TS", "0")))
        print(f"[pivot] spawned fs_probe call_id {call.object_id}", flush=True)

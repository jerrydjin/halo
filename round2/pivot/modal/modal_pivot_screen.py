"""PIVOT 100-fresh-seed paired screen (stage `screen`): base vs GRPO checkpoint-50 adapter, one H200, one model load. Approved by Jerry 6 Dec 2026
(card "Both: 100-task screen $5.08 + pilot $0.99"; this file is ONLY the screen; the forced-stop pilot is another worker's). HARD CAP $5.08 total Modal spend.
Timeout sized FIRST for full 2,048-token passes on all 200 generations: 3 chunks (<=34 each) x 2 arms, expected 3,035 s (design_numbers/screen_sizes), x1.15 = 3,490 s;
then checked against the cap: (3490 + 100) * 0.001414 = $5.0763 <= $5.08 (+ CPU preflights ~$0.002). Never shrunk to fit.
Spend guards: (1) function timeout 3490 s; (2) launcher watchdog `modal app stop` at launch+DL+12 = 3490 s; (3) in-container Guard hard-exits at deadline_end+5 s. Worst case $5.0763."""
import os, sys
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; CODE_ROOT = PIVOT.parent.parent
T_FN, DL = 3490, 3478
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": "/tmp"}
base_img = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = (base_img.env(ENV)
         .add_local_dir(str(CODE_ROOT / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
         .add_local_dir(str(CODE_ROOT / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
         .add_local_dir(str(CODE_ROOT / "eval"), "/code/eval", copy=True, ignore=["__pycache__"])
         .add_local_dir(str(CODE_ROOT / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
         .add_local_file(str(CODE_ROOT / "round2" / "r2_second_pass.py"), "/code/round2/r2_second_pass.py", copy=True)
         .add_local_file(str(CODE_ROOT / "scripts" / "regress.py"), "/code/scripts/regress.py", copy=True)
         .add_local_file(str(HERE / "pivot_stage_eval.py"), "/code/pivot_stage_eval.py", copy=True)
         .add_local_file(str(HERE / "pivot_stage_screen.py"), "/code/pivot_stage_screen.py", copy=True)
         .add_local_file(str(PIVOT / "screen100" / "screen_seeds.json"), "/code/screen_seeds.json", copy=True)
         .add_local_file(str(HERE / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
         .add_local_file(str(PIVOT / "import_closure.py"), "/code/import_closure.py", copy=True)
         .add_local_file(str(HERE / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
         .add_local_file(str(HERE / "pivot_real_eval_preflight.py"), "/code/pivot_real_eval_preflight.py", copy=True)
         .add_local_dir(str(PIVOT / "tok"), "/code/tok", copy=True))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-screen")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight uses exactly this (no gpu)
KW = dict(gpu="H200", **KW0)
PATHS = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]


@app.function(timeout=3490, **KW)
def remote_screen(launch: float) -> dict:
    sys.path[:0] = PATHS; import pivot_stage_screen as S, pivot_modal_lib as L
    deadline_end = min(launch + DL - 12, __import__("time").time() + T_FN - 12)
    guard = L.Guard(volume, deadline_end).start()      # hard-exits the container at deadline_end + 5 s
    try: return S.run_screen(launch, 3490, 3478, volume)
    finally: guard.close()


@app.function(timeout=420, cpu=2.0, memory=8192, **KW0)
def preflight(dl: int) -> dict:
    """CPU twin of remote_screen: same image/volumes/spec (cpu+memory added), real imports, seed list, adapter on the volume, chunk plan, stage twin, tiny real-scorer path."""
    sys.path[:0] = PATHS
    import json, tempfile, pivot_modal_lib as L, import_closure as IC, pivot_stage_eval as E, pivot_stage_screen as S
    rep = L.preflight_report(["numpy", "torch", "transformers", "peft", "safetensors", "toy", "scorer", "build_ladder", "ladder_score", "second_pass", "run_eval", "pivot_stage_eval", "pivot_stage_screen",
                              "pivot_modal_lib", "import_closure"],
                             extra_paths=["/code/pivot_stage_screen.py", "/code/screen_seeds.json", "/code/tok/tokenizer.json", S.ADAPTER, S.ADAPTER + "/adapter_config.json", S.ADAPTER + "/adapter_model.safetensors"])
    rep["args"] = {"dl": dl, "match": dl == DL}
    items = S.screen_items()                                                    # asserts seed-list sha and 400000..400099
    rep["seeds"] = {"n": len(items), "first": items[0]["id"], "last": items[-1]["id"], "sha_ok": True}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/code/tok", trust_remote_code=True)
    lens = [len(tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort=0.1), add_special_tokens=False)["input_ids"]) for it in items]
    plan = E.chunk(lens, max_b=S.MAX_B); rep["plan"] = {"sizes": [len(c) for c in plan], "max_len": max(lens), "max_n_L2": max(len(c) * max(lens[i] for i in c) ** 2 for c in plan)}
    rep["plan"]["ok"] = len(plan) == 3 and sum(rep["plan"]["sizes"]) == 100 and max(rep["plan"]["sizes"]) <= 34 and rep["plan"]["max_n_L2"] <= E.MEM_BUDGET   # greedy chunker gives 34/34/32 (design table 34/33/33; same 3 full passes)
    try:
        from peft import PeftConfig
        from safetensors import safe_open
        pc = PeftConfig.from_pretrained(S.ADAPTER)
        with safe_open(S.ADAPTER + "/adapter_model.safetensors", "pt") as f: keys = list(f.keys())
        rep["adapter"] = {"r": pc.r, "alpha": pc.lora_alpha, "base": pc.base_model_name_or_path, "n_tensors": len(keys), "ok": pc.r == 16 and pc.lora_alpha == 32 and len(keys) > 0}
    except Exception as e: rep["adapter"] = {"ok": False, "error": repr(e)[:300]}
    rep["import_closure"] = IC.preflight_closure(["pivot_stage_screen", "pivot_stage_eval", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_eval_preflight"], list(dict.fromkeys(PATHS + sys.path)))
    rep["screen_twin"] = S.screen_twin(); rep["stage_twin"] = E.stage_twin()
    import pivot_real_eval_preflight as ER
    rep["real_scorer"] = ER.eval_real_preflight(tempfile.mkdtemp(prefix="pf_screen_"))
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and rep["plan"]["ok"] and rep["adapter"]["ok"] and rep["import_closure"].get("ok") and rep["screen_twin"]["ok"] and rep["stage_twin"].get("ok") and rep["real_scorer"].get("ok"))
    return rep


def _parse():
    assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == DL, "launcher deadline != hard-coded deadline"
    return int(DL)


@app.local_entrypoint()
def preflight_main():
    import json
    rep = preflight.remote(_parse())
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"): sys.exit(1)


@app.local_entrypoint()
def main():
    launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0")); _parse()
    call = remote_screen.spawn(launch)
    print(f"[pivot] spawned screen call_id {call.object_id}", flush=True)

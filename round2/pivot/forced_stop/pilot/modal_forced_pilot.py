"""Forced-stop PILOT on one H200 with vLLM (sampling only). Launched only by run_forced_pilot.sh (detached `modal run`, one launch).
Same house rules as modal_pivot_vllm.py: hard-coded timeouts (no env var shapes the Modal definitions), fn.spawn() only for the GPU function, retries=0, max_containers=1,
in-container deadline (spawn + DL - 12) + watchdog thread, periodic volume.commit(), local setsid watchdog stops THIS app only. Image layers up to `.env` are identical to modal_pivot_vllm.py
(cache hit), then only this stage's files are added. CPU preflight (`preflight_main`: same image / volume / retries / startup spec, no GPU) must pass first."""
import os, sys, time
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent                    # .../round2/pivot/forced_stop/pilot
PIVOT = HERE.parent.parent                                 # .../round2/pivot
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
# fn_timeout 570 s: worst billed = (570 + 100 s S0-measured overhead) * 0.001414 = $0.9474 H200; +~2% CPU/memory = $0.966; + CPU preflight < $0.005  ->  < $0.99 hard cap
CFG = {"fn_timeout": 570, "dl": 558, "p0_s": 330, "parallel": 24, "metrics_every_s": 3.0}
RUN_OUT = "/mnt/halo/pivot/forced_pilot"
SYMLINK_PY = ("set -e; P=$(head -1 $(which vllm) | sed -e 's/^#!//' -e 's/ .*//'); "
              "case \"$P\" in ''|/usr/bin/env*) P=$(ls /opt/uv/python/*/bin/python3 2>/dev/null | head -1);; esac; "
              "[ -x \"$P\" ] || P=$(find /opt/uv/python -name 'python3.*' -path '*/bin/*' -type f 2>/dev/null | head -1); "
              "echo vllm-interpreter=$P; test -x \"$P\"; ln -sf \"$P\" /usr/local/bin/python; ln -sf \"$P\" /usr/local/bin/python3; "
              "python --version; python -c \"import importlib.util as u; assert u.find_spec('vllm') and u.find_spec('transformers') and u.find_spec('numpy')\"")
image = (modal.Image.from_registry(VLLM_IMAGE).run_commands(SYMLINK_PY).entrypoint([])
         .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "TOKENIZERS_PARALLELISM": "false", "VLLM_LOGGING_LEVEL": "INFO"})
         .add_local_file(str(PIVOT / "modal" / "pivot_modal_lib.py"), "/code/pilot/pivot_modal_lib.py", copy=True)
         .add_local_file(str(HERE / "pilot_stage.py"), "/code/pilot/pilot_stage.py", copy=True)
         .add_local_file(str(HERE / "fake_server.py"), "/code/pilot/fake_server.py", copy=True)
         .add_local_file(str(HERE / "data" / "pilot_data.json"), "/code/pilot/pilot_data.json", copy=True)
         .add_local_file(str(HERE / "data" / "render_checks.json"), "/code/pilot/render_checks.json", copy=True)
         .add_local_dir(str(PIVOT / "tok"), "/code/pilot/tok", copy=True, ignore=["__pycache__"]))
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("pivot-forced-pilot")
KW = dict(volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10, image=image)
GPU = dict(gpu="H200", **KW)
PATHS = ["/code/pilot"]
DATA = "/code/pilot/pilot_data.json"


@app.function(timeout=570, **GPU)
def remote_pilot(launch: float) -> dict:
    assert CFG["fn_timeout"] == 570
    sys.path[:0] = PATHS
    import pilot_stage as S
    res = S.run_pilot(CFG, launch, DATA, volume=volume, out_root=RUN_OUT)
    volume.commit()
    return {k: res.get(k) for k in ("stage", "verdict", "P0_server_ready", "server_ready_since_launch", "sampling_start_since_launch", "sampling_wall_s", "samples_written", "state", "since_launch_s", "deadline_hit", "exception")}


@app.function(timeout=300, cpu=1.0, memory=3072, **KW)
def preflight(dl: int) -> dict:
    """CPU twin of remote_pilot: same image/volume/retries/startup spec. Imports, the vllm CLI flags, token-id prompt construction (rendered prompts re-rendered with the shipped
    tokenizer and compared with the shipped ids), and the REAL run_pilot against a local fake completions server (no GPU, no model)."""
    sys.path[:0] = PATHS
    import json, shutil, importlib, hashlib, threading, tempfile
    import pivot_modal_lib as L, pilot_stage as S, fake_server as F
    rep = {"python": sys.version.split()[0], "executable": sys.executable, "which_python": shutil.which("python"), "which_vllm": shutil.which("vllm"), "imports": {}, "args": {"dl": dl, "table_dl": CFG["dl"], "match": dl == CFG["dl"]}}
    for m in ("numpy", "transformers", "tokenizers", "vllm", "pivot_modal_lib", "pilot_stage"):
        try: mod = importlib.import_module(m); rep["imports"][m] = str(getattr(mod, "__version__", "ok"))
        except Exception as e: rep["imports"][m] = "FAIL " + repr(e)[:120]
    rep["volume_mounted"] = os.path.ismount("/mnt/halo") or os.path.isdir("/mnt/halo")
    rep["gpu_absent"] = shutil.which("nvidia-smi") is None or os.system("nvidia-smi -L >/dev/null 2>&1") != 0
    rep["vllm_cmd"] = L.VLLM_CMD; rep["vllm_revision_pinned"] = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9" in L.VLLM_CMD
    rep["vllm_flags"] = L.vllm_cli_has_flags([a for a in L.VLLM_CMD if a.startswith("--")])
    # ---- token-id prompt construction + rendered-prompt check ----
    D = json.load(open(DATA)); rc = json.load(open("/code/pilot/render_checks.json"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/code/pilot/tok"); enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    by = {t["tid"]: t for t in D["traces"]}; checks = []
    for c in rc["checks"]:
        t = by[c["tid"]]; rendered = tok.apply_chat_template([{"role": "user", "content": c["prompt_text"]}], tokenize=False, reasoning_effort="minimal"); ids = enc(rendered)
        ok_prompt = ids == t["prompt_ids"]
        ids_full, cu = S.build_ids(t, c["nominal"]); pre_txt = tok.decode(t["body_ids"][:cu["cut"]])
        exp_txt = rendered + "<|message_model|><|content_thinking|>" + pre_txt + "<|end_message|><|message_model|><|content_text|>"
        ok_build = enc(exp_txt) == ids_full
        checks.append({"tid": c["tid"], "nominal": c["nominal"], "prompt_ids_equal_render": ok_prompt, "built_ids_equal_text_encode": ok_build, "len": len(ids_full), "tail_decoded": tok.decode(ids_full[-6:]), "head_decoded": tok.decode(ids_full[:6]),
                       "triple_tail": ids_full[-3:] == S.TRIPLE, "header_pos": ids_full[len(t["prompt_ids"]):len(t["prompt_ids"]) + 2] == S.HEADER, "system_effort_in_prompt": "Thinking effort level: 0.1" in rendered, "sha": hashlib.sha256(json.dumps(ids_full).encode()).hexdigest()[:16],
                       "expected_sha": c["sha"]})
    rep["render_checks"] = checks; rep["render_ok"] = all(c["prompt_ids_equal_render"] and c["built_ids_equal_text_encode"] and c["triple_tail"] and c["header_pos"] and c["system_effort_in_prompt"] and c["sha"] == c["expected_sha"] for c in checks)
    # ---- the REAL stage body against a fake server ----
    t0 = time.time(); work = tempfile.mkdtemp(prefix="pf_"); small = {"meta": D["meta"], "traces": D["traces"][:6] + [t for t in D["traces"] if t["group"] == "ext"][:2]}; sp = os.path.join(work, "small.json"); json.dump(small, open(sp, "w"))
    srv = F.start(18791); cfg = dict(CFG, fn_timeout=120, dl=110, p0_s=40, parallel=3, metrics_every_s=0.5)
    res = S.run_pilot(cfg, time.time(), sp, volume=None, start_server=lambda lp: (None, open(lp, "w")), base_url="http://127.0.0.1:18791", out_root=os.path.join(work, "out"), exit_fn=lambda c: None)
    srv.shutdown()
    recs = [json.loads(l) for l in open(os.path.join(work, "out", "samples.jsonl"))]
    exp_samples = 4 * sum(len(t["cuts"]) for t in small["traces"])
    rep["twin"] = {"verdict": res.get("verdict"), "samples": len(recs), "expected_samples": exp_samples, "errors": sum(1 for r in recs if r["finish_reason"] == "error"), "fake_received_requests": len(F.RECEIVED), "secs": round(time.time() - t0, 1),
                   "metrics_rows": sum(1 for _ in open(os.path.join(work, "out", "metrics_series.jsonl"))), "ok": res.get("verdict") == "DONE" and len(recs) == exp_samples and all(r["req_prompt_len"] >= 1000 for r in recs)}
    rep["ok"] = bool(all(v.startswith("FAIL") is False for v in rep["imports"].values()) and rep["volume_mounted"] and rep["args"]["match"] and rep["vllm_flags"].get("ok") and rep["vllm_revision_pinned"] and rep["render_ok"] and rep["twin"]["ok"] and rep["gpu_absent"])
    return rep


def _dl():
    dl = float(os.environ.get("PIVOT_DEADLINE_S", "0")); assert dl == CFG["dl"], "launcher deadline != hard-coded deadline"; return int(dl)


@app.local_entrypoint()
def main():
    _dl()
    launch = time.time()      # entrypoint runs AFTER the image is built: in-container deadline and watchdog are anchored at spawn
    call = remote_pilot.spawn(launch)      # spawn, never .remote()
    print(f"[pivot] spawned forced_pilot call_id {call.object_id}", flush=True)


@app.local_entrypoint()
def preflight_main():
    import json
    rep = preflight.remote(_dl())          # CPU only, attached
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"): sys.exit(1)

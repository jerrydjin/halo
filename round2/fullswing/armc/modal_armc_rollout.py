"""Modal app `interp-armc-rollout`: arm C FULL multi-turn rollouts on vLLM serving merged weights (armc/rollout_stage.py). WRITTEN, NOT LAUNCHED
by its author. One GPU function per mode, literal timeouts, retries=0, spawn only; the CPU `preflight` uses the same image and volume minus the GPU.
    mode     what                                                     T_FN    cap     guard trips at (cap - $0.36) / $0.001414
    rollout  trunk (1 episode / seed) + branch (k = 4 at every state)  1300 s  $1.98   1,146 s   (worst (1300+100) x rate = $1.98)
    levdev   trunk only, merged dir `cur` then `new`, one server each  900 s   $1.42   749 s     (worst $1.41); A3: raised from 450 s / $0.78 after attempt 1 hit the first phase deadline
Every run refuses to start vLLM unless MERGED_DONE.json of each merged dir names --expect-merge-sha (modal_r2_sample.merged_dir_report).
Seeds come from the armc/seeds.py ledger (Part 1) on the launcher side: the stage's recorded train seeds for rollout, levdev seeds for levdev.
    modal run round2/fullswing/armc/modal_armc_rollout.py::preflight_main --mode rollout --stage 1 --merged-dir D --expect-merge-sha SHA
    modal run round2/fullswing/armc/modal_armc_rollout.py::main --mode rollout --stage 1 --merged-dir D --expect-merge-sha SHA [--easy]
    modal run ...::main --mode levdev --stage 1 --merged-dir D_cur --expect-merge-sha SHA_cur --new-merged-dir D_new --new-expect-merge-sha SHA_new"""
import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent                          # repo round2/fullswing/armc
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE   # container: module sits at /root
CODE_ROOT = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))   # the staging Mini tokenizer (round2/pivot/tok)
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
SYMLINK_PY = ("set -e; P=$(head -1 $(which vllm) | sed -e 's/^#!//' -e 's/ .*//'); "
              "case \"$P\" in ''|/usr/bin/env*) P=$(ls /opt/uv/python/*/bin/python3 2>/dev/null | head -1);; esac; "
              "[ -x \"$P\" ] || P=$(find /opt/uv/python -name 'python3.*' -path '*/bin/*' -type f 2>/dev/null | head -1); "
              "echo vllm-interpreter=$P; test -x \"$P\"; ln -sf \"$P\" /usr/local/bin/python; ln -sf \"$P\" /usr/local/bin/python3; "
              "python --version; python -c \"import importlib.util as u; assert u.find_spec('vllm') and u.find_spec('transformers') and u.find_spec('numpy')\"")
TOKDIR = "/code/round2/pivot/tok"
ARMC_C = "/code/round2/fullswing/armc"
T_FN = {"rollout": 1300, "levdev": 900}


def _build_image():
    img = (modal.Image.from_registry(VLLM_IMAGE).run_commands(SYMLINK_PY).entrypoint([])
           .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "TOKENIZERS_PARALLELISM": "false", "VLLM_LOGGING_LEVEL": "INFO"})
           .add_local_dir(str(REPO / "competition" / "interp_env"), "/code/competition/interp_env", copy=True, ignore=["__pycache__", "tests"])
           .add_local_dir(str(CODE_ROOT / "round2" / "pivot" / "tok"), TOKDIR, copy=True))
    files = ([(f, "/code/round2/pivot") for f in sorted((REPO / "round2" / "pivot").glob("*.py"))]
             + [(f, "/code/round2/pivot/modal") for f in sorted((REPO / "round2" / "pivot" / "modal").glob("*.py"))]
             + [(f, "/code/round2/pivot/grpo_r2") for f in sorted((REPO / "round2" / "pivot" / "grpo_r2").glob("*.py"))]
             + [(REPO / "round2" / "fullcap" / "fullcap_lib.py", "/code/round2/fullcap")]
             + [(f, ARMC_C) for f in sorted(HERE.glob("*.py")) if not f.name.startswith("test_")])
    for src, dst in files:
        img = img.add_local_file(str(src), f"{dst}/{src.name}", copy=True)
    return img


image = _build_image()
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("interp-armc-rollout")
KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)


def _rs():
    sys.path[:0] = [ARMC_C]
    import rollout_stage as RS  # noqa: PLC0415 - container-side import (vLLM image paths)
    return RS


@app.function(timeout=1300, gpu="H200", **KW0)
def rollout(stage: int, seeds: list, merged_dir: str, expect_merge_sha: str, rounds: int, limit: int, launch: float) -> dict:
    RS = _rs()
    res = RS.rollout_body(stage, seeds, merged_dir, expect_merge_sha, launch, rounds=rounds, limit=limit, volume=volume, tokdir=TOKDIR)
    volume.commit()
    return {s: {k: r.get(k) for k in ("verdict", "summary", "gen", "wall_s", "est_spend_usd")} for s, r in res.items()}


@app.function(timeout=900, gpu="H200", **KW0)
def levdev(stage: int, seeds: list, merged: list, launch: float) -> dict:
    RS = _rs()
    res = RS.levdev_body(stage, seeds, [tuple(m) for m in merged], launch, volume=volume, tokdir=TOKDIR)
    volume.commit()
    return {k: res.get(k) for k in ("verdict", "phases", "wall_s", "est_spend_usd")}


def preflight_body(mode, stage, seeds, merged, rounds, limit):
    """CPU: imports, render equality (staging tokenizer vs the HF snapshot's tokenizer and, when it loads, processor, through eval_interp's
    render), seeds, literals, merged dirs (done, or pending for a dir a later step writes), and the twin of the real body on r2's fake server."""
    RS = _rs()
    import importlib  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    rep = {"mode": mode, "stage": stage, "imports": {}}
    for m in ("numpy", "transformers", "tokenizers", "vllm", "rollout_stage", "r2_sample_stage", "eval_interp", "merge_adapter"):
        try:
            rep["imports"][m] = str(getattr(importlib.import_module(m), "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            rep["imports"][m] = "FAIL " + repr(e)[:160]
    gates = {"imports": all(not v.startswith("FAIL") for v in rep["imports"].values())}
    spec = RS.require_mode(mode)
    rep["literals"] = {"T_FN": T_FN[mode], "spec": dict(spec, subdirs=list(spec["subdirs"])), "worst_case_usd": round(RS.worst_case_usd(mode), 4),
                       "guard_trip_s": round(RS.guard_trip_s(mode), 1), "protocol": [rounds, limit], "max_model_len": RS.MAX_MODEL_LEN}
    try:
        RS.require_protocol(stage, rounds, limit); proto_ok = True
    except ValueError as e:
        proto_ok = False; rep["literals"]["protocol_error"] = str(e)
    gates["literals"] = bool(T_FN[mode] == spec["t_fn"] and RS.worst_case_usd(mode) <= spec["cap_usd"] and proto_ok)
    n_want = 60 if mode == "rollout" else 30
    rep["seeds"] = {"n": len(seeds), "want": n_want, "unique": len(set(seeds)) == len(seeds), "first": seeds[:3]}
    gates["seeds"] = len(seeds) == n_want and rep["seeds"]["unique"]
    rep["render"] = {}
    try:
        from transformers import AutoProcessor, AutoTokenizer  # noqa: PLC0415
        import eval_interp as EV  # noqa: PLC0415
        from iprotocol import first_prompt, results_msg  # noqa: PLC0415
        from toy import make_target  # noqa: PLC0415
        staging = RS.EvalRenderer.from_dir(TOKDIR)
        t = make_target(int(seeds[0]) if seeds else 620001)[0]
        msgs = [{"role": "user", "content": first_prompt(t, limit, rounds)}, {"role": "assistant", "content": 'CALL run {"inputs": "all"}'},
                {"role": "user", "content": results_msg([("run", {"inputs": "all"}, "y0 0 y1 0 y2 0")], 1, limit, rounds - 1)},
                {"role": "assistant", "content": 'CALL ablate {"component": "L1.0", "inputs": "all"}'},
                {"role": "user", "content": results_msg([], 2, limit, rounds - 2)}]
        ids = staging.ids(msgs)
        snap = Path("/mnt/halo/hf/hub") / ("models--" + EV.MODEL_ID.replace("/", "--")) / "snapshots" / EV.MODEL_REV
        tok = AutoTokenizer.from_pretrained(str(snap))
        rep["render"]["snapshot_tokenizer_equal"] = RS.hf_batch_ids(tok, [RS.EvalRenderer(tok).text(msgs)])[0] == ids
        try:
            proc = AutoProcessor.from_pretrained(str(snap), trust_remote_code=True)
            ptok = getattr(proc, "tokenizer", None) or proc
            rep["render"]["snapshot_processor_equal"] = RS.hf_batch_ids(ptok, [RS.EvalRenderer(ptok, processor=proc).text(msgs)])[0] == ids
        except Exception as e:  # noqa: BLE001 - the vLLM image may not load the multimodal processor; the tokenizer check gates
            rep["render"]["processor_error"] = repr(e)[:300]
        rep["render"]["n_ids"] = len(ids)
        gates["render"] = bool(rep["render"]["snapshot_tokenizer_equal"] and rep["render"].get("snapshot_processor_equal", True))
        rep["twin"] = RS.stage_twin(18791, staging, tempfile.mkdtemp(prefix="armc_twin_"), mode=mode)
        gates["twin"] = bool(rep["twin"]["ok"])
    except Exception as e:  # noqa: BLE001
        rep["render"]["error"] = repr(e)[:400]; gates["render"] = False
    rep["merged"] = {lab: RS.merged_report(md, sha) for lab, md, sha in merged}
    gates["merged"] = all(r.get("state") in ("done", "pending") for r in rep["merged"].values())
    rep["gates"] = gates; rep["ok"] = all(gates.values())
    return rep


@app.function(timeout=600, cpu=2.0, memory=8192, **KW0)
def preflight(mode: str, stage: int, seeds: list, merged: list, rounds: int, limit: int) -> dict:
    return preflight_body(mode, stage, seeds, merged, rounds, limit)


def _local_rs():
    sys.path[:0] = [str(HERE)]
    import rollout_stage as RS  # noqa: PLC0415
    return RS


def resolve_args(mode, stage, merged_dir, expect_merge_sha, new_merged_dir, new_expect_merge_sha, easy):
    """Launcher side: checks every literal, then takes the seeds from armc/seeds.py (Part 1). Raises on anything refused."""
    RS = _local_rs()
    RS.require_mode(mode)
    if stage not in RS.STAGES:
        raise SystemExit(f"stage must be one of {RS.STAGES}")
    rounds, limit = RS.require_protocol(stage, *(RS.C0_EASY if easy else RS.OFFICIAL))
    if mode == "levdev" and easy:
        raise SystemExit("levdev runs the official protocol only")
    merged = [("cur",) + RS.require_merged(merged_dir, expect_merge_sha)]
    if mode == "levdev":
        merged.append(("new",) + RS.require_merged(new_merged_dir, new_expect_merge_sha))
    import seeds as S  # noqa: PLC0415 - Part 1's module
    try:
        seeds = S.require_recorded("train" if mode == "rollout" else "levdev", stage)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    return [int(s) for s in seeds], merged, rounds, limit


@app.local_entrypoint()
def preflight_main(mode: str, stage: int, merged_dir: str, expect_merge_sha: str, new_merged_dir: str = "", new_expect_merge_sha: str = "",
                   easy: bool = False):
    seeds, merged, rounds, limit = resolve_args(mode, stage, merged_dir, expect_merge_sha, new_merged_dir, new_expect_merge_sha, easy)
    rep = preflight.remote(mode, stage, seeds, [list(m) for m in merged], rounds, limit)
    print("PREFLIGHT_JSON " + json.dumps(rep), flush=True)
    print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
    if not rep.get("ok"):
        sys.exit(1)


@app.local_entrypoint()
def main(mode: str, stage: int, merged_dir: str, expect_merge_sha: str, new_merged_dir: str = "", new_expect_merge_sha: str = "", easy: bool = False):
    RS = _local_rs()
    seeds, merged, rounds, limit = resolve_args(mode, stage, merged_dir, expect_merge_sha, new_merged_dir, new_expect_merge_sha, easy)
    spec = RS.require_mode(mode)
    assert T_FN[mode] == spec["t_fn"] and RS.worst_case_usd(mode) <= spec["cap_usd"], f"spend literals of {mode} do not hold"
    launch = time.time()
    if mode == "rollout":
        call = rollout.spawn(stage, seeds, merged[0][1], merged[0][2], rounds, limit, launch)
    else:
        call = levdev.spawn(stage, seeds, [list(m) for m in merged], launch)
    print(f"[armc] spawned mode={mode} stage={stage} launch={int(launch)} call_id {call.object_id}", flush=True)

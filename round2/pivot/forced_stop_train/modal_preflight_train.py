"""Forced-stop training (variant P / combined) on Modal: CPU preflight + GPU stage SKELETON. WRITTEN ONLY: nothing here has been run or launched.
Modelled on modal/modal_pivot_grpo.py (same image ref, volume, env and KW). The CPU preflight `preflight_fs` (cpu=2.0, memory=8192, timeout=420, no GPU)
checks, on the exact image/volume/KW the GPU stage uses:
 (1) imports; (2) every file the stage needs is mounted and sha256-equal to the local copy hashed by the local entrypoint (dataset, wrapper, configs,
 tokenizer); (3) the wrapper's two patches apply (_close_completions replaced; a pre-rendered row passes through unchanged; Halo's tokenizer gives no eos on
 a natural row and a template-exact forced row); (4) both arms' configs parse with Halo's OfflineGRPOConfig; (5) the from-grpo50 adapter exists on the
 volume with adapter_model.safetensors and adapter_config.json r=16/alpha=32; (6) a 1-step tiny-model trainer through the wrapper at 256 tokens.
`remote_fs_train` (gpu=H200) is a SKELETON, NOT LAUNCHED: FS_LAUNCH_APPROVED is False and its entrypoint refuses. Usage (only after approval):
    modal run modal_preflight_train.py::preflight_main            (CPU, ~$0.002)
modal is imported lazily: without it installed this file still imports (stage_twin / tests use fs_stage.py, pure python)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
REPO = Path(os.environ.get("HALO_REPO", "/workspace/halo-pkg/repo"))
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FS_LAUNCH_APPROVED = True           # Jerry 6 Dec 2026 ("go B", relayed 14:09 GMT): Modal runs up to $10 hard cap each, $50 cumulative since 13:23 UK. Launcher run_fs.sh still guards caps.
ARMS = {"base": "fs-reinforce-from-base.yaml", "grpo50": "fs-reinforce-from-grpo50.yaml", "combined": "fs-combined-grpo-plus-forced.yaml", "combined50": "fs-combined-from-grpo50.yaml", "fix50": "fs-fix-from-ckpt50.yaml", "ansstop50": "fs-ansstop-from-ckpt50.yaml", "grpo_r2": "fs-grpo-r2-from-ckpt50.yaml",
        "grpo_a2": "fs-grpo-a2-from-ckpt50.yaml"}
CFG_OBJECTIVE = {"grpo_r2": ("prob_weighted", 2048), "grpo_a2": ("prob_weighted", 2048)}   # (policy_gradient_formulation, max_prompt_length) the preflight expects; grpo_r2/grpo_a2 keep round 1's; every other arm ("reinforce", 3712)
T_FN, DL = 980, 968                 # arm grpo50 (and base): cap (980+100) x 0.001414 = $1.53
T_FN_C, DL_C = 890, 878             # arm combined50 (and combined): expected 678 s, timeout ceil10(1.3 x 678) = 890, cap (890+100) x 0.001414 = $1.40
T_FN_A2, DL_A2 = 1200, 1188         # arm grpo_a2 (grpo_a2/PREREG_GRPO_A2.md section 6): 40 steps with completions up to 4,096; cap (1200+100) x 0.001414 = $1.84
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
EXPECT = {"groups": ("4b49337e06bcf174dbef8fac8f5de2008e2bb52ae285b4c452d67464484bd33b", 357), "combined": ("d7e096c03e080cd9b5ee54121b9eeab4492b4fe80677798d376b5757a5e30053", 560),
          "fix": ("ecf8a7391161132d5996709a630f5eb7fdcaf25966217a5d91c22cb9aab695c3", 777),
          "fix_b": ("609199d321cf7ab23474a30defa86edb5e3397981e62abba5f9df1f5d6bc6d3a", 777),
          "r2": ("be39c6c93b9ae2cf50fcf3397c2311b0d6812784e9f0a373a30d5e9bcf0615e1", 471)}   # r2: on-policy round-2 groups (arm grpo_r2, T_FN/DL like grpo50)   # fix_b: build_fix_b.py (arm ansstop50, T_FN/DL like grpo50)   # fix: build_fix.py (arm fix50; uses T_FN/DL like grpo50: cap $1.53 <= $1.6)
GATE_IMG = "/workspace/competition/configs/fs_health_gate.yaml"
INIT_ARMS = ("grpo50", "combined50", "fix50", "ansstop50", "grpo_r2", "grpo_a2")      # arms that continue the champion checkpoint-50 (DEFAULT); "base"/"combined" start a fresh adapter (ablations)
GRPO50_ADAPTER = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
DATA_LOCAL = {"groups": HERE / "data" / "groups.jsonl", "combined": HERE / "data" / "combined.jsonl", "fix": HERE / "data" / "fix.jsonl", "fix_b": HERE / "data" / "fix_b.jsonl", "r2": HERE / "data" / "r2_groups.jsonl",
              "a2": HERE / "data" / "a2_groups.jsonl"}
DATA_IMG = {"groups": "/workspace/fs_data/groups.jsonl", "combined": "/workspace/fs_data/combined.jsonl", "fix": "/workspace/fs_data/fix.jsonl", "fix_b": "/workspace/fs_data/fix_b.jsonl", "r2": "/workspace/fs_data/r2_groups.jsonl",
            "a2": "/workspace/fs_data/a2_groups.jsonl"}
A2_EXPECT_LOCAL = HERE / "data" / "a2_groups_expect.json"   # written by grpo_a2/build_a2_groups.py next to a2_groups.jsonl
A2_EXPECT_IMG = "/code/data/a2_groups_expect.json"           # the same file in the image: in the container HERE is /root, which has no data/
CODE_FILES = ["adapter_keycheck.py", "fs_common.py", "fs_offline_grpo.py", "fs_stage.py", "build_groups.py", "run_tiny_fs_grpo.py", "tiny_fs_body.py"]
TOK_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"]
TOK_SRC = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")) / "round2/pivot/tok"   # the repo copy has no tokenizer.json (large file kept in staging)


def load_a2_expect(*paths):
    """EXPECT["a2"] = (sha256, rows) frozen by build_a2_groups.py, read from the first existing of paths (default: the local copy, then the image
    copy, so the import populates it both locally and in the container), or None while the groups are not built (the arm is then unusable)."""
    for path in paths or (A2_EXPECT_LOCAL, A2_EXPECT_IMG):
        p = Path(path)
        if p.is_file():
            d = json.loads(p.read_text())
            return (str(d["sha256"]), int(d["rows"]))
    return None


_A2_FROZEN = load_a2_expect()
if _A2_FROZEN is not None: EXPECT["a2"] = _A2_FROZEN


def require_expect(key):
    """EXPECT[key], or a clear refusal for an arm whose dataset was never frozen."""
    if key not in EXPECT:
        raise AssertionError(f"dataset {key!r} has no frozen sha/rows: {A2_EXPECT_LOCAL.name} absent at {A2_EXPECT_LOCAL.parent} and {A2_EXPECT_IMG}; "
                             "run grpo_a2/build_a2_groups.py first (arm unusable)")
    return EXPECT[key]


def stage_limits(key):
    """(function timeout, deadline) of the GPU stage for dataset key: combined -> T_FN_C/DL_C, a2 -> T_FN_A2/DL_A2, every other -> T_FN/DL."""
    return {"combined": (T_FN_C, DL_C), "a2": (T_FN_A2, DL_A2)}.get(key, (T_FN, DL))


def dkey(arm):
    if arm == "ansstop50": return "fix_b"
    if arm == "grpo_r2": return "r2"
    if arm == "grpo_a2": return "a2"
    return "fix" if arm == "fix50" else ("combined" if arm.startswith("combined") else "groups")


def mounted_files():
    """local path -> image path, for every file the stage reads (sha-checked by the preflight)."""
    m = {str(HERE / f): f"/code/{f}" for f in CODE_FILES}
    m.update({str(HERE / "configs" / f): f"/code/configs/{f}" for f in ARMS.values()})
    m.update({str(TOK_SRC / f): f"/code/tok/{f}" for f in TOK_FILES if (TOK_SRC / f).is_file()})
    m.update({str(p): DATA_IMG[k] for k, p in DATA_LOCAL.items() if p.is_file()})
    if A2_EXPECT_LOCAL.is_file(): m[str(A2_EXPECT_LOCAL)] = A2_EXPECT_IMG
    return m


def expect_report(arm: str, ds_img: str) -> dict:
    """The GPU stage's own require_expect(dkey(arm)), plus the frozen sha/rows checked against the dataset as the container sees it. Never raises."""
    key = dkey(arm)
    try:
        sha, rows = require_expect(key)
    except AssertionError as e:
        return {"key": key, "ok": False, "error": str(e)}
    rep = {"key": key, "frozen_sha": sha, "frozen_rows": rows, "present": os.path.exists(ds_img)}
    if rep["present"]:
        import hashlib
        rep.update(sha_match=hashlib.sha256(open(ds_img, "rb").read()).hexdigest() == sha, rows_match=sum(1 for _ in open(ds_img)) == rows)   # rows as run_fs counts them
    rep["ok"] = rep["present"] and rep.get("sha_match") is True and rep.get("rows_match") is True
    return rep


def preflight_ok(rep: dict, arm: str) -> bool:
    """The preflight's gate over its report: every check, the GPU stage's frozen-expectation check included."""
    return bool(rep["ok"] and rep["sha_ok"] and rep["dataset"]["ok"] and rep["expect"].get("ok") and rep["patches"].get("ok")
                and all(v.get("ok") for v in rep["config_parse"].values())
                and (arm not in INIT_ARMS or (rep["grpo50_adapter"]["ok"] and rep["adapter_keycheck"].get("ok"))) and rep["stage_twin"].get("ok")
                and rep["tiny_trainer"].get("ok"))


def local_shas():
    import hashlib
    return {img: hashlib.sha256(open(loc, "rb").read()).hexdigest() for loc, img in mounted_files().items()}


def preflight_body(expect: dict, arm: str = "base") -> dict:
    """Runs IN the container (CPU). Reports, never raises."""
    sys.path[:0] = ["/code", "/workspace", "/workspace/competition/interp_env"]
    import pivot_modal_lib as L
    import fs_common as F
    rep = L.preflight_report(["numpy", "yaml", "torch", "transformers", "peft", "trl", "datasets", "safetensors", "halo", "pivot_modal_lib", "pivot_tiny_model",
                              "grpo_callbacks", "sft_health_gate", "fs_common", "fs_offline_grpo", "fs_stage", "run_tiny_fs_grpo",
                              "halo.trainers.grpo.offline.trainer", "halo.configs.grpo_offline", "halo.data.pipeline.prompt_completion"],
                             extra_paths=list(expect) + [GATE_IMG, "/workspace/scripts/training/grpo/offline.py", "/workspace/competition/interp_env/sft_health_gate.py",
                                                         "/workspace/competition/configs/grpo_health_gate_pivot.yaml"])
    # (2) sha match against the local copies
    rep["sha"] = {p: (F.sha256_file(p) == s) if os.path.exists(p) else False for p, s in expect.items()}
    rep["sha_ok"] = bool(expect) and all(rep["sha"].values())
    ds_img = DATA_IMG[dkey(arm)]
    rep["dataset"] = {"path": ds_img, "present": os.path.exists(ds_img), "in_expect": ds_img in expect}
    if rep["dataset"]["present"]:
        rows = F.read_jsonl(ds_img); rep["dataset"]["rows"] = len(rows)
        try:
            F.check_seeds(r["meta"]["seed"] for r in rows); rep["dataset"]["leak_guard"] = True
        except AssertionError as e:
            rep["dataset"]["leak_guard"] = str(e)
    rep["dataset"]["ok"] = rep["dataset"]["present"] and rep["dataset"]["in_expect"] and rep["dataset"].get("leak_guard") is True
    rep["expect"] = expect_report(arm, ds_img)   # the GPU stage's require_expect, run here so a missing frozen expectation fails the preflight
    # (3) the two patches
    try:
        import fs_offline_grpo as W
        import halo.data.pipeline.prompt_completion as PC
        from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
        S = W.load_offline_script(Path("/workspace")); flags = W.install_patches(S)
        row = {"prompt": "<|message_user|><|content_text|>hi<|end_message|>" + F.HEADER + "Think", "completions": [F.END_TRIPLE_TEXT + "x" + F.CLOSE_TEXT, " more thought"], "rewards": [1.0, 0.0]}
        passed = S.render_offline_grpo_row(dict(row), tokenizer=None, tools_field=None, reasoning_effort_field=None) == row
        tok = F.load_tokenizer("/code/tok"); F.assert_special_ids(tok)
        out = tokenize_offline_grpo_rows({k: [v] for k, v in row.items()}, [0], processing_class=tok, max_prompt_length=3712, max_completion_length=64,
                                         advantage_method="quantile_norm", best_completion_emphasis=0.0, eos_token_ids=frozenset([F.EOS]), drop_degenerate_groups=True)
        forced, natural = out["completion_input_ids"]
        rep["patches"] = dict(flags, close_is_fs=PC._close_completions is F.no_eos_close_completions, passthrough=passed,
                              forced_template_exact=forced[:3] == F.END_TRIPLE and forced[-2:] == F.CLOSE_IDS, natural_no_eos=F.EOS not in natural and F.END not in natural)
        rep["patches"]["ok"] = all(rep["patches"].values())
    except Exception as e:  # noqa: BLE001
        rep["patches"] = {"ok": False, "error": repr(e)[:300]}
    # (4) config parse for every arm
    rep["config_parse"] = {}
    for a, f in ARMS.items():
        try:
            (sa, cfg, mc, pa), popped = W.parse_config(f"/code/configs/{f}")
            pgf, mpl = CFG_OBJECTIVE.get(a, ("reinforce", 3712))
            rep["config_parse"][a] = {"ok": cfg.policy_gradient_formulation == pgf and cfg.max_prompt_length == mpl and mc.lora_r == 16,
                                      "popped": popped, "max_completion_length": cfg.max_completion_length}
        except Exception as e:  # noqa: BLE001
            rep["config_parse"][a] = {"ok": False, "error": repr(e)[:300]}
    # (5) grpo50 adapter on the volume
    import fs_stage as G
    rep["grpo50_adapter"] = G.check_adapter_dir(GRPO50_ADAPTER)
    # (5b) REAL key names: ckpt-50's lora tensors vs Inkling-2-Mini's module names (meta device, Halo's class resolution, config from the volume's HF cache at the pinned revision)
    try:
        import adapter_keycheck as K
        try:
            rep["adapter_keycheck"] = K.check(GRPO50_ADAPTER, "thinkingmachines/Inkling-2-Mini", revision=REVISION); rep["adapter_keycheck"]["config_source"] = f"hf cache rev {REVISION}"
        except OSError as e:
            rep["adapter_keycheck"] = K.check(GRPO50_ADAPTER, "/code/tok"); rep["adapter_keycheck"]["config_source"] = f"/code/tok (hf cache failed: {repr(e)[:120]})"
    except Exception as e:  # noqa: BLE001
        rep["adapter_keycheck"] = {"ok": False, "error": repr(e)[:400]}
    # stage twin (pure python body on fake commands)
    import tempfile
    work = tempfile.mkdtemp(prefix="pf_fs_")
    rep["stage_twin"] = G.stage_twin(f"/code/configs/{ARMS[arm]}", work + "/twin", "/code/fs_offline_grpo.py")
    # (6) tiny trainer through the wrapper
    os.environ.update(PIVOT_REPO_ROOT="/workspace", PIVOT_MODAL_DIR="/code", PIVOT_TOKDIR="/code/tok", FS_CFG_DIR="/code/configs",
                      PIVOT_GATE_CFG="/workspace/competition/configs/grpo_health_gate_pivot.yaml")
    import run_tiny_fs_grpo as R
    rep["tiny_trainer"] = R.main(work=work + "/tiny", arm=arm, steps=1, accum=1, n_groups=2, max_len=256, timeout=360,
                                 dataset=ds_img if rep["dataset"]["present"] else None)
    rep["ok"] = preflight_ok(rep, arm)
    return rep


def gpu_stage_body(launch: float, arm: str, expect_sha: str, expect_rows: int, volume=None) -> dict:
    """SKELETON, NOT LAUNCHED. The GPU stage: fs_stage.run_fs with the wrapper on the arm's config."""
    assert FS_LAUNCH_APPROVED, "forced-stop training is not approved: FS_LAUNCH_APPROVED is False"
    sys.path[:0] = ["/code", "/workspace/competition/interp_env"]
    import fs_stage as G
    key = dkey(arm); ds = DATA_IMG[key]
    t_fn, dl = stage_limits(key)
    frozen_sha, frozen_rows = require_expect(key)
    assert (expect_sha, expect_rows) == (frozen_sha, frozen_rows), "dataset sha/rows passed by the entrypoint != the frozen ones"
    return G.run_fs(launch, t_fn, dl, gate_cfg=GATE_IMG, data=ds, cfg_src=f"/code/configs/{ARMS[arm]}", cfg_dst="/workspace/fs_run.yaml", out_dir=f"/mnt/halo/pivot/fs_{arm}",
                    ckpt=f"/mnt/halo/checkpoints/interp-pivot-fs-{arm}-lora", wrapper="/code/fs_offline_grpo.py", volume=volume, expect_sha=frozen_sha,
                    expect_rows=frozen_rows, init_adapter=GRPO50_ADAPTER if arm in INIT_ARMS else None)


try:
    import modal
except ImportError:
    modal = None
# round2/pivot/modal/ is a plain folder: run from round2/pivot it imports as an empty namespace package, which is not the Modal client.
_HAVE_MODAL = modal is not None and hasattr(modal, "App") and hasattr(modal, "Image")
app = None
if _HAVE_MODAL:   # module (global) scope: Modal requires @app.function at global scope
    image = (modal.Image.from_registry(IMAGE_REF).entrypoint([])
             .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_CACHE": "/mnt/halo/hf/hub", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                   "CUDA_DEVICE_MAX_CONNECTIONS": "1", "TOKENIZERS_PARALLELISM": "false", "WANDB_DISABLED": "true", "WANDB_MODE": "disabled", "TMPDIR": "/mnt/halo/tmp"})
             .add_local_dir(str(REPO / "halo"), "/workspace/halo", copy=True, ignore=["**/__pycache__", "**/.ruff_cache", "**/*.pyc"])
             .add_local_dir(str(REPO / "scripts"), "/workspace/scripts", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
             .add_local_dir(str(REPO / "competition"), "/workspace/competition", copy=True, ignore=["**/__pycache__", "**/*.pyc", "interp_env/tests"])
             .add_local_file(str(PIVOT / "configs" / "grpo_health_gate_pivot.yaml"), "/workspace/competition/configs/grpo_health_gate_pivot.yaml", copy=True)
             .add_local_file(str(PIVOT / "modal" / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
             .add_local_file(str(PIVOT / "modal" / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
             .add_local_file(str(PIVOT / "grpo" / "grpo_callbacks.py"), "/code/grpo_callbacks.py", copy=True)
             .add_local_file(str(PIVOT / "grpo" / "run_tiny_offline_grpo.py"), "/code/run_tiny_offline_grpo.py", copy=True)
             .add_local_file(str(HERE / "configs" / "fs_health_gate.yaml"), GATE_IMG, copy=True)
             .add_local_dir(str(HERE / "fixtures"), "/code/fixtures", copy=True))
    for loc, img in mounted_files().items():
        image = image.add_local_file(loc, img, copy=True)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    app = modal.App("pivot-fs-train")
    KW = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW)
    def preflight_fs(expect: dict, arm: str) -> dict:
        return preflight_body(expect, arm)

    @app.function(gpu="H200", timeout=T_FN, **KW)
    def remote_fs_train(launch: float, arm: str, expect_sha: str, expect_rows: int) -> dict:
        for d in ("tmp", "checkpoints", "hf/datasets"):
            Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
        res = gpu_stage_body(launch, arm, expect_sha, expect_rows, volume=volume); volume.commit(); return res

    @app.function(gpu="H200", timeout=T_FN_C, **KW)
    def remote_fs_train_c(launch: float, arm: str, expect_sha: str, expect_rows: int) -> dict:
        for d in ("tmp", "checkpoints", "hf/datasets"):
            Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
        res = gpu_stage_body(launch, arm, expect_sha, expect_rows, volume=volume); volume.commit(); return res

    @app.function(gpu="H200", timeout=T_FN_A2, **KW)
    def remote_fs_train_a2(launch: float, arm: str, expect_sha: str, expect_rows: int) -> dict:
        for d in ("tmp", "checkpoints", "hf/datasets"):
            Path("/mnt/halo", d).mkdir(parents=True, exist_ok=True)
        res = gpu_stage_body(launch, arm, expect_sha, expect_rows, volume=volume); volume.commit(); return res

    @app.local_entrypoint()
    def preflight_main(arm: str = "base"):
        rep = preflight_fs.remote(local_shas(), arm)
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"):
            sys.exit(1)

    @app.local_entrypoint()
    def main(arm: str = "grpo50"):
        if not FS_LAUNCH_APPROVED:
            raise SystemExit("forced-stop training NOT approved (FS_LAUNCH_APPROVED is False). Not spawning.")
        key = dkey(arm)
        dl_env = float(os.environ.get("PIVOT_DEADLINE_S", "0")); want = DL_C if key == "combined" else DL
        if key == "a2": want = DL_A2
        assert dl_env == want, f"launcher deadline {dl_env} != hard-coded {want} for arm {arm}"
        import hashlib
        frozen = require_expect(key)
        sha = hashlib.sha256(open(DATA_LOCAL[key], "rb").read()).hexdigest(); rows = sum(1 for _ in open(DATA_LOCAL[key]))
        assert (sha, rows) == frozen, f"local dataset {DATA_LOCAL[key]} sha/rows {sha[:16]}/{rows} != frozen {frozen[0][:16]}/{frozen[1]}"
        launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0"))
        fn = {"combined": remote_fs_train_c, "a2": remote_fs_train_a2}.get(key, remote_fs_train)
        call = fn.spawn(launch, arm, sha, rows)
        print(f"[pivot] spawned fs_train arm={arm} call_id {call.object_id}", flush=True)



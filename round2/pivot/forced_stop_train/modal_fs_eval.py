"""Forced-stop round, multi-adapter eval on Modal (app `pivot-fs-eval`), one H200 per kind, one model load per launch. WRITTEN ONLY: not launched.
  dev      30 dev L3-full items (seeds 20000-20029); arms ckpt50 / grpo50 / combined50; picks the screened adapter (DEV_PICK.json, written by the pick rule).
           Timeout 1,810 s: one 30-item chunk ~468 s/pass x 1.063 adapter = 498 s x 3 + 76 s load = 1,570 s x 1.15 = 1,805 -> 1,810; worst (1810+100) x 0.001414 = $2.70.
  screen1  preregistered screen, launch_1 (seeds 400120-400219), arms ckpt50 + the dev pick.   screen2  launch_2 (400220-400319), same arms.
           Timeout 3,610 s: 2 adapter passes x 3 chunks (<=34): 1,534 s/pass x 2 + 76 = 3,144 x 1.15 = 3,616; the measured screen ran ~8% under the
           model (1,393 s/adapter pass), so 3,610 leaves ~27% over measured; worst (3610+100) x 0.001414 = $5.2459 <= $5.25.
  screen_a2  arm A2's confirmation screen (grpo_a2/PREREG_GRPO_A2.md section 5 + amendment 1): launch_1 seeds, arms base / ckpt50 / the A2 dev pick
           (DEV_PICK_a2.json) in one load; a null pick (STOP) refuses the launch. Timeout 5,410 s (3 passes); worst (5410+100) x 0.001414 = $7.79.
  ship300_1..3  the ship decision (ship300/PREREG_SHIP300.md section 3): block 1/2/3 of ship300/out/ship300_seeds.json (100 L3-full seeds each),
           arms ckpt50 + a2_s40 (checkpoint-40, never resolve_last) in one load. Timeout 3,300 s: 2 passes x 3 chunks at the measured 1,393 s/pass + 76 s
           load = 2,862 x 1.15 = 3,291 -> 3,300; worst (3300+100) x 0.001414 = $4.81 each, $14.43 for the three.
  ship300_1r  block 1 re-run (ship300/PREREG_SHIP300.md Amendment 1): ship300_1's items, arms and sampling, own out dir; timeout 4,000 s,
           worst (4000+100) x 0.001414 = $5.7974 <= $5.80.
Spend guards: per-kind function timeout; launcher deadline (PIVOT_DEADLINE_S must equal the kind's literal); in-container Guard hard-exits at deadline_end + 5 s.
Usage (only after approval):  modal run modal_fs_eval.py::preflight_main --kind dev   /   modal run modal_fs_eval.py::main --kind dev
modal is optional at import: without it (or with round2/pivot/modal shadowing it as a namespace package) `app` is None and the pure helpers still import."""
import hashlib, json, os, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; PIVOT = HERE.parent; MODAL_DIR = PIVOT / "modal"
STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": "/tmp"}
IMAGE_REF = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RATE = 0.001414                                        # H200 $/s
OVERHEAD_S = 100                                       # per-launch boot/teardown allowance in the worst-case price
KINDS = {                                              # timeout literal (also hard-coded in each GPU decorator), deadline = timeout - 12, worst-case $ cap
    "dev": {"timeout": 1810, "deadline": 1798, "cap_usd": 2.70},
    "dev60": {"timeout": 2190, "deadline": 2178, "cap_usd": 3.24},
    "dev3": {"timeout": 3040, "deadline": 3028, "cap_usd": 4.44},   # round 3: ckpt50 + grpo_r2 + ansstop50 on 20000-20059: 3 arms x (470 + 390 s) + 56 s load = 2,636 x 1.15 = 3,031 -> 3,040; worst (3040+100) x 0.001414 = $4.44   # fix50 vs ckpt50 on 20000-20059: 2 chunks x 2 arms x ~460 s + 56 s load = 1,896 x 1.15 = 2,180 -> 2,190; worst (2190+100) x 0.001414 = $3.238
    "dev60r2": {"timeout": 2190, "deadline": 2178, "cap_usd": 3.24},   # ckpt50 vs grpo_r2 on 20000-20059: same shape and price as dev60
    "dev60a2": {"timeout": 3040, "deadline": 3028, "cap_usd": 4.44},   # arm A2 (grpo_a2/PREREG_GRPO_A2.md section 5): ckpt50 + a2_s20 + a2_s40, one load: dev3's shape and price
    "screen1": {"timeout": 3610, "deadline": 3598, "cap_usd": 5.25},
    "screen2": {"timeout": 3610, "deadline": 3598, "cap_usd": 5.25},
    "screen_a2": {"timeout": 5410, "deadline": 5398, "cap_usd": 7.79},
    "ship300_1": {"timeout": 3300, "deadline": 3288, "cap_usd": 4.81},
    "ship300_2": {"timeout": 3300, "deadline": 3288, "cap_usd": 4.81},
    "ship300_3": {"timeout": 3300, "deadline": 3288, "cap_usd": 4.81},
    "ship300_1r": {"timeout": 4000, "deadline": 3988, "cap_usd": 5.80},
}
SCREEN_LAUNCH = {"screen1": "launch_1", "screen2": "launch_2", "screen_a2": "launch_1"}
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
GRPO50 = "/mnt/halo/checkpoints/interp-pivot-fs-grpo50-lora"
COMB50 = "/mnt/halo/checkpoints/interp-pivot-fs-combined50-lora"
FIX50 = "/mnt/halo/checkpoints/interp-pivot-fs-fix50-lora"
GRPOR2 = "/mnt/halo/checkpoints/interp-pivot-fs-grpo_r2-lora"
ANSSTOP50 = "/mnt/halo/checkpoints/interp-pivot-fs-ansstop50-lora"
GRPOA2 = "/mnt/halo/checkpoints/interp-pivot-fs-grpo_a2-lora"
PICK_ROOTS = {"grpo50": GRPO50, "combined50": COMB50, "fix50": FIX50, "grpo_r2": GRPOR2, "ansstop50": ANSSTOP50, "a2_s20": GRPOA2, "a2_s40": GRPOA2}
PICK_STEP = {"a2_s20": 20, "a2_s40": 40}               # a by-step candidate is bound to its own checkpoint, never resolve_last
BASE_ARM = "base"                                      # the adapter-free arm: (BASE_ARM, None) runs inside disable_adapter()
SEEDS_IMG = "/code/fs_seeds.json"
PICK_IMG = "/code/dev_pick.json"
SEEDS_LOCAL = HERE / "out" / "fresh_screen_seeds_400120_n200.json"
PICK_LOCAL = HERE / "out" / "DEV_PICK.json"
PICK_A2_IMG = "/code/dev_pick_a2.json"
PICK_A2_LOCAL = HERE / "out" / "DEV_PICK_a2.json"
SHIP_KINDS = {"ship300_1": "1", "ship300_2": "2", "ship300_3": "3", "ship300_1r": "1"}   # kind -> block of the ship seed file
SHIP_SEEDS_IMG = "/code/ship300_seeds.json"
SHIP_SEEDS_LOCAL = PIVOT / "ship300" / "out" / "ship300_seeds.json"
SHIP_RANGE = (360000, 399999)                          # inclusive; the ship seeds never touch the screens or the dev/heldout block
SHIP_BLOCK_N = 100
SCREEN_RANGE = (400120, 400319)
RESERVED_RANGE = (400000, 400119)                      # screened 400000-400099 + spares 400100-400119
OUT_ROOT = "/mnt/halo/pivot/fs_eval"
PATHS = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]
EXPECT_CHUNKS = {"dev": 1, "dev60": 2, "dev60r2": 2, "dev3": 2, "dev60a2": 2, "screen1": 3, "screen2": 3, "screen_a2": 3,
                 "ship300_1": 3, "ship300_2": 3, "ship300_3": 3, "ship300_1r": 3}
DEV60_SEEDS = list(range(20000, 20060))   # HELDOUT 20000-20099 (excluded by every training builder); never 400000+


def worst_cost(kind):
    return (KINDS[kind]["timeout"] + OVERHEAD_S) * RATE


def launch_seeds(path, launch_key):
    """Seed list of one screen launch, after the preregistered checks: launch_sha256[i] == sha256(json.dumps(list)), every seed in 400120-400319,
    none in 400000-400119, the two launches disjoint."""
    d = json.load(open(path)); keys = ["launch_1", "launch_2"]; i = keys.index(launch_key)
    seeds = d["launches"][launch_key]
    assert hashlib.sha256(json.dumps(seeds).encode()).hexdigest() == d["launch_sha256"][i], f"{launch_key}: seed list sha mismatch"
    assert all(SCREEN_RANGE[0] <= s <= SCREEN_RANGE[1] for s in seeds), f"{launch_key}: seed outside {SCREEN_RANGE}"
    assert not any(RESERVED_RANGE[0] <= s <= RESERVED_RANGE[1] for s in seeds), f"{launch_key}: seed inside reserved {RESERVED_RANGE}"
    assert len(set(seeds)) == len(seeds) and not set(seeds) & set(d["launches"][keys[1 - i]]), f"{launch_key}: duplicate seeds or overlap with the other launch"
    return seeds


def ship_block_seeds(path, block):
    """Seed list of one ship block after the preregistered checks: sha256 of the whole list and of every block match, the blocks are the list
    in order, each holds exactly SHIP_BLOCK_N seeds in SHIP_RANGE, none in the screens/reserved 400000-400319 or in 20000-20099."""
    d = json.load(open(path)); seeds = d["seeds"]; keys = [str(i + 1) for i in range(len(d["blocks"]))]
    assert hashlib.sha256(json.dumps(seeds).encode()).hexdigest() == d["sha256"], "ship seeds: list sha mismatch"
    assert sorted(d["blocks"]) == keys and len(d["block_sha256"]) == len(keys), "ship seeds: block keys / block_sha256 malformed"
    for i, k in enumerate(keys):
        b = d["blocks"][k]
        assert hashlib.sha256(json.dumps(b).encode()).hexdigest() == d["block_sha256"][i], f"ship block {k}: sha mismatch"
        assert len(b) == SHIP_BLOCK_N, f"ship block {k}: {len(b)} seeds, want {SHIP_BLOCK_N}"
    assert [s for k in keys for s in d["blocks"][k]] == seeds and len(set(seeds)) == len(seeds), "ship seeds: blocks are not the list in order, or duplicates"
    assert all(SHIP_RANGE[0] <= s <= SHIP_RANGE[1] for s in seeds), f"ship seeds: seed outside {SHIP_RANGE}"
    assert not any(RESERVED_RANGE[0] <= s <= SCREEN_RANGE[1] or 20000 <= s <= 20099 for s in seeds), "ship seeds: seed inside 400000-400319 or 20000-20099"
    return d["blocks"][str(block)]


def ship_seed_report(path):
    """Preflight's view of the ship seed file: the shas and whether every block passes ship_block_seeds."""
    try:
        d = json.load(open(path)); [ship_block_seeds(path, b) for b in SHIP_KINDS.values()]
        return {"ok": True, "sha256": d["sha256"], "block_sha256": d["block_sha256"], "n": len(d["seeds"])}
    except Exception as e:
        return {"ok": False, "error": repr(e)[:300]}


def l3_full_items(seeds):
    import build_ladder as bl
    its = []
    for s in seeds:
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


def screen_items(kind, path=SEEDS_IMG):
    import build_ladder as bl
    its = []
    for s in launch_seeds(path, SCREEN_LAUNCH[kind]):
        it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
    return its


def kind_items(kind, seeds_path=SEEDS_IMG, ship_seeds_path=None):
    if kind in SHIP_KINDS:
        return l3_full_items(ship_block_seeds(ship_seeds_path or SHIP_SEEDS_IMG, SHIP_KINDS[kind]))
    if kind == "dev":
        import pivot_stage_eval as E
        return E.l3_items()
    if kind in ("dev60", "dev60r2", "dev3") or kind == "dev60a2":
        import build_ladder as bl
        its = []
        for s in DEV60_SEEDS:
            it = bl.l3_item(s, "full"); it["id"] = f"L3-full-{s}"; its.append(it)
        return its
    return screen_items(kind, seeds_path)


def resolve_last_checkpoint(root):
    """The checkpoint-N subdir of root with the largest N that holds adapter_config.json, or None."""
    rx = re.compile(r"^checkpoint-(\d+)$"); best = None
    try: names = os.listdir(root)
    except OSError: return None
    for n in names:
        m = rx.match(n)
        if m and os.path.isfile(os.path.join(root, n, "adapter_config.json")) and (best is None or int(m.group(1)) > best[0]): best = (int(m.group(1)), os.path.join(root, n))
    return best[1] if best else None


def read_pick_doc(path):
    """The dev pick file's dict; refuses a missing file, a null pick (the rule said STOP), an unknown pick or a missing rule_commit.
    Needs no volume, so the launcher runs it before spawning."""
    if not os.path.isfile(path): raise FileNotFoundError(f"dev pick file {path} missing: run the dev kind and write its pick file before a screen launch")
    d = json.load(open(path)); pick = d.get("pick")
    if pick is None: raise ValueError(f"dev pick file {path} has pick null (verdict {d.get('verdict')!r}): the pick rule said STOP, there is nothing to screen")
    if pick not in PICK_ROOTS: raise ValueError(f"dev pick {pick!r} not in {sorted(PICK_ROOTS)}")
    if not d.get("rule_commit"): raise ValueError("dev pick file has no rule_commit")
    return d


def read_pick(path=PICK_IMG):
    """(pick, adapter_dir) from the dev pick file (read_pick_doc's refusals), plus: an adapter_dir outside the pick's run, or a by-step
    pick (PICK_STEP) whose adapter_dir is not its own checkpoint-N, is refused."""
    d = read_pick_doc(path); pick = d["pick"]
    root = PICK_ROOTS[pick]; ad = d.get("adapter_dir") or ""
    resolved = ad if os.path.isfile(os.path.join(ad, "adapter_config.json")) else None
    if os.path.normpath(ad) == os.path.normpath(root): resolved = resolve_last_checkpoint(root)
    if not resolved or os.path.normpath(os.path.dirname(resolved)) != os.path.normpath(root):
        raise ValueError(f"dev pick adapter_dir {ad!r} is not a checkpoint of {root}")
    if pick in PICK_STEP and os.path.basename(os.path.normpath(resolved)) != f"checkpoint-{PICK_STEP[pick]}":
        raise ValueError(f"dev pick {pick!r} must be {root}/checkpoint-{PICK_STEP[pick]}, got adapter_dir {ad!r}")
    return pick, resolved


def kind_arms(kind, pick_path=None):
    if kind == "dev":
        return [("ckpt50", CKPT50), ("grpo50", resolve_last_checkpoint(GRPO50)), ("combined50", resolve_last_checkpoint(COMB50))]
    if kind == "dev60":
        return [("ckpt50", CKPT50), ("fix50", resolve_last_checkpoint(FIX50))]
    if kind == "dev60r2":
        return [("ckpt50", CKPT50), ("grpo_r2", resolve_last_checkpoint(GRPOR2))]
    if kind == "dev3":
        return [("ckpt50", CKPT50), ("grpo_r2", resolve_last_checkpoint(GRPOR2)), ("ansstop50", resolve_last_checkpoint(ANSSTOP50))]
    if kind == "dev60a2":                                # the prereg's two candidates by step, never resolve_last
        return [("ckpt50", CKPT50), ("a2_s20", f"{GRPOA2}/checkpoint-20"), ("a2_s40", f"{GRPOA2}/checkpoint-40")]
    if kind in SHIP_KINDS:                               # the prereg's two candidates by step, never resolve_last
        return [("ckpt50", CKPT50), ("a2_s40", f"{GRPOA2}/checkpoint-40")]
    if kind == "screen_a2":
        pick, ad = read_pick(pick_path or PICK_A2_IMG)
        return [(BASE_ARM, None), ("ckpt50", CKPT50), (pick, ad)]
    pick, ad = read_pick(pick_path or PICK_IMG)
    return [("ckpt50", CKPT50), (pick, ad)]


def adapter_config_ok(adapter_dir):
    try: c = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    except (OSError, ValueError, TypeError) as e: return {"ok": False, "error": repr(e)[:200]}
    st = os.path.isfile(os.path.join(adapter_dir, "adapter_model.safetensors"))
    return {"ok": c.get("r") == 16 and c.get("lora_alpha") == 32 and st, "r": c.get("r"), "alpha": c.get("lora_alpha"), "safetensors": st, "base": c.get("base_model_name_or_path")}


def arms_report(arms):
    """({arm: check}, ok) for an ordered arm list: every adapter arm's config and non-zero, distinct lora_B fingerprint; (BASE_ARM, None) is the
    adapter-free arm and needs no files, any other None is a missing checkpoint."""
    import fs_eval_stage as S
    ad_arms = [(n, d) for n, d in arms if not (n == BASE_ARM and d is None)]; fps = {}
    rep = {n: {"adapter_dir": d, **(adapter_config_ok(d) if d else {"ok": False, "error": "no checkpoint with adapter_config.json"})} for n, d in ad_arms}
    rep.update({n: {"adapter_dir": None, "ok": True, "base": "disable_adapter"} for n, d in arms if (n, d) not in ad_arms})
    for n, d in ad_arms:
        if rep[n]["ok"]: fps[n], rep[n]["lora_B_tensors"] = S.file_fingerprint(d); rep[n]["lora_B_abs_sum"] = fps[n]
    ok = all(a["ok"] for a in rep.values()) and len(rep) == len(arms) and len(fps) == len(ad_arms) and all(v > 0 for v in fps.values()) and not S._duplicates(fps)
    return rep, ok


def _parse(kind):
    assert kind in KINDS, f"kind {kind!r} not in {sorted(KINDS)}"
    assert float(os.environ.get("PIVOT_DEADLINE_S", "0")) == KINDS[kind]["deadline"], "launcher deadline != hard-coded deadline"
    return KINDS[kind]["deadline"]


def gpu_body(kind, launch, fn_timeout, volume):
    """Container body of every GPU kind: Guard around fs_eval_stage.run_multi."""
    sys.path[:0] = PATHS
    import fs_eval_stage as S, pivot_modal_lib as L
    dl = KINDS[kind]["deadline"]; assert fn_timeout == KINDS[kind]["timeout"], "decorator timeout != KINDS literal"
    deadline_end = min(launch + dl - 12, time.time() + fn_timeout - 12)
    guard = L.Guard(volume, deadline_end).start()        # hard-exits the container at deadline_end + 5 s
    try: return S.run_multi(launch, fn_timeout, dl, volume, kind_items(kind), kind_arms(kind), out_root=OUT_ROOT, kind=kind)
    finally: guard.close()


def preflight_body(kind, dl):
    """CPU twin of a GPU kind on the same image/volume. Reports, never raises."""
    sys.path[:0] = PATHS
    import tempfile, traceback
    import pivot_modal_lib as L, import_closure as IC
    rep = L.preflight_report(["numpy", "torch", "transformers", "peft", "safetensors", "toy", "scorer", "build_ladder", "ladder_score", "second_pass", "run_eval",
                              "pivot_stage_eval", "fs_eval_stage", "screen_gate", "pivot_modal_lib", "import_closure"],
                             extra_paths=["/code/fs_eval_stage.py", "/code/screen_gate.py", SEEDS_IMG, "/code/tok/tokenizer.json"]
                             + ([] if kind.startswith("dev") else [SHIP_SEEDS_IMG] if kind in SHIP_KINDS else [PICK_A2_IMG if kind == "screen_a2" else PICK_IMG]))
    rep["kind"] = kind; rep["args"] = {"dl": dl, "match": kind in KINDS and dl == KINDS[kind]["deadline"]}
    if kind in SHIP_KINDS: rep["ship_seeds"] = ship_seed_report(SHIP_SEEDS_IMG)
    try:
        import pivot_stage_eval as E, fs_eval_stage as S
        items = kind_items(kind)
        rep["items"] = {"n": len(items), "first": items[0]["id"], "last": items[-1]["id"], "seed_checks": not kind.startswith("dev")}
        rep["items"]["ok"] = len(items) == {"dev": 30, "dev60": 60, "dev60r2": 60, "dev3": 60, "dev60a2": 60}.get(kind, 100)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("/code/tok", trust_remote_code=True)
        lens = [len(tok(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True, reasoning_effort=0.1), add_special_tokens=False)["input_ids"]) for it in items]
        plan = E.chunk(lens, max_b=S.MAX_B)
        rep["plan"] = {"sizes": [len(c) for c in plan], "max_len": max(lens), "max_n_L2": max(len(c) * max(lens[i] for i in c) ** 2 for c in plan)}
        rep["plan"]["ok"] = len(plan) == EXPECT_CHUNKS[kind] and max(rep["plan"]["sizes"]) <= S.MAX_B and rep["plan"]["max_n_L2"] <= E.MEM_BUDGET
    except Exception:
        rep["items"] = {"ok": False, "error": traceback.format_exc()[-600:]}; rep.setdefault("plan", {"ok": False})
    try:
        rep["arms"], rep["arms_ok"] = arms_report(kind_arms(kind))
    except Exception:
        rep["arms"] = {"error": traceback.format_exc()[-600:]}; rep["arms_ok"] = False
    try:
        import fs_eval_stage as S, pivot_stage_eval as E, pivot_real_eval_preflight as ER
        rep["import_closure"] = IC.preflight_closure(["fs_eval_stage", "pivot_stage_eval", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_eval_preflight", "screen_gate"],
                                                     list(dict.fromkeys(PATHS + sys.path)))
        rep["multi_twin"] = S.multi_twin(); rep["stage_twin"] = E.stage_twin()
        rep["real_scorer"] = ER.eval_real_preflight(tempfile.mkdtemp(prefix="pf_fs_eval_"))
    except Exception:
        rep["twins_error"] = traceback.format_exc()[-600:]
    rep["ok"] = bool(rep["ok"] and rep["args"]["match"] and rep["items"].get("ok") and rep.get("plan", {}).get("ok") and rep["arms_ok"]
                     and rep.get("import_closure", {}).get("ok") and rep.get("multi_twin", {}).get("ok") and rep.get("stage_twin", {}).get("ok") and rep.get("real_scorer", {}).get("ok")
                     and (kind not in SHIP_KINDS or rep["ship_seeds"]["ok"]))
    return rep


try:
    import modal
except ImportError:
    modal = None
# run from round2/pivot, the plain folder round2/pivot/modal imports as an empty namespace package, which is not the Modal client
HAS_MODAL = modal is not None and hasattr(modal, "App") and hasattr(modal, "Image")
app = volume = None

if HAS_MODAL:
    base_img = modal.Image.from_registry(IMAGE_REF).entrypoint([])
    image = (base_img.env(ENV)
             .add_local_dir(str(STG / "interp"), "/code/interp", copy=True, ignore=["gt_*.json", "__pycache__", "tools_r0.py"])
             .add_local_dir(str(STG / "hcr"), "/code/hcr", copy=True, ignore=["__pycache__", "*.json"])
             .add_local_dir(str(STG / "eval"), "/code/eval", copy=True, ignore=["__pycache__"])
             .add_local_dir(str(STG / "ladder"), "/code/ladder", copy=True, ignore=["__pycache__", "tok", "*.json", "*.txt", "*.md", "*.sh"])
             .add_local_file(str(STG / "round2" / "r2_second_pass.py"), "/code/round2/r2_second_pass.py", copy=True)
             .add_local_file(str(STG / "scripts" / "regress.py"), "/code/scripts/regress.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_stage_eval.py"), "/code/pivot_stage_eval.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_modal_lib.py"), "/code/pivot_modal_lib.py", copy=True)
             .add_local_file(str(PIVOT / "import_closure.py"), "/code/import_closure.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_tiny_model.py"), "/code/pivot_tiny_model.py", copy=True)
             .add_local_file(str(MODAL_DIR / "pivot_real_eval_preflight.py"), "/code/pivot_real_eval_preflight.py", copy=True)
             .add_local_file(str(HERE / "fs_eval_stage.py"), "/code/fs_eval_stage.py", copy=True)
             .add_local_file(str(HERE / "screen_gate.py"), "/code/screen_gate.py", copy=True)
             .add_local_file(str(SEEDS_LOCAL), SEEDS_IMG, copy=True)
             .add_local_dir(str(STG / "round2" / "pivot" / "tok"), "/code/tok", copy=True))   # staging copy: the repo tok has no tokenizer.json
    if PICK_LOCAL.is_file():
        image = image.add_local_file(str(PICK_LOCAL), PICK_IMG, copy=True)
    if PICK_A2_LOCAL.is_file():
        image = image.add_local_file(str(PICK_A2_LOCAL), PICK_A2_IMG, copy=True)
    if SHIP_SEEDS_LOCAL.is_file():
        image = image.add_local_file(str(SHIP_SEEDS_LOCAL), SHIP_SEEDS_IMG, copy=True)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    app = modal.App("pivot-fs-eval")
    KW0 = dict(image=image, volumes={"/mnt/halo": volume}, retries=0, max_containers=1, startup_timeout=600, scaledown_window=10)   # CPU preflight uses exactly this (no gpu)
    KW = dict(gpu="H200", **KW0)

    @app.function(timeout=1810, **KW)
    def remote_dev(launch: float) -> dict:
        return gpu_body("dev", launch, 1810, volume)

    @app.function(timeout=2190, **KW)
    def remote_dev60(launch: float) -> dict:
        return gpu_body("dev60", launch, 2190, volume)

    @app.function(timeout=2190, **KW)
    def remote_dev60r2(launch: float) -> dict:
        return gpu_body("dev60r2", launch, 2190, volume)

    @app.function(timeout=3040, **KW)
    def remote_dev3(launch: float) -> dict:
        return gpu_body("dev3", launch, 3040, volume)

    @app.function(timeout=3040, **KW)
    def remote_dev60a2(launch: float) -> dict:
        return gpu_body("dev60a2", launch, 3040, volume)

    @app.function(timeout=3610, **KW)
    def remote_screen1(launch: float) -> dict:
        return gpu_body("screen1", launch, 3610, volume)

    @app.function(timeout=3610, **KW)
    def remote_screen2(launch: float) -> dict:
        return gpu_body("screen2", launch, 3610, volume)

    @app.function(timeout=5410, **KW)
    def remote_screen_a2(launch: float) -> dict:
        return gpu_body("screen_a2", launch, 5410, volume)

    @app.function(timeout=3300, **KW)
    def remote_ship300_1(launch: float) -> dict:
        return gpu_body("ship300_1", launch, 3300, volume)

    @app.function(timeout=3300, **KW)
    def remote_ship300_2(launch: float) -> dict:
        return gpu_body("ship300_2", launch, 3300, volume)

    @app.function(timeout=3300, **KW)
    def remote_ship300_3(launch: float) -> dict:
        return gpu_body("ship300_3", launch, 3300, volume)

    @app.function(timeout=4000, **KW)
    def remote_ship300_1r(launch: float) -> dict:
        return gpu_body("ship300_1r", launch, 4000, volume)

    @app.function(timeout=420, cpu=2.0, memory=8192, **KW0)
    def preflight(kind: str, dl: int) -> dict:
        return preflight_body(kind, dl)

    @app.local_entrypoint()
    def preflight_main(kind: str = "dev"):
        rep = preflight.remote(kind, _parse(kind))
        print("PREFLIGHT_JSON " + json.dumps(rep), flush=True); print("PREFLIGHT_OK" if rep.get("ok") else "PREFLIGHT_FAIL", flush=True)
        if not rep.get("ok"): sys.exit(1)

    @app.local_entrypoint()
    def main(kind: str = "dev"):
        _parse(kind); launch = float(os.environ.get("PIVOT_LAUNCH_TS", "0"))
        if kind == "screen_a2": read_pick_doc(PICK_A2_LOCAL)          # raises on a missing file or a null (STOP) pick before anything is spawned
        if kind in SHIP_KINDS: ship_block_seeds(SHIP_SEEDS_LOCAL, SHIP_KINDS[kind])   # raises on a missing or tampered seed file before anything is spawned
        fn = {"dev": remote_dev, "dev60": remote_dev60, "dev60r2": remote_dev60r2, "dev3": remote_dev3, "dev60a2": remote_dev60a2, "screen1": remote_screen1,
              "screen2": remote_screen2, "screen_a2": remote_screen_a2, "ship300_1": remote_ship300_1, "ship300_2": remote_ship300_2,
              "ship300_3": remote_ship300_3, "ship300_1r": remote_ship300_1r}[kind]
        call = fn.spawn(launch)
        print(f"[pivot] spawned fs_eval kind={kind} call_id {call.object_id}", flush=True)

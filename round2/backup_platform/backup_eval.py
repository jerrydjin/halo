#!/usr/bin/env python3
"""Container / local entrypoint for the backup-platform eval (Baseten Training Jobs, or a packed image).
Mirrors modal_pivot_eval.py: same stages, timeouts, deadlines, and pivot_stage_eval bodies.
A NullVolume stands in for modal.Volume.commit(). An in-container watchdog os._exit(2)s at deadline+5.
Does not talk to Baseten, Modal, or the network itself. GPU load happens only inside pivot_stage_eval.run_*."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS_PATH = HERE / "pins.json"
STAGES = {"e0": (640, 620), "e1": (3000, 2980), "e2": (3300, 3280), "e3": (300, 280)}
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BASE_COMMIT = "12fac07e14228bdd873c2dd06283f4f0325bb36f"
CKPT_REL = "checkpoints/interp-pivot-mini-lora"


class NullVolume:
    """pivot_stage_eval calls volume.commit() after writing result.json; on a filesystem that is a no-op.
    If BT_CHECKPOINT_DIR is set, also copy the latest result tree there so Baseten can sync it."""

    def commit(self):
        dest = os.environ.get("BT_CHECKPOINT_DIR")
        src = os.environ.get("BACKUP_OUT_ROOT")
        if not dest or not src or not os.path.isdir(src):
            return
        try:
            import shutil
            Path(dest).mkdir(parents=True, exist_ok=True)
            for root, dirs, files in os.walk(src):
                rel = os.path.relpath(root, src)
                target = Path(dest) / rel
                target.mkdir(parents=True, exist_ok=True)
                for fn in files:
                    shutil.copy2(os.path.join(root, fn), target / fn)
        except Exception as e:
            print("[backup] checkpoint sync failed", type(e).__name__, flush=True)


def _code_roots():
    """Prefer /code (image layout), then this file's pack, then the repo + staging trees."""
    roots = []
    for base in (Path("/code"), HERE, HERE.parent):
        if (base / "pivot_stage_eval.py").exists() or (base / "eval").is_dir() or (base / "interp").is_dir():
            roots.append(base)
    repo = HERE.parents[1] if (HERE.parent.name == "round2") else None
    staging = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
    if repo:
        roots.append(repo)
    if staging.is_dir():
        roots.append(staging)
    paths = []
    for b in roots:
        for rel in ("", "eval", "scripts", "interp", "ladder", "round2", "hcr", "round2/pivot", "round2/pivot/modal"):
            p = b / rel if rel else b
            if p.is_dir() and str(p) not in paths:
                paths.append(str(p))
    # modal_pivot_eval.py lives next to pivot_stage_eval in the Modal image; a pack copies pivot_stage_eval here.
    modal = HERE.parent / "pivot" / "modal"
    if modal.is_dir() and str(modal) not in paths:
        paths.append(str(modal))
    return paths


def _setup_path():
    for p in reversed(_code_roots()):
        if p not in sys.path:
            sys.path.insert(0, p)


def pins():
    return json.loads(PINS_PATH.read_text()) if PINS_PATH.exists() else {}


def parse_args(env=None):
    env = os.environ if env is None else env
    stage = env.get("PIVOT_STAGE", "")
    assert stage in STAGES, "PIVOT_STAGE must be e0|e1|e2|e3"
    dl = float(env.get("PIVOT_DEADLINE_S", "0"))
    assert dl == STAGES[stage][1], "launcher deadline != hard-coded deadline"
    arm = env.get("PIVOT_ARM", "base")
    seed = int(env.get("PIVOT_SEED", "0"))
    assert arm in ("base", "adapter") and 0 <= seed <= 2
    launch = float(env.get("PIVOT_LAUNCH_TS", "0") or 0)
    return stage, launch, arm, seed, STAGES[stage]


def data_root():
    return Path(os.environ.get("BACKUP_DATA_ROOT", "/mnt/halo"))


def revision_ok(root: Path):
    """Require the pinned Mini revision to be present locally (HF cache or BACKUP_MODEL_DIR). No Hub fetch."""
    override = os.environ.get("BACKUP_MODEL_DIR")
    if override and Path(override).is_dir() and any(Path(override).iterdir()):
        return {"ok": True, "how": "BACKUP_MODEL_DIR", "path": override}
    hub = root / "hf" / "hub" / "models--thinkingmachines--Inkling-2-Mini"
    # refs/snapshots/<rev> or refs containing the full sha
    hits = []
    if hub.is_dir():
        for p in hub.rglob("*"):
            if MODEL_REV in p.as_posix():
                hits.append(str(p))
                if len(hits) >= 3:
                    break
    return {"ok": bool(hits), "how": "hf_cache", "hits": hits[:3], "hub": str(hub)}


def adapter_present(root: Path):
    ckpt = root / CKPT_REL
    found = sorted(ckpt.rglob("adapter_config.json")) if ckpt.exists() else []
    return {"ok": bool(found), "path": str(found[-1].parent) if found else str(ckpt)}


def start_watchdog(deadline_end, grace=5.0):
    import threading

    def dog():
        while True:
            if time.time() >= deadline_end + grace:
                print("[backup] in-container watchdog: deadline exceeded, exiting", flush=True)
                os._exit(2)
            time.sleep(2)
    threading.Thread(target=dog, daemon=True).start()


def run_stage(stage, launch, arm, seed, timeouts, volume=None):
    """Call the same bodies Modal calls. Import is deferred so preflight can parse this file without GPU stacks."""
    _setup_path()
    import pivot_stage_eval as E
    fn_timeout, dl = timeouts
    if launch <= 0:
        launch = time.time()
    root = data_root()
    os.environ.setdefault("BACKUP_OUT_ROOT", str(root / "pivot" / "eval"))
    os.environ.setdefault("HF_HOME", str(root / "hf"))
    # pivot_stage_eval hard-codes CKPT = /mnt/halo/checkpoints/interp-pivot-mini-lora.
    # If the data root is not /mnt/halo, symlink the trees (no copy of weights).
    want = Path("/mnt/halo")
    if root.resolve() != want.resolve():
        want.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoints", "hf", "pivot"):
            src, dst = root / name, want / name
            if src.exists() and not dst.exists():
                try:
                    dst.symlink_to(src, target_is_directory=True)
                except OSError:
                    pass
    vol = volume if volume is not None else NullVolume()
    start_watchdog(launch + dl)
    if stage == "e0":
        return E.run_l3("e0", ["adapter"], [0], 0.0, launch, fn_timeout, dl, vol)
    if stage == "e1":
        return E.run_l3("e1", ["base", "adapter"], [0, 1, 2], 1.0, launch, fn_timeout, dl, vol)
    if stage == "e2":
        return E.run_full(arm, seed, launch, fn_timeout, dl, vol)
    if stage == "e3":
        return E.run_regress(launch, fn_timeout, dl, vol)
    raise AssertionError(stage)


def main():
    stage, launch, arm, seed, timeouts = parse_args()
    root = data_root()
    rev = revision_ok(root)
    ad = adapter_present(root)
    print("BACKUP_PINS", json.dumps({"stage": stage, "arm": arm, "seed": seed, "revision": rev, "adapter": ad, "data_root": str(root)}), flush=True)
    if not rev["ok"]:
        print("REFUSED: pinned Mini revision not found locally; refusing to hit the Hub", flush=True)
        sys.exit(3)
    if stage in ("e0", "e1", "e3") or arm == "adapter":
        if not ad["ok"]:
            print("REFUSED: pivot adapter not found under", ad["path"], flush=True)
            sys.exit(3)
    if launch <= 0:
        launch = time.time()
        os.environ["PIVOT_LAUNCH_TS"] = str(launch)
    log = run_stage(stage, launch, arm, seed, timeouts)
    print("BACKUP_RESULT_JSON", json.dumps({k: log[k] for k in log if k != "rounds"}, default=str)[:4000], flush=True)
    print("BACKUP_DONE" if log.get("done") else "BACKUP_FAIL", flush=True)
    sys.exit(0 if log.get("done") else 1)


if __name__ == "__main__":
    main()

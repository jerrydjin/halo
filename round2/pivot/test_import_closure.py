#!/usr/bin/env python3
"""Local tests: every first-party import (and required data file) of each stage is on that stage's Modal image and on PATHS.
Also: vendored deps match the canonical staging copies; each stage twin exercises the real post-processing path (sample includes
contamination_check; train includes refusals + fake run; eval includes score/pair). No Modal, no GPU, no network beyond 127.0.0.1."""
import hashlib, os, shutil, sys, tempfile, types, unittest
sys.modules.setdefault('modal', types.ModuleType('modal'))
if not hasattr(sys.modules['modal'], 'Image'):
    class _C:
        def __getattr__(self, n): return lambda *a, **k: self
        def __call__(self, *a, **k): return self
    class _A:
        def __init__(self, *a, **k): pass
        def function(self, **kw):
            def d(f): f._kw = kw; return f
            return d
        def local_entrypoint(self): return lambda f: f
    sys.modules['modal'].Image = _C(); sys.modules['modal'].Volume = _C(); sys.modules['modal'].App = _A
HERE = os.path.dirname(os.path.abspath(__file__)); MD = os.path.join(HERE, "modal")
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, MD, os.path.join(ST, "interp"), os.path.join(ST, "ladder"), os.path.join(ST, "round2"),
                os.path.join(ST, "hcr"), os.path.join(ST, "scripts"), os.path.join(ST, "eval")]
import import_closure as IC
import pivot_modal_lib as L
import pivot_stage_vllm as SV, pivot_stage_train as STG, pivot_stage_eval as SE

ROOTS_VLLM = [HERE, MD, os.path.join(ST, "round2"), os.path.join(ST, "interp"), os.path.join(ST, "ladder"),
              os.path.join(ST, "hcr"), os.path.join(ST, "scripts")]
ROOTS_TRAIN = [MD, HERE, "/workspace/halo-pkg/repo", "/workspace/halo-pkg/repo/competition/interp_env"]
ROOTS_EVAL = [HERE, MD, os.path.join(ST, "round2"), os.path.join(ST, "interp"), os.path.join(ST, "ladder"),
              os.path.join(ST, "hcr"), os.path.join(ST, "scripts"), os.path.join(ST, "eval")]
PATHS_VLLM = ["/code/interp", "/code/ladder", "/code/round2", "/code/round2/pivot", "/code/round2/pivot/modal", "/code/hcr", "/code/scripts"]
PATHS_TRAIN = ["/code", "/workspace", "/workspace/competition/interp_env"]
PATHS_EVAL = ["/code", "/code/eval", "/code/scripts", "/code/interp", "/code/ladder", "/code/round2", "/code/hcr"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class T(unittest.TestCase):
    def test_deps_match_canonical(self):
        self.assertEqual(sha(os.path.join(HERE, "deps", "interp_splits.py")), sha(os.path.join(ST, "scripts", "interp_splits.py")))
        self.assertEqual(sha(os.path.join(HERE, "deps", "items.json")), sha(os.path.join(ST, "ladder", "items.json")))

    def test_vllm_image_covers_closure_and_data(self):
        r = IC.coverage(["pivot_stage_vllm", "pivot_seeds", "pivot_filter", "pivot_modal_lib"], ROOTS_VLLM,
                        os.path.join(MD, "modal_pivot_vllm.py"), PATHS_VLLM, data=IC.VLLM_DATA)
        self.assertTrue(r["pass"], r)

    def test_train_image_covers_closure_and_data(self):
        r = IC.coverage(["pivot_stage_train", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_preflight"], ROOTS_TRAIN,
                        os.path.join(MD, "modal_pivot_train.py"), PATHS_TRAIN, data=IC.TRAIN_DATA)
        self.assertTrue(r["pass"], r)

    def test_eval_image_covers_closure(self):
        r = IC.coverage(["pivot_stage_eval", "pivot_modal_lib", "pivot_tiny_model", "pivot_real_eval_preflight"], ROOTS_EVAL,
                        os.path.join(MD, "modal_pivot_eval.py"), PATHS_EVAL, data=IC.EVAL_DATA)
        self.assertTrue(r["pass"], r)

    def test_audit_flags_a_missing_module(self):
        """If interp_splits were unmounted, the auditor must fail (regression of the S1 crash)."""
        src = open(os.path.join(MD, "modal_pivot_vllm.py")).read().replace(
            '.add_local_file(str(PIVOT / "deps" / "interp_splits.py"), "/code/scripts/interp_splits.py", copy=True)\n', "")
        tmp = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False); tmp.write(src); tmp.close()
        r = IC.coverage(["pivot_seeds"], ROOTS_VLLM, tmp.name, PATHS_VLLM, data=[])
        os.unlink(tmp.name)
        self.assertFalse(r["pass"])
        self.assertTrue(any(x.get("name") == "interp_splits" for x in r["unmounted"]), r)

    def test_sample_twin_runs_contamination_check(self):
        import modal_pivot_vllm as MV
        root = tempfile.mkdtemp(prefix="twin_sample_")
        twin = SV.stage_twin("sample", MV.STAGES, os.path.join(HERE, "tok"), root, 18773)
        self.assertTrue(twin["ok"], twin)
        self.assertTrue(twin["has_contamination"], twin)
        self.assertIn("prompt_collisions", twin["contamination"])
        self.assertGreater(twin["preseeded_counted"], 0)
        shutil.rmtree(root, ignore_errors=True)

    def test_probe_twin_has_gates_not_contamination(self):
        import modal_pivot_vllm as MV
        root = tempfile.mkdtemp(prefix="twin_probe_")
        twin = SV.stage_twin("probe", MV.STAGES, os.path.join(HERE, "tok"), root, 18774)
        self.assertTrue(twin["ok"], twin); self.assertTrue(twin["has_gates"]); self.assertEqual(twin["path"], "probe")
        shutil.rmtree(root, ignore_errors=True)

    def test_train_and_eval_twins(self):
        work = tempfile.mkdtemp(prefix="twin_train_")
        tr = STG.stage_twin(os.path.join(HERE, "configs", "interp-pivot-mini-lora.yaml"), work)
        self.assertTrue(tr["ok"], tr)
        ev = SE.stage_twin(); self.assertTrue(ev["ok"], ev); self.assertEqual(ev["adapter_ok"], 30)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Tests for the CPU-preflight standing rule. `modal` is stubbed (no network, no spend): we import the real modal_pivot_*.py files and run the real preflight bodies on CPU.
Checks: (1) every modal file defines preflight + preflight_main; (2) the preflight function uses exactly the same spec dict (**KW/**KW0: image, volumes, retries, startup) and no gpu,
while GPU functions use the same dict + gpu; (3) the vllm preflight body runs the REAL stage body (run_stage) against the fake server and passes its args/stage-twin checks;
(4) the PATH-fix build command picks the vllm interpreter and fails loudly when it cannot; (5) arg mismatch is detected."""
import os, re, subprocess, sys, types, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); MD = os.path.join(HERE, "modal"); ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, MD, "/workspace/halo-pkg/repo/competition/interp_env", os.path.join(ST, "ladder"), os.path.join(ST, "interp"), os.path.join(ST, "round2"), os.path.join(ST, "eval")]


class _Chain:
    def __getattr__(self, n): return lambda *a, **k: self
    def __call__(self, *a, **k): return self


class _App:
    def __init__(self, *a, **k): pass
    def function(self, **kw):
        def d(f): f._kw = kw; return f
        return d
    def local_entrypoint(self):
        return lambda f: f


fake = types.ModuleType("modal"); fake.Image = _Chain(); fake.Volume = _Chain(); fake.App = _App
sys.modules["modal"] = fake
import modal_pivot_vllm as MV, modal_pivot_train as MT, modal_pivot_eval as ME


class T(unittest.TestCase):
    def test_every_file_has_preflight(self):
        for m in (MV, MT, ME):
            self.assertTrue(callable(getattr(m, "preflight", None)) and callable(getattr(m, "preflight_main", None)), m.__name__)
            self.assertNotIn("gpu", m.preflight._kw)
            self.assertEqual(m.preflight._kw["retries"], 0); self.assertEqual(m.preflight._kw["max_containers"], 1)
            self.assertLessEqual(m.preflight._kw["timeout"], 240)

    def test_same_function_spec_as_gpu_functions(self):
        for fn in ("modal_pivot_vllm.py", "modal_pivot_train.py", "modal_pivot_eval.py"):
            src = open(os.path.join(MD, fn)).read()
            pre = re.search(r"@app\.function\(([^\n]*)\)\ndef preflight", src).group(1); self.assertRegex(pre, r"\*\*KW0?\b"); self.assertNotIn("gpu", pre)
            gpus = re.findall(r"@app\.function\(([^\n]*)\)\ndef remote_", src); self.assertTrue(gpus)
            for g in gpus: self.assertRegex(g, r"\*\*(GPU|KW)\b")
        self.assertEqual(MV.GPU, dict(gpu="H200", **MV.KW)); self.assertEqual(ME.KW, dict(gpu="H200", **ME.KW0))
        self.assertEqual(set(MV.KW), {"volumes", "retries", "max_containers", "startup_timeout", "scaledown_window", "image"})

    def test_vllm_preflight_body_runs_real_stage_on_cpu(self):
        R = os.path.abspath(os.path.join(HERE, "..", "..")); MV.PATHS = [HERE, MD] + [os.path.join(R, x) for x in ("interp", "ladder", "round2", "hcr", "scripts")]; MV.TOKDIR = os.path.join(HERE, "tok")
        import pivot_modal_lib as L
        orig = L.vllm_cli_has_flags; L.vllm_cli_has_flags = lambda flags, timeout=50: {"ok": True, "missing": []}     # no vllm binary on this box
        try:
            rep = MV.preflight("probe", 690)
        finally: L.vllm_cli_has_flags = orig
        self.assertTrue(rep["stage_twin"]["ok"], rep["stage_twin"]); self.assertEqual(rep["stage_twin"]["requests"], 32)
        self.assertTrue(rep["args"]["match"])
        for m in ("numpy", "transformers", "toy", "scorer", "build_ladder", "ladder_score", "second_pass", "pivot_items", "pivot_filter", "pivot_stage_vllm"):
            self.assertFalse(str(rep["imports"][m]).startswith("FAIL"), (m, rep["imports"][m]))
        self.assertFalse(rep["ok"])                      # locally the /code paths, the volume and vllm are absent: the report must NOT say ok
        self.assertFalse(rep["volume_mounted"])
        self.assertTrue(rep["import_closure"]["ok"], rep["import_closure"])
        self.assertFalse(MV.preflight("probe", 700)["args"]["match"])          # deadline mismatch detected
        # SAMPLE path must run contamination_check (this is the S1 post-filter crash the probe-only twin missed)
        rs = MV.preflight("sample", 2993)
        self.assertTrue(rs["args"]["match"]); self.assertTrue(rs["stage_twin"]["ok"], rs["stage_twin"])
        self.assertTrue(rs["stage_twin"].get("has_contamination")); self.assertIn("prompt_collisions", rs["stage_twin"]["contamination"])
        self.assertTrue(rs["import_closure"]["ok"], rs["import_closure"])

    def test_train_and_eval_preflight_twins(self):
        R = os.path.abspath(os.path.join(HERE, "..", ".."))
        ME.PATHS = [HERE, MD] + [os.path.join(R, x) for x in ("interp", "ladder", "round2", "hcr", "scripts", "eval")]
        rt = MT.preflight(1428)
        self.assertTrue(rt["args"]["match"]); self.assertTrue(rt["stage_twin"]["ok"], rt["stage_twin"]); self.assertTrue(rt["import_closure"]["ok"], rt.get("import_closure"))
        self.assertTrue(rt.get("real_trainer", {}).get("ok"), rt.get("real_trainer"))
        self.assertEqual(rt["real_trainer"]["aborting"]["rc"], 2)
        self.assertFalse(rt["volume_mounted"]); self.assertFalse(rt["ok"])   # /workspace and /mnt/halo paths are absent here
        re_ = ME.preflight("e0", 620)
        self.assertTrue(re_["args"]["match"]); self.assertTrue(re_["stage_twin"]["ok"], re_["stage_twin"]); self.assertTrue(re_["import_closure"]["ok"], re_.get("import_closure"))
        self.assertTrue(re_.get("real_scorer", {}).get("ok"), re_.get("real_scorer"))
        self.assertEqual(re_["real_scorer"]["n_items"], 2)

    def test_symlink_command(self):
        d = "/tmp/pf_symlink_test"; subprocess.run(["rm", "-rf", d]); os.makedirs(d + "/bin"); os.makedirs(d + "/uv/python/cpython-3.12/bin")
        py = d + "/uv/python/cpython-3.12/bin/python3"; open(py, "w").write("#!/bin/sh\necho Python 3.12.0\n"); os.chmod(py, 0o755)
        v = d + "/bin/vllm"; open(v, "w").write("#!/usr/bin/env python3\n"); os.chmod(v, 0o755)
        cmd = MV.SYMLINK_PY.replace("/usr/local/bin", d + "/bin").replace("/opt/uv/python", d + "/uv/python")
        cmd = cmd.replace("python --version; python -c", "true; true #")           # skip the checks that need a real interpreter
        r = subprocess.run(["sh", "-c", f"PATH={d}/bin:$PATH; " + cmd], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr); self.assertTrue(os.path.islink(d + "/bin/python")); self.assertEqual(os.path.realpath(d + "/bin/python3"), py)
        os.remove(py)                                                            # no interpreter anywhere -> build must fail
        r = subprocess.run(["sh", "-c", f"PATH={d}/bin:$PATH; " + cmd], capture_output=True, text=True); self.assertNotEqual(r.returncode, 0)

    def test_static_flag_grep(self):
        import pivot_modal_lib as L
        d = "/tmp/pf_fake_vllm/engine"; os.makedirs(d, exist_ok=True); open(d + "/a.py", "w").write("max_model_len: int\nport: int\n# --revision\n")
        self.assertEqual(L.static_flag_grep(["--max-model-len", "--port", "--revision", "--nonexistent-flag", "x"], "/tmp/pf_fake_vllm"), ["--nonexistent-flag"])

    def test_arg_parse(self):
        os.environ.update(PIVOT_STAGE="probe", PIVOT_DEADLINE_S="690"); self.assertEqual(MV._parse(), ("probe", 690))
        os.environ["PIVOT_DEADLINE_S"] = "700"
        with self.assertRaises(AssertionError): MV._parse()
        os.environ["PIVOT_STAGE"] = "nope"
        with self.assertRaises(AssertionError): MV._parse()


if __name__ == "__main__": unittest.main(verbosity=2)

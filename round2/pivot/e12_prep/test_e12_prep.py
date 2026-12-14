"""Local tests for the E1/E2 preparation. No Modal. Run: cpu-venv/bin/python -m unittest discover -s round2/pivot/e12_prep"""
import json, os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import real_preflight_e12 as R, e_caps as C


class T(unittest.TestCase):
    def test_e1_real_run_l3(self):
        r = R.e1_real_preflight(); self.assertTrue(r["ok"], r["checks"])
    def test_e2_real_run_full(self):
        r = R.e2_real_preflight(); self.assertTrue(r["ok"], r)
        self.assertEqual(r["kinds"]["oracle"]["success"], 30); self.assertEqual(r["kinds"]["truncated"]["success"], 0)
    def test_frozen_caps_priced_like_launcher(self):
        self.assertEqual(C.worst(3000, 2980), 4.3721); self.assertEqual(C.worst(3300, 3280), 4.7963); self.assertEqual(C.worst(640, 620), 1.035)
    def test_caps_never_exceed_frozen_and_use_e0_time(self):
        e0 = {"passes": [{"chunks": [{"secs": 300.0}]}]}
        p = C.propose(e0)
        self.assertEqual(p["e0_adapter_chunk_s"], 300.0)
        for k, frozen in (("e1", 3000), ("e2_adapter_pass", 3300), ("e2_base_pass", 3300)):
            self.assertLessEqual(p[k]["proposed_timeout"], frozen); self.assertGreater(p[k]["proposed_timeout"], p[k]["expected_s"])
        self.assertEqual(C.propose({})["frozen"]["e1"]["worst_usd"], 4.3721)

    def test_runs_against_image_file_set(self):
        """Same real-path preflights, but only the files the eval image mounts (its ignore lists applied)."""
        import subprocess, tempfile, image_tree
        tree = image_tree.build(os.path.join(tempfile.mkdtemp(), "code"))
        code = "import real_preflight_e12 as R; a=R.e1_real_preflight(); b=R.e2_real_preflight(); import sys; sys.exit(0 if a['ok'] and b['ok'] else 1)"
        r = subprocess.run([sys.executable, "-c", code], cwd=tempfile.gettempdir(), env={**os.environ, "E12_IMAGE_TREE": tree, "PYTHONPATH": HERE}, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])


if __name__ == "__main__":
    unittest.main()

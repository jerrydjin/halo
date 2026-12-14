#!/usr/bin/env python3
"""Unit tests for the backup-platform local CPU preflight. No GPU, no cloud, no paid calls."""
import os, subprocess, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import backup_eval as B
import config as C
import preflight as P


class T(unittest.TestCase):
    def test_preflight_run(self):
        rep = P.run()
        self.assertTrue(rep["ok"], rep)

    def test_arg_mismatch(self):
        with self.assertRaises(AssertionError):
            B.parse_args({"PIVOT_STAGE": "e1", "PIVOT_DEADLINE_S": "1", "PIVOT_ARM": "base", "PIVOT_SEED": "0"})
        with self.assertRaises(AssertionError):
            B.parse_args({"PIVOT_STAGE": "nope", "PIVOT_DEADLINE_S": "2980", "PIVOT_ARM": "base", "PIVOT_SEED": "0"})
        stage, launch, arm, seed, to = B.parse_args(
            {"PIVOT_STAGE": "e2", "PIVOT_DEADLINE_S": "3280", "PIVOT_ARM": "adapter", "PIVOT_SEED": "2"}
        )
        self.assertEqual((stage, arm, seed, to), ("e2", "adapter", 2, (3300, 3280)))

    def test_job_spec_pins(self):
        pins = P.load_pins()
        self.assertEqual(C.JOB_SPEC["image"], pins["halo_image"])
        self.assertEqual(C.JOB_SPEC["accelerator"], "H200")
        self.assertIn("run_container.sh", C.JOB_SPEC["start_commands"][0])
        self.assertIsNone(C.training_project)  # truss not installed on this box

    def test_export_is_dry(self):
        r = subprocess.run(["bash", str(HERE / "export_from_modal.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("DRY RUN", r.stdout)
        self.assertIn("would get:", r.stdout)
        self.assertNotIn("export done", r.stdout)

    def test_nebius_example_refuses(self):
        r = subprocess.run(["bash", str(HERE / "nebius_job.example.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 64)

    def test_launcher_pack_only_optional(self):
        # --pack-only copies local trees; no upload. Skip if staging trees are absent.
        staging = Path("/workspace/halo-staging")
        if not (staging / "eval" / "run_eval.py").is_file():
            self.skipTest("staging trees absent")
        d = tempfile.mkdtemp()
        env = {**os.environ, "BACKUP_PROOF_DIR": d, "HALO_STAGING": str(staging)}
        r = subprocess.run(["bash", str(HERE / "run_backup.sh"), "e3", "0.75", "--pack-only"],
                           capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        pack = Path(d) / "pack_e3"
        self.assertTrue((pack / "backup_eval.py").is_file())
        self.assertTrue((pack / "pivot_stage_eval.py").is_file())
        self.assertTrue((pack / "eval" / "run_eval.py").is_file())
        self.assertTrue((pack / "Dockerfile").is_file())
        # ignored noise must stay out
        self.assertFalse((pack / "ladder" / "tok").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

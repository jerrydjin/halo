#!/usr/bin/env python3
"""Local CPU tests: HealthGateCallback subclasses TrainerCallback; the real Trainer preflight logs loss,
fires on_train_begin, saves a reloadable adapter, and the injected gate-abort returns rc 2. The E0 preflight
loads a tiny model+adapter and runs the frozen scorer on 2 L3-full items. No Modal, no GPU, no network."""
import os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "modal"),
                "/workspace/halo-pkg/repo/competition/interp_env",
                os.path.join(HERE, "..", "..", "ladder"),
                os.path.join(HERE, "..", "..", "interp"),
                os.path.join(HERE, "..", "..", "round2"),
                os.path.join(HERE, "..", "..", "eval")]


class T(unittest.TestCase):
    def test_callback_subclasses_trainer_callback(self):
        import sft_health_gate as G
        from transformers import TrainerCallback
        from transformers.trainer_callback import CallbackHandler, TrainerControl, TrainerState
        cb = G.HealthGateCallback(G.GateConfig(check_after_steps=3))
        self.assertIsInstance(cb, TrainerCallback)
        CallbackHandler([cb], None, None, None, None).on_train_begin(None, TrainerState(), TrainerControl())
        self.assertIn("on_train_begin", cb.events)

    def test_train_real_preflight(self):
        import pivot_real_preflight as R
        work = tempfile.mkdtemp(prefix="t_real_sft_")
        r = R.train_real_preflight(work)
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["passing"]["train_begin"])
        self.assertGreaterEqual(r["passing"]["n_losses"], 3)
        self.assertTrue(r["adapter_reloaded"])
        self.assertEqual(r["aborting"]["rc"], 2)
        self.assertTrue(r["aborting"]["aborted"])

    def test_eval_real_preflight(self):
        import pivot_real_eval_preflight as E
        work = tempfile.mkdtemp(prefix="t_real_e0_")
        r = E.eval_real_preflight(work, n_items=2)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["n_items"], 2)
        self.assertTrue(all("bucket" in row for row in r["rows"]))


if __name__ == "__main__":
    unittest.main()

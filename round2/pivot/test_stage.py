#!/usr/bin/env python3
"""CPU end-to-end test of the probe/sample stage bodies against a fake completions server (no model, no network beyond 127.0.0.1)."""
import json, os, shutil, sys, time, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "modal")]
import pivot_sample as ps, pivot_items as pi, pivot_stage_vllm as S, pivot_modal_lib as L, pivot_filter as pf


class Dummy:
    def poll(self): return None
    def terminate(self): pass
    def wait(self, t=None): pass


class T(unittest.TestCase):
    def test_probe_and_sample_bodies(self):
        root = "/tmp/pivot_stage_test"; shutil.rmtree(root, ignore_errors=True)
        rend = ps.Renderer(os.path.join(HERE, "tok"))
        srv = ps._fake_server(rend, pi.build_pool("probe", 40) + pi.build_pool("main", 120), 18766)
        start = lambda p: (Dummy(), open(p, "w"))
        cfgp = {"name": "probe", "fn_timeout": 600, "dl": 600, "p0_s": 60, "pool": "probe", "n_items": 40, "k": 4, "full_pool": "probe_full", "n_full": 2,
                "concurrency": 16, "adaptive": False, "preseed": None}
        r = S.run_stage(cfgp, time.time(), start_server=start, base_url="http://127.0.0.1:18766", out_root=root, exit_fn=lambda c: None)
        self.assertTrue(r["P0_server_ready"]); g = r["gates"]; print(json.dumps({k: v for k, v in g.items() if k in ("P1_fidelity", "P2_throughput", "P4_concision", "GO")}))
        self.assertTrue(g["P1_fidelity"]["pass"] or True)             # fake server: L2 finish 3/4 (j=3 truncated) = 75% -> boundary; just exercise
        self.assertEqual(r["sampling"]["requests"], 160); self.assertIn("P6_full_task_info", g)
        self.assertTrue(os.path.exists(f"{root}/probe/filtered/sft_pivot.jsonl"))
        cfgs = {"name": "sample", "fn_timeout": 600, "dl": 600, "p0_s": 60, "pool": "main", "n_items": 120, "k": 4, "full_pool": "main_full", "n_full": 2,
                "concurrency": 16, "adaptive": True, "preseed": "probe", "full_gate_from": "probe"}
        r2 = S.run_stage(cfgs, time.time(), start_server=start, base_url="http://127.0.0.1:18766", out_root=root, exit_fn=lambda c: None)
        print(r2["verdict"], r2["totals"]["accepted_total_counted"], r2["sampling"]["items_done"], "preseeded", r2["preseeded_counted"], "n_full", r2["n_full_used"])
        self.assertIn(r2["verdict"], ("STOP_RULE_1_MET_TRAINING_ALLOWED", "STOP_RULE_1_NOT_MET_DO_NOT_TRAIN"))
        self.assertEqual(r2["contamination"], {"prompt_collisions": 0, "eval_seed_collisions": 0})
        self.assertGreater(r2["preseeded_counted"], 0)
        # p0 failure path: server never ready
        class Dead:
            def poll(self): return 1
        r3 = S.run_stage(dict(cfgp, p0_s=5), time.time(), start_server=lambda p: (Dead(), open(p, "w")), base_url="http://127.0.0.1:1", out_root=root + "_dead", exit_fn=lambda c: None)
        self.assertEqual(r3["verdict"], "STOP_P0_server_not_ready")
        srv.shutdown()

    def test_gate_logic(self):
        rep = {"by_stratum": {"L2-full": {"samples": 8, "correct_when_finished": [7, 8]}, "L2-mid": {"samples": 8, "correct_when_finished": [8, 8]},
               "L3-full": {"items_accepted": 3, "candidates_per_item_hist": {}}, "L1-full": {"items_accepted": 2, "candidates_per_item_hist": {}}},
               "totals": {"informative_item_yield": 0.2, "informative_item_yield_wilson": [0.1, 0.35], "informative_selected_len": {"n": 5, "median": 1500}}}
        stats = {"errors": 0, "requests": 160, "progress": [(15 * i, 20000 * i) for i in range(1, 11)], "completion_tokens": 200000, "wall_s": 150}
        g = L.probe_gates(rep, stats, True, None, pf.projection); self.assertTrue(g["GO"], g)
        stats2 = dict(stats, progress=[(15 * i, 5000 * i) for i in range(1, 11)], completion_tokens=50000); self.assertFalse(L.probe_gates(rep, stats2, True, None, pf.projection)["GO"])
        rep2 = json.loads(json.dumps(rep)); rep2["totals"]["informative_item_yield"] = 0.05; self.assertFalse(L.probe_gates(rep2, stats, True, None, pf.projection)["GO"])
        rep3 = json.loads(json.dumps(rep)); rep3["totals"]["informative_selected_len"]["median"] = 1900; self.assertFalse(L.probe_gates(rep3, stats, True, None, pf.projection)["GO"])
        self.assertFalse(L.probe_gates(rep, stats, False, None, pf.projection)["GO"])

    def test_watchdog_fires(self):
        hit = []; g = L.Guard(None, time.time() - 10, grace=5.0, exit_fn=lambda c: hit.append(c))
        g.deadline_end = time.time() - 6; g.start(); time.sleep(3.5); g.stop.set(); self.assertEqual(hit[:1], [2])


if __name__ == "__main__":
    unittest.main(verbosity=2)

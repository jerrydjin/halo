#!/usr/bin/env python3
import json, os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import s1_checks as C
ROWS = [json.loads(l) for l in open(os.path.join(HERE, "s0_probe", "filtered", "sft_pivot.jsonl"))]


class T(unittest.TestCase):
    def test_clean_s0_passes(self):
        r = C.leak_check(ROWS, C.eval_prompt_texts()); self.assertTrue(r["pass"], r); self.assertEqual(r["exact_prompt_collisions"], 0)
        self.assertTrue(C.split_integrity(ROWS)["pass"])

    def test_exact_eval_prompt_detected(self):
        ev = C.eval_prompt_texts(); k = next(k for k in ev if k.startswith("L3-full:"))
        bad = [{"id": "pv-L3-full-1", "stratum": "L3-full", "seed": 300001, "messages": [{"role": "user", "content": ev[k]}, {"role": "assistant", "content": "x"}]}]
        r = C.leak_check(bad, ev); self.assertFalse(r["pass"]); self.assertEqual(r["exact_prompt_collisions"], 1)

    def test_near_duplicate_detected(self):
        ev = C.eval_prompt_texts(); k = next(k for k in ev if k.startswith("L3-full:")); t = ev[k].replace("y0", "y0 ")
        bad = [{"id": "pv-L3-full-2", "stratum": "L3-full", "seed": 300002, "messages": [{"role": "user", "content": t}, {"role": "assistant", "content": "x"}]}]
        r = C.leak_check(bad, ev); self.assertFalse(r["pass"]); self.assertGreaterEqual(r["best_single_eval_prompt_overlap_fraction"]["n_near_duplicates"], 1)

    def test_eval_target_seed_detected(self):                  # a row generated from a held-out seed has identical target hashes and a forbidden seed
        bad = [dict(ROWS[0], seed=20005), dict(ROWS[1], seed=7701), dict(ROWS[2], seed=100003), dict(ROWS[3], seed=200010)]
        s = C.split_integrity(bad); self.assertFalse(s["pass"]); self.assertEqual(set(s["intersections_with_known_project_seed_sets"]) >= {"HELDOUT_20000_20099", "FROZEN_7700_7735", "R1_TRAIN_100000_100699", "PILOT_200000_200799"}, True)
        self.assertFalse(C.leak_check(bad, C.eval_prompt_texts())["pass"])

    def test_tier_target_collision_detected(self):             # a row generated from an eval seed collides on the exact tier target
        r0 = dict(next(r for r in ROWS if not r["id"].startswith("pv-FULL"))); bad = [dict(r0, seed=20003, id="pv-L3-mid-20003", stratum="L3-mid")]
        r = C.leak_check(bad, C.eval_prompt_texts()); self.assertEqual(r["stratum_tier_target_exact_hash_collisions"], 1); self.assertFalse(r["pass"])

    def test_seed_outside_pools(self):
        s = C.split_integrity([dict(ROWS[0], seed=399999)]); self.assertFalse(s["pass"]); self.assertEqual(s["seeds_not_in_preregistered_pools"], [399999])


if __name__ == "__main__": unittest.main(verbosity=2)

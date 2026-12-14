#!/usr/bin/env python3
"""Offline unit tests for the pivot filter/seeds/items. CPU only. Run: cpu-venv/bin/python test_pivot.py"""
import hashlib, json, os, sys, unittest, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE]
import pivot_filter as pf, pivot_items as pi, pivot_seeds as ps
from ladder_score import gold_text, corrupt_text

THINK = "<|message_model|><|content_thinking|>%s<|end_message|><|message_model|><|content_text|>"
END = "<|end_message|><|content_model_end_sampling|>"


def with_thinking(item, thinking):
    g = gold_text(item); ans = g.split("<|content_text|>")[1]
    return THINK % thinking + ans


def rec(item, text, j=0, n=None, fin=True, fr="stop"):
    return {"id": item["id"], "stratum": item["stratum"], "seed": item["seed"], "j": j, "req_seed": 10 * item["seed"] + j,
            "text": text, "n_tokens": n if n is not None else len(text) // 4, "finished": fin, "finish_reason": fr}


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.l1 = pi.build_item(300005, "L1-full"); cls.l3 = pi.build_item(300000, "L3-full"); cls.l2 = pi.build_item(300003, "L2-full")
        cls.rows = pf.__dict__["__builtins__"] and __import__("second_pass").table_rows(cls.l1["prompt"])

    def test_gold_is_candidate(self):
        for it in (self.l1, self.l3, self.l2):
            c = pf.classify(it, rec(it, gold_text(it))); self.assertTrue(c["candidate"], c)

    def test_wrong_unfinished_empty_rejected(self):
        it = self.l1
        self.assertEqual(pf.classify(it, rec(it, corrupt_text(it, "wrong_gate")))["reason"].split(":")[0], "wrong")
        self.assertEqual(pf.classify(it, rec(it, gold_text(it), fin=False, fr="length"))["reason"], "not_finished")
        self.assertEqual(pf.classify(it, rec(it, "<|message_model|><|content_thinking|>x<|end_message|><|message_model|><|content_text|><|end_message|>"))["reason"], "empty_answer")
        self.assertEqual(pf.classify(it, rec(it, gold_text(it), fr="error"))["reason"], "request_error")

    def test_second_pass_rejected_and_single_walk_kept(self):
        it = self.l1; rows = self.rows; self.assertGreaterEqual(len(rows), 8)
        walk = " ".join(f"row {r}: fires." for r in rows)
        single = pf.classify(it, rec(it, with_thinking(it, walk)))
        self.assertTrue(single["candidate"], single)
        twice = pf.classify(it, rec(it, with_thinking(it, walk + " Let me double-check. " + " ".join(f"recheck {r}." for r in rows[:5]))))
        self.assertEqual(twice["reason"], "second_pass")
        three_only = pf.classify(it, rec(it, with_thinking(it, walk + " recheck " + " ".join(rows[:3]))))
        self.assertTrue(three_only["candidate"])           # exactly 3 re-referenced rows (< 4) is not a second pass, per the frozen rule

    def test_l2_never_second_pass(self):
        it = self.l2; c = pf.classify(it, rec(it, with_thinking(it, "00000000 11111111 " * 20)))
        self.assertTrue(c["candidate"]); self.assertFalse(c["second_pass"])

    def test_shortest_per_item_and_tiebreak_and_l2_cap(self):
        import tempfile
        items = {}; recs = []
        it = self.l3; items[it["id"]] = it
        for j, n in enumerate([1800, 1200, 1200, 1500]): recs.append(rec(it, gold_text(it), j=j, n=n))
        for s in range(300100, 300170):                        # 70 distinct L2 items, each accepted
            l2 = pi.build_item(s, "L2-mid"); items[l2["id"]] = l2; recs.append(rec(l2, gold_text(l2), j=0, n=500))
        d = tempfile.mkdtemp(); p = os.path.join(d, "s.jsonl"); open(p, "w").write("\n".join(json.dumps(r) for r in recs))
        rep = pf.filter_file(p, items, d); idx = json.load(open(os.path.join(d, "accepted_index.json")))
        l3sel = [a for a in idx if a["stratum"] == "L3-full"]
        self.assertEqual((len(l3sel), l3sel[0]["n_tokens"], l3sel[0]["j"]), (1, 1200, 1))
        self.assertEqual(rep["totals"]["accepted_l2_raw"], 70); self.assertEqual(rep["totals"]["accepted_l2_counted"], 60)
        self.assertEqual(rep["totals"]["accepted_total_counted"], 61); self.assertFalse(rep["totals"]["stop_rule_300_met"])
        self.assertEqual(rep["by_stratum"]["L3-full"]["candidates_per_item_hist"], {"0": 0, "1": 0, "2": 0, "3": 0, "4": 1})
        rows = [json.loads(l) for l in open(os.path.join(d, "sft_pivot.jsonl"))]
        self.assertEqual(len(rows), 61)
        for r in rows:
            self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"]); self.assertEqual(r["reasoning_effort"], "minimal")
            self.assertTrue(r["messages"][1]["reasoning_content"].strip() and r["messages"][1]["content"].strip())
        self.assertEqual(pf.contamination_check(os.path.join(d, "sft_pivot.jsonl")), {"prompt_collisions": 0, "eval_seed_collisions": 0})

    def test_seeds_disjoint(self):
        pools, skipped, ex, st = ps.build(); ok, lines = ps.prove(pools, ex, st); self.assertTrue(ok, "\n".join(lines))
        self.assertEqual(pools, json.load(open(os.path.join(HERE, "pivot_seeds.json")))["pools"])

    def test_items_deterministic_and_schedule(self):
        a = [hashlib.sha256(i["prompt"].encode()).hexdigest() for i in pi.build_pool("probe", 40)]
        b = [hashlib.sha256(i["prompt"].encode()).hexdigest() for i in pi.build_pool("probe", 40)]
        self.assertEqual(a, b); self.assertEqual(len(set(a)), 40)
        from collections import Counter
        self.assertEqual(Counter(pi.SCHEDULE), {"L3-full": 13, "L3-mid": 7, "L3-mini": 7, "L1-full": 9, "L2-full": 2, "L2-mid": 2})

    def test_projection(self):
        a = pf.projection(0.25, 1900, 2000); b = pf.projection(0.25, 1900, 1000)
        self.assertGreater(b["cost_usd"], a["cost_usd"]); self.assertEqual(a["items"], round(240 / 0.25 / 0.9))

    def test_full_pipeline_with_r1_solver(self):
        """FULL path: SolverR1 produces eval-protocol trajectories; classify_full + rows_from_full must match sft/build_round1.rows_from."""
        from toy import make_target
        from loop import run
        from solver_r1 import SolverR1
        T_, G_ = zip(*[make_target(s) for s in (300000, 300001, 300002)])
        recs = run(list(T_), SolverR1(4, 24, rng_seed=1), lambda r, n: 512, log=lambda *_: None, rounds=4, limit=24)
        cwd = os.getcwd(); os.chdir(ST)
        try:
            spec = importlib.util.spec_from_file_location("br1", os.path.join(ST, "sft", "build_round1.py")); br = importlib.util.module_from_spec(spec); sys.path[:0] = ["interp", "scripts"]; spec.loader.exec_module(br)
        finally: os.chdir(cwd)
        n_ok = 0
        for r in recs:
            r["id"] = f"pv-FULL-{r['seed']}"; c = pf.classify_full(r)
            for t in r["turns"]: t["finished"] = True
            if c["bucket"] == "success":
                n_ok += 1; mine = pf.rows_from_full(r); ref = br.rows_from(r)
                self.assertEqual([m["messages"] for m in mine], [m["messages"] for m in ref])
        self.assertGreaterEqual(n_ok, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""CPU tests for the pure parts of the eval and train stage bodies (fake generate, fake command). No GPU, no Modal, no network."""
import contextlib, json, os, sys, tempfile, time, unittest, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(HERE, "modal"), os.path.join(ST, "interp"), os.path.join(ST, "ladder"), os.path.join(ST, "round2")]
import pivot_stage_eval as E, pivot_stage_train as TR
from ladder_score import gold_text


class FakeModel:
    @contextlib.contextmanager
    def disable_adapter(self): yield


class T(unittest.TestCase):
    def test_chunk_matches_r1(self):
        spec = importlib.util.spec_from_file_location("r1src", os.path.join(ST, "scripts", "modal_r1.py")); src = open(os.path.join(ST, "scripts", "modal_r1.py")).read()
        ns = {}; start = src.index("def chunk("); end = src.index("def adapter_in(")
        exec("MAX_BATCH, MEM_BUDGET = 30, 140e6\n" + src[start:end], ns)
        for lens in ([631] * 30, [631, 986, 1751, 2144, 2443, 3146] * 5, [1800] * 30, [339] * 7 + [3824] * 6):
            self.assertEqual(ns["chunk"](lens), E.chunk(lens))

    def test_l3_items_equal_ladder_prompts(self):
        ladder = {i["id"]: i["prompt"] for i in json.load(open(os.path.join(ST, "ladder", "items.json")))}
        its = E.l3_items(); self.assertEqual(len(its), 30)
        for it in its: self.assertEqual(it["prompt"], ladder[it["id"]], it["id"])

    def test_pass_and_summary(self):
        its = E.l3_items()
        by_prompt = {it["prompt"]: it for it in its}
        def make(arm_gold):
            def gen(prompts, seed, sp):
                assert sp["max_new_tokens"] == 2048 and "stop_frac" not in sp
                return [((gold_text(by_prompt[p]), 900, True) if arm_gold else ("<|message_model|><|content_thinking|>" + "x" * 50, 2048, False)) for p in prompts]
            return type("G", (), {"model": FakeModel(), "__call__": lambda self, p, s, sp: gen(p, s, sp)})()
        lens = lambda p: len(p) // 4
        base, _ = E.l3_pass(its, make(False), lens, "base", 0, 1.0, time.time() + 600, log=lambda *a: None)
        ad, ch = E.l3_pass(its, make(True), lens, "adapter", 0, 1.0, time.time() + 600, log=lambda *a: None)
        rb, ra = E.score_pass(its, base), E.score_pass(its, ad)
        self.assertEqual(sum(r["finished"] for r in rb), 0); self.assertEqual(sum(r["ok"] for r in ra), 30)
        s = E.pair_summary([rb, rb, rb], [ra, ra, ra])
        self.assertEqual((s["finish_gain_pp"], s["verdict_finish_plus_15pp"], s["paired_finish"]["adapter_only"]), (100.0, True, 90))
        s2 = E.pair_summary([rb], [rb]); self.assertFalse(s2["verdict_finish_plus_15pp"])
        # a deadline already passed skips every chunk without calling generate
        sk, ch2 = E.l3_pass(its, make(True), lens, "adapter", 0, 1.0, time.time() - 1, log=lambda *a: None); self.assertTrue(all("skipped_deadline" in c for c in ch2))

    def test_train_refusals_and_run(self):
        d = tempfile.mkdtemp(); data = os.path.join(d, "sft.jsonl"); marker = os.path.join(d, "STOP_RULE_OK")
        kw = dict(launch=time.time(), fn_timeout=600, dl=600, marker=marker, data=data, out_dir=os.path.join(d, "out"), exit_fn=lambda c: None,
                  cfg_src=os.path.join(HERE, "configs", "interp-pivot-mini-lora.yaml"), cfg_dst=os.path.join(d, "run.yaml"))
        r = TR.run_train(**kw); self.assertEqual(r["verdict"], "REFUSED_stop_rule_1_marker_missing")
        open(marker, "w").write("x"); open(data, "w").write("\n".join('{"a":1}' for _ in range(299)))
        self.assertEqual(TR.run_train(**kw)["verdict"], "REFUSED_fewer_than_300_rows")
        open(data, "w").write("\n".join('{"a":1}' for _ in range(300)))
        r = TR.run_train(cmd=[sys.executable, "-c", "print(\"{'loss': 1.2}\")"], **kw)
        self.assertEqual(r["sft_rc"], 0); self.assertIn("'loss'", r["loss_lines"][0]); self.assertEqual(r["verdict"], "FAILED")   # no adapter written -> not TRAINED
        import yaml; c = yaml.safe_load(open(os.path.join(d, "run.yaml")))
        self.assertEqual((c["dataset"], c["save_strategy"], c["save_steps"], c["num_train_epochs"], c["gradient_accumulation_steps"]), ([data], "steps", 10, 3.0, 8))
        r2 = TR.run_train(cmd=[sys.executable, "-c", "import sys; sys.exit(2)"], **kw); self.assertEqual(r2["verdict"], "GATE_ABORT_rc2")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""LOCAL-ONLY real-path preflight for E1 (L3, 3 seeds x {base, adapter}, T=1.0) and E2 (FULL task, one (arm, seed) pass).
NO Modal, NO GPU, NO network. It runs the REAL stage bodies from modal/pivot_stage_eval.py (run_l3 and run_full) end to end with
injected fakes at exactly three seams: run_eval.load_generate (the model), the Volume (commit counter), torch.cuda.max_memory_allocated.
Everything else is the real code: chunking, deadline handling, the interp loop (real InterpEnv, parsers), the real scorer,
r2_second_pass, pair_summary with Wilson/Newcombe, and the result/record writers. The E2 fake model is the repo's scripted Mock oracle
(or the truncated mock), so scoring is meaningful. Launch-day Modal CPU preflights (same image, ~$0.001 each) are separate and still required."""
from __future__ import annotations
import contextlib, json, os, sys, tempfile, time, types
from pathlib import Path

ST = Path(__file__).resolve().parents[3]            # halo-staging
IMG = os.environ.get("E12_IMAGE_TREE")              # optional: a tree laid out like the eval image's /code (see image_tree.py)
if IMG:
    _paths = [Path(IMG), Path(IMG) / "eval", Path(IMG) / "scripts", Path(IMG) / "interp", Path(IMG) / "ladder", Path(IMG) / "round2", Path(IMG) / "hcr"]
else:
    _paths = [ST / "round2" / "pivot" / "modal", ST / "eval", ST / "scripts", ST / "interp", ST / "ladder", ST / "round2", ST / "hcr"]
for p in _paths:
    if str(p) not in sys.path: sys.path.append(str(p))        # same relative order as the image PATHS (interp before hcr)


class FakeVolume:
    def __init__(self): self.commits = 0
    def commit(self): self.commits += 1


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        t = text if isinstance(text, str) else json.dumps(text)
        return {"input_ids": list(range(max(1, len(t) // 4)))}


class FakeGen:
    """Stand-in for run_eval.load_generate's callable: generate(prompts_or_msgs, seed, sp) -> [(text, n_tokens, finished)]."""
    def __init__(self, policy):
        self.policy = policy; self.base = False; self.calls = []
        gen = self
        class M:
            @contextlib.contextmanager
            def disable_adapter(self):
                gen.base = True
                try: yield
                finally: gen.base = False
        self.model = M()
    ident: dict = None
    def render(self, p, kw):
        # E2 prompts are identical for targets sharing an output name; the first user-message dict keeps its object identity
        # across rounds, so the render order of round 0 (= target order) identifies each conversation for the scripted Mock.
        if self.ident is None: self.ident = {}
        if not isinstance(p, str) and id(p[0]) not in self.ident: self.ident[id(p[0])] = len(self.ident)
        return p if isinstance(p, str) else json.dumps(p)
    def __call__(self, batch, seed, sp):
        self.calls.append({"n": len(batch), "seed": seed, "temperature": sp.get("temperature"), "max_new": sp.get("max_new_tokens"), "stop_frac": sp.get("stop_frac"), "base": self.base})
        return self.policy(self, batch, seed, sp)


def _install_fake_run_eval(gen):
    m = types.ModuleType("run_eval")
    m.load_generate = lambda model, adapter, gen_kw, attn: (gen, FakeTok())
    sys.modules["run_eval"] = m
    return m


def _fake_adapter_root(work):
    d = Path(work) / "ckpt" / "checkpoint-42"; d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text("{}"); return str(Path(work) / "ckpt")


def e1_real_preflight(work: str | None = None) -> dict:
    """Real run_l3('e1', ['base','adapter'], [0,1,2], T=1.0) with a fake model: base ~40% finish, adapter finishes everything with gold text."""
    import pivot_stage_eval as E
    from ladder_score import gold_text
    work = work or tempfile.mkdtemp(prefix="pf_e1_local_")
    by = {it["prompt"]: it for it in E.l3_items()}
    def policy(g, prompts, seed, sp):
        out = []
        for p in prompts:
            it = by[p]
            if g.base:
                fin = (hash((it["id"], seed)) % 10) < 4
                out.append((gold_text(it) if fin else "<|message_model|><|content_thinking|>" + "x" * 40, 1800 if fin else sp["max_new_tokens"], fin))
            else:
                out.append((gold_text(it), 700 + (hash((it["id"], seed)) % 400), True))
        return out
    gen = FakeGen(policy); _install_fake_run_eval(gen); vol = FakeVolume()
    E.CKPT = _fake_adapter_root(work)
    t0 = time.time(); log = E.run_l3("e1", ["base", "adapter"], [0, 1, 2], 1.0, time.time(), 3000, 2980, vol, out_root=str(Path(work) / "eval"))
    s = log["summary"]; recs = json.loads((Path(work) / "eval" / "e1" / "records.json").read_text())
    res = json.loads((Path(work) / "eval" / "e1" / "result.json").read_text())
    checks = {
        "done": log.get("done") is True and res.get("done") is True,
        "six_passes": len(log["passes"]) == 6 and sorted({(p["arm"], p["seed"]) for p in log["passes"]}) == sorted((a, s_) for a in ("base", "adapter") for s_ in (0, 1, 2)),
        "n90_each": s["base"]["n"] == 90 and s["adapter"]["n"] == 90,
        "wilson_present": len(s["base"]["wilson_finish"]) == 2 and len(s["adapter"]["wilson_finish"]) == 2,
        "newcombe_present": len(s["finish_gain_newcombe95_pp"]) == 2 and "verdict_finish_plus_15pp" in s,
        "paired_sums_90": sum(s["paired_finish"].values()) == 90,
        "adapter_all_ok": s["adapter"]["ok"] == 90,
        "records_6_passes": sorted(recs) == sorted(f"{a}_{x}" for a in ("base", "adapter") for x in (0, 1, 2)),
        "temperature_1": all(c["temperature"] == 1.0 for c in gen.calls), "cap_2048_no_stop_frac": all(c["max_new"] == 2048 and c["stop_frac"] is None for c in gen.calls),
        "base_arm_used_disable_adapter": any(c["base"] for c in gen.calls) and any(not c["base"] for c in gen.calls),
        "committed_each_pass": vol.commits >= 7,
    }
    # deadline path: nothing hangs, skipped chunks are logged, result still written
    gen2 = FakeGen(policy); _install_fake_run_eval(gen2)
    l2 = E.run_l3("e1", ["base", "adapter"], [0], 1.0, time.time(), 20, 18, FakeVolume(), out_root=str(Path(work) / "eval_dl"))
    checks["deadline_skips_logged"] = l2.get("done") is True and all("skipped_deadline" in c for p in l2["passes"] for c in p["chunks"])
    return {"ok": all(checks.values()), "checks": checks, "secs": round(time.time() - t0, 1), "summary": {k: s[k] for k in ("base", "adapter", "finish_gain_pp", "verdict_finish_plus_15pp")}}


def e2_real_preflight(work: str | None = None, kinds=("oracle", "truncated")) -> dict:
    """Real run_full(arm, seed) with the repo's scripted Mock agent standing in for the model (real loop, env, parsers, scorer)."""
    import torch
    import pivot_stage_eval as E
    from toy import make_target
    from mocks import Mock
    work = work or tempfile.mkdtemp(prefix="pf_e2_local_")
    gts = {s: make_target(s)[1] for s in E.L3_SEEDS}
    tgs = [make_target(s)[0] for s in E.L3_SEEDS]
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    out, tmax = {}, time.time()
    for kind in kinds:
        mock = Mock(kind, gts=gts)
        def policy(g, msgs_list, seed, sp, mock=mock):
            metas = [(tgs[g.ident[id(m[0])]], None, (len(m) - 1) // 2) for m in msgs_list]
            return mock(list(msgs_list), sp["max_new_tokens"], metas)
        gen = FakeGen(policy); _install_fake_run_eval(gen); vol = FakeVolume(); E.CKPT = _fake_adapter_root(work)
        arm = "adapter" if kind == "oracle" else "base"
        log = E.run_full(arm, 1, time.time(), 3300, 3280, vol, out_root=str(Path(work) / f"eval_{kind}"))
        d = Path(work) / f"eval_{kind}" / f"e2_{arm}_1"
        res = json.loads((d / "result.json").read_text()); recs = json.loads((d / "records.json").read_text())
        ok = {"done": res.get("done") is True, "n30": res["n"] == 30 and len(recs) == 30, "buckets_sum_30": sum(res["buckets"].values()) == 30,
              "caps_2048": all(c["max_new"] == 2048 for c in gen.calls), "T_1": all(c["temperature"] == 1.0 for c in gen.calls),
              "stop_frac_0.9_in_tool_rounds_none_in_final": all(c["stop_frac"] == (0.9 if i < 4 else None) for i, c in enumerate(gen.calls)),
              "base_arm_never_uses_disable_adapter": not any(c["base"] for c in gen.calls),
              "tokens_to_answer_30": len(res["tokens_to_answer"]) == 30, "committed": vol.commits >= 1}
        if kind == "oracle": ok["oracle_success_30"] = res["success"] == 30
        if kind == "truncated": ok["truncated_no_success"] = res["success"] == 0 and res["final_turn_finished"] == 0
        out[kind] = {"ok": all(ok.values()), "checks": ok, "buckets": res["buckets"], "success": res["success"], "rounds_logged": len(res["rounds"])}
    # OOM path: first generate call raises OutOfMemoryError -> run still finishes and records the oom
    def oom_policy(g, msgs_list, seed, sp): raise torch.OutOfMemoryError("fake")
    gen = FakeGen(oom_policy); _install_fake_run_eval(gen); vol = FakeVolume(); E.CKPT = _fake_adapter_root(work)
    torch.cuda.empty_cache = lambda: None
    l = E.run_full("adapter", 0, time.time(), 3300, 3280, vol, out_root=str(Path(work) / "eval_oom"))
    out["oom"] = {"ok": bool(l.get("done") and l.get("oom") and l["success"] == 0), "oom": l.get("oom")}
    return {"ok": all(v["ok"] for v in out.values()), "kinds": out, "secs": round(time.time() - tmax, 1)}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    rep = {}
    if which in ("e1", "both"): rep["e1"] = e1_real_preflight()
    if which in ("e2", "both"): rep["e2"] = e2_real_preflight()
    print(json.dumps(rep, indent=1, default=str)); sys.exit(0 if all(v["ok"] for v in rep.values()) else 1)

#!/usr/bin/env python3
"""The competition eval_command: score Inkling-2-Mini (and optionally a LoRA adapter on it) on the interpretability-agent task.

    python competition/interp_env/eval_interp.py --adapter <hf-org>/<adapter> --repeats 3 --seed 0 --out /tmp/halo-interp-eval

What it does (same protocol as the round-1 eval, scripts/modal_r1.py in halo-staging):
  * targets: toy MLPs rebuilt from seeds 20000..20029 (--target-seed-start/--n-targets), never seen in training (train seeds 100000+);
  * agent loop: loop.run, 4 tool rounds, 24 tool calls, strict tool parser (tools.py), CLAIM block scored by scorer.py;
  * generation: Transformers generate + PEFT, bf16, eager attention, T=1.0, top_p=1.0, reasoning effort 0.1, 512 new tokens per
    turn, batch stops once 90% of rows hit EOS (stop_frac), memory-bounded chunking. No vLLM (issue #332), no network API, no token;
  * arms: `base` = the same loaded model with the adapter switched off (peft disable_adapter), `trained` = adapter on;
  * --repeats R: R passes over the targets; pass i samples with seed (--seed + i). With --seed 0, pass 0 uses exactly the sampling
    seeds of round 1 (1000*round + chunk). The written eval_command loops 3 seeds itself; judges do not have to pass a seed.
    If they do (env SEED), it becomes the start of that loop. If they loop seeds externally, set REPEATS=1 as well;
  * writes <out>/metrics.json (schema "halo-interp-eval/1": per arm `score` = mean solve rate over repeats, fraction of the targets
    solved, with per-repeat buckets), per-repeat records and scored rows, and prints one `SCORE <arm> <value>` line per arm.
No docs of the competition fix a metrics-file format; this one is ours and documented in competition/interp_env/README.md.

--backend stub runs the whole harness with scripted generators and no model/GPU (base arm = silent, trained arm = scripted solver);
--dry-run validates arguments, targets, prompts, scorer and the adapter path, loads no model, writes nothing.
"""
from __future__ import annotations
import argparse, contextlib, importlib.util, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
REPO = HERE.parent.parent

from toy import make_target                    # noqa: E402
from loop import run as run_loop               # noqa: E402
from iprotocol import first_prompt             # noqa: E402
from scorer import score, actual_effect        # noqa: E402
import eval_metrics as M                       # noqa: E402

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"   # revision of the base model every round-1 number was measured on
SCHEMA = "halo-interp-eval/1"
MAX_BATCH, MEM_BUDGET = 30, 140e6                       # round-1 chunking: rows per generate call and sum(len^2) budget


def chunk(lengths, budget=MEM_BUDGET, max_b=MAX_BATCH):
    """Group row indices by prompt length so one generate call stays inside the memory budget (round-1 function, unchanged)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i]); out, cur = [], []
    for i in order:
        if cur and ((len(cur) + 1) * lengths[i] ** 2 > budget or len(cur) >= max_b):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def sampling_seed(base_seed, rep, rnd, ci):
    """Torch seed of one generate call. base_seed=0, rep=0 gives 1000*rnd+ci, the round-1 value."""
    return (base_seed + rep) * 100_000 + 1000 * rnd + ci


# ----------------------------------------------------------------------------------------------------------------------
# Real backend: Transformers + PEFT (needs a GPU and the weights; not exercised on CPU except with a tiny random model)
# ----------------------------------------------------------------------------------------------------------------------
def make_frac_stop(prompt_len, eos_ids, frac):
    """Stop the whole batch once >= frac of rows have produced an EOS token (round-1 function, unchanged)."""
    import torch
    from transformers import StoppingCriteria
    ids = [int(e) for e in (eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]) if e is not None]

    class FracStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            new = input_ids[:, prompt_len:]
            done = torch.isin(new, torch.tensor(ids, device=input_ids.device)).any(dim=1)
            stop = bool(done.float().mean().item() >= frac) if new.shape[1] > 0 else False
            return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)
    return FracStop()


class HFBackend:
    def __init__(self, a, log=print):
        import torch
        self.torch, self.a, self.log = torch, a, log
        self.kw = {"reasoning_effort": a.effort}
        rev = {"revision": a.revision} if a.revision else {}
        if a.loader == "multimodal":     # Mini is a multimodal model class; round 1 loaded it this way
            from transformers import AutoModelForMultimodalLM, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True, **rev)
            self.tok = getattr(self.processor, "tokenizer", None) or self.processor
            self.model = AutoModelForMultimodalLM.from_pretrained(
                a.model, attn_implementation=a.attn, dtype=torch.bfloat16, trust_remote_code=True,
                device_map="auto" if torch.cuda.is_available() else None, **rev)
        else:                             # any plain causal LM (used for the CPU smoke with a tiny random model)
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.processor = None
            self.tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True, **rev)
            self.model = AutoModelForCausalLM.from_pretrained(
                a.model, attn_implementation=a.attn, dtype=torch.bfloat16, trust_remote_code=True,
                device_map="auto" if torch.cuda.is_available() else None, **rev)
        self.has_adapter = bool(a.adapter)
        if a.adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, a.adapter)
        self.model.eval()
        tok = self.tok
        if tok.pad_token_id is None and tok.eos_token_id is not None and hasattr(tok, "eos_token"):
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.eos_id = tok.eos_token_id
        self.timing = []

    def render(self, msgs):
        apply = getattr(self.processor or self.tok, "apply_chat_template")
        return apply(msgs, tokenize=False, add_generation_prompt=True, **self.kw)

    def arm_ctx(self, arm):
        if arm == "base" and self.has_adapter:
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def _generate(self, msgs_list, seed, max_new, max_time):
        torch, tok, a = self.torch, self.tok, self.a
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        enc = tok([self.render(m) for m in msgs_list], return_tensors="pt", padding=True, add_special_tokens=False)
        device = next(self.model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items() if hasattr(v, "to")}
        prompt_len = enc["input_ids"].shape[1]
        extra = {}
        if max_time:
            extra["max_time"] = max_time
        if a.stop_frac:
            import transformers
            extra["stopping_criteria"] = transformers.StoppingCriteriaList([make_frac_stop(
                prompt_len, getattr(self.model.generation_config, "eos_token_id", None) or self.eos_id, a.stop_frac)])
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=a.temperature not in (0, 0.0), temperature=a.temperature,
                                      top_p=a.top_p, pad_token_id=self.pad_id, **extra)
        res = []
        for row in out[:, prompt_len:]:
            row = row[row != self.pad_id] if self.pad_id is not None else row
            res.append((tok.decode(row, skip_special_tokens=False), int(row.shape[0]), bool((row == self.eos_id).any())))
        self.timing.append({"seed": seed, "n": len(msgs_list), "prompt_len_padded": int(prompt_len), "seconds": time.perf_counter() - t0,
                            "steps": int(out.shape[1] - prompt_len)})
        return res

    def gen_fn(self, arm, rep, deadline, state):
        """-> gen(msgs_list, max_new, metas) as loop.run expects. state collects oom / deadline events for this pass."""
        torch, a = self.torch, self.a

        def gen(msgs_list, max_new, metas):
            rnd = metas[0][2]; res = [("", 0, False)] * len(msgs_list)
            if state["oom"]:
                return res
            lens = [len(self.tok(self.render(m), add_special_tokens=False)["input_ids"]) for m in msgs_list]
            with self.arm_ctx(arm):
                for ci, idx in enumerate(chunk(lens)):
                    left = (deadline - time.time() - 3) if deadline else None
                    try:
                        if left is not None and left < 2:
                            raise TimeoutError("deadline")
                        out = self._generate([msgs_list[i] for i in idx], sampling_seed(a.seed, rep, rnd, ci), max_new,
                                             max(1.0, left) if left is not None else None)
                    except torch.OutOfMemoryError:
                        state["oom"] = {"round": rnd, "chunk": ci, "n": len(idx), "max_len": max(lens[i] for i in idx)}
                        torch.cuda.empty_cache(); self.log(f"[eval] OOM -> pass failed {state['oom']}"); return res
                    except TimeoutError:
                        state["skipped_deadline"] += len(idx); continue
                    for i, o in zip(idx, out):
                        res[i] = o
                    self.log(f"[eval] {arm} rep {rep} round {rnd} chunk {ci}: n={len(idx)} max_len={max(lens[i] for i in idx)} "
                             f"steps={self.timing[-1]['steps']} {self.timing[-1]['seconds']:.1f}s finished={sum(1 for o in out if o[2])}")
            return res
        return gen


# ----------------------------------------------------------------------------------------------------------------------
# Stub backend: scripted generators, no model. base arm = silent (never leaves thinking), trained arm = SolverR1 (scripted gold).
# ----------------------------------------------------------------------------------------------------------------------
class StubBackend:
    def __init__(self, a, log=print):
        self.a, self.log = a, log

    def gen_fn(self, arm, rep, deadline, state):
        from solver_r1 import SolverR1
        if arm == "base":
            def gen(msgs_list, max_new, metas):
                return [("<|message_model|><|content_thinking|>hmm, let me think about this network", max_new, False) for _ in msgs_list]
            return gen
        return SolverR1(self.a.rounds, self.a.limit, rng_seed=self.a.seed + rep)


# ----------------------------------------------------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID, help="HF id or local path of the base model (public; no token is used)")
    p.add_argument("--revision", default=MODEL_REV, help="model revision to load; '' = default branch")
    p.add_argument("--adapter", default="", help="HF id or local dir of the PEFT LoRA adapter; '' or 'none' = base model only")
    p.add_argument("--arms", default="", help="comma list of base,trained; default: base,trained if an adapter is given, else base")
    p.add_argument("--repeats", type=int, default=int(os.environ["REPEATS"]) if os.environ.get("REPEATS") not in (None, "") else 3,
                   help="passes over the targets per arm (default 3). The command loops this many seeds itself; pass i samples with seed+i. Env REPEATS overrides this, including a value passed on the command line, so judges who loop seeds externally can set REPEATS=1.")
    p.add_argument("--seed", type=int, default=int(os.environ["SEED"]) if os.environ.get("SEED") not in (None, "") else 0,
                   help="sampling seed of pass 0; pass i uses seed+i. Env SEED overrides this (including --seed on the command line): if the judges pass a seed, it is the start of the loop.")
    p.add_argument("--target-seed-start", type=int, default=20000, help="first held-out target seed")
    p.add_argument("--n-targets", type=int, default=30)
    p.add_argument("--rounds", type=int, default=4, help="tool-call messages before the final claim")
    p.add_argument("--limit", type=int, default=24, help="tool calls per target")
    p.add_argument("--cap", type=int, default=512, help="max new tokens per turn")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--effort", type=float, default=0.1, help="reasoning_effort passed to the chat template")
    p.add_argument("--stop-frac", type=float, default=0.9, help="stop a batch once this share of rows finished (0 = off)")
    p.add_argument("--attn", default="eager")
    p.add_argument("--loader", choices=["multimodal", "causal"], default="multimodal")
    p.add_argument("--deadline-s", type=float, default=0.0, help="wall-clock limit per (arm, pass) in seconds; 0 = none (round 1: 700)")
    p.add_argument("--backend", choices=["hf", "stub"], default="hf")
    p.add_argument("--out", default=os.environ.get("EVAL_OUT", "/tmp/halo-interp-eval"), help="output dir; must be outside the repo tree")
    p.add_argument("--dry-run", action="store_true", help="validate everything that needs no model; write nothing")
    return p


def normalise(a):
    # Judges may pass a seed (and, if they loop seeds themselves, a repeat count) via the environment
    # without editing the written command. Env wins over the flags in the manifest.
    if os.environ.get("SEED") not in (None, ""):
        a.seed = int(os.environ["SEED"])
    if os.environ.get("REPEATS") not in (None, ""):
        a.repeats = int(os.environ["REPEATS"])
    a.adapter = "" if a.adapter.lower() == "none" else a.adapter
    arms = [x for x in a.arms.split(",") if x] or (["base", "trained"] if (a.adapter or a.backend == "stub") else ["base"])
    bad = [x for x in arms if x not in ("base", "trained")]
    if bad:
        raise SystemExit(f"error: unknown arm {bad}; use base,trained")
    if "trained" in arms and not a.adapter and a.backend != "stub":
        raise SystemExit("error: arm 'trained' needs --adapter")
    if a.repeats < 1 or a.n_targets < 1 or a.rounds < 1 or a.limit < 1:
        raise SystemExit("error: --repeats, --n-targets, --rounds, --limit must be >= 1")
    if a.target_seed_start < 20000 or a.target_seed_start + a.n_targets > 20100:
        raise SystemExit("error: held-out target seeds are 20000..20099 (training seeds start at 100000, frozen headroom set is 7700-7735)")
    out = Path(a.out).resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"error: --out {out} is inside the repository tree; write outputs elsewhere")
    a.arms_list = arms
    return a


def protocol(a):
    return {"target_seeds": [a.target_seed_start, a.target_seed_start + a.n_targets - 1], "n_targets": a.n_targets, "tool_rounds": a.rounds,
            "tool_calls": a.limit, "max_new_tokens_per_turn": a.cap, "temperature": a.temperature, "top_p": a.top_p,
            "reasoning_effort": a.effort, "stop_frac": a.stop_frac, "attn_implementation": a.attn, "batch_max": MAX_BATCH,
            "mem_budget": MEM_BUDGET, "deadline_s_per_pass": a.deadline_s or None, "parser": "strict (tools.py)",
            "serving": "transformers.generate + peft (no vLLM)"}


def dry_run(a):
    seeds = list(range(a.target_seed_start, a.target_seed_start + a.n_targets))
    pairs = [make_target(s) for s in seeds]
    # every target's gold claim must score success through the real scorer (checks the env wiring without a model)
    for t, gt in pairs:
        k = int(gt["output"][1]); eff = actual_effect(t, gt["components"], k)
        claim = {"output": gt["output"], "components": ", ".join(gt["components"]), "function": gt["function"], "ablation_effect": f"{eff:.2f}",
                 "components_list": list(gt["components"]), "effect": round(eff, 2)}
        assert score(t, gt, {"final": {"claim": claim}})["bucket"] == "success", f"gold claim fails on seed {t['seed']}"
    plen = [len(first_prompt(t, a.limit, a.rounds)) for t, _ in pairs]
    problems = []
    if a.backend == "hf":
        for mod in ("torch", "transformers", "peft"):
            if importlib.util.find_spec(mod) is None:
                problems.append(f"python module '{mod}' is not installed")
        if a.adapter and os.path.isdir(a.adapter) and not os.path.isfile(os.path.join(a.adapter, "adapter_config.json")):
            problems.append(f"{a.adapter} has no adapter_config.json")
    print(json.dumps({"dry_run": True, "arms": a.arms_list, "repeats": a.repeats, "seed": a.seed, "model": a.model, "revision": a.revision or None,
                      "adapter": a.adapter or None, "backend": a.backend, "targets": len(pairs), "gold_claims_score_success": len(pairs),
                      "first_prompt_chars": [min(plen), max(plen)], "passes": a.repeats * len(a.arms_list), "out": str(Path(a.out).resolve()),
                      "protocol": protocol(a), "problems": problems}, indent=1))
    return 1 if problems else 0


def run_eval(a, backend, log=print):
    """Run all (repeat, arm) passes. Returns the metrics dict; writes metrics.json after every pass."""
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.target_seed_start, a.target_seed_start + a.n_targets))
    targets = [make_target(s)[0] for s in seeds]
    per = {arm: [] for arm in a.arms_list}
    meta = {"schema": SCHEMA, "model": a.model, "revision": a.revision or None, "adapter": a.adapter or None, "backend": a.backend,
            "seed": a.seed, "repeats": a.repeats, "protocol": protocol(a), "started_unix": round(time.time())}

    def write(done):
        arms = {arm: M.arm_summary(per[arm]) for arm in a.arms_list if per[arm]}
        m = dict(meta, complete=done, arms=arms, passes_done=sum(len(v) for v in per.values()))
        if "base" in arms and "trained" in arms:
            b, t = arms["base"], arms["trained"]
            m["difference"] = M.newcombe_diff(b["solved_total"], b["n_total"], t["solved_total"], t["n_total"])
        (out / "metrics.json").write_text(json.dumps(m, indent=1))
        return m

    for rep in range(a.repeats):                 # repeats outermost: both arms advance together if a budget cuts the run short
        for arm in a.arms_list:
            state = {"oom": None, "skipped_deadline": 0}
            deadline = time.time() + a.deadline_s if a.deadline_s else None
            t0 = time.time()
            recs = run_loop(targets, backend.gen_fn(arm, rep, deadline, state), lambda r, n: a.cap, log=lambda m: log(f"[eval] {arm} rep {rep} {m}"),
                            rounds=a.rounds, limit=a.limit)
            s = M.repeat_summary(recs)
            s.update({"repeat": rep, "sampling_seed": a.seed + rep, "seconds": round(time.time() - t0, 1), "oom": state["oom"],
                      "skipped_deadline_turns": state["skipped_deadline"]})
            per[arm].append(s)
            d = out / arm / f"repeat{rep}"; d.mkdir(parents=True, exist_ok=True)
            (d / "records.json").write_text(json.dumps(recs))
            rows, _ = M.score_records(recs)
            (d / "scored.json").write_text(json.dumps(rows, indent=1))
            write(False)
            log(f"[eval] {arm} repeat {rep}: solved {s['solved']}/{s['n']} buckets {s['buckets']} ({s['seconds']}s)")
    m = write(True)
    for arm in a.arms_list:
        r = m["arms"][arm]
        print(f"SCORE {arm} {r['score']:.4f}   (solved {r['solved_total']}/{r['n_total']} over {r['repeats']} repeat(s); wilson95 {r['wilson95_pooled']})")
    print(f"METRICS_JSON {out / 'metrics.json'}")
    return m


def main(argv=None):
    a = normalise(build_parser().parse_args(argv))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if a.dry_run:
        return dry_run(a)
    backend = StubBackend(a) if a.backend == "stub" else HFBackend(a)
    run_eval(a, backend)
    return 0


if __name__ == "__main__":
    sys.exit(main())

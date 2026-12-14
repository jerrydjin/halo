"""HF/peft reference scorer: per-token log-probs of one fixed sequence (hf_ref.json "score") under Inkling-2-Mini + ckpt50 and under the base
(the same PeftModel inside disable_adapter()), on the halo image. One model load; the live lora_B fingerprint must equal the file's before scoring.
Pure python, CPU-importable (torch is imported inside the scoring and twin functions); compare_lp.py sets the result against the vLLM smoke."""
import contextlib, json, os, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (HERE.parent / "modal", HERE.parent / "forced_stop_train"):          # local checkout; in the container both modules sit in /code
    if _d.is_dir() and str(_d) not in sys.path: sys.path.append(str(_d))
import fs_eval_stage as S
import pivot_modal_lib as L

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
CKPT50 = "/mnt/halo/checkpoints/interp-pivot-grpo-lora/checkpoint-50"
ADAPTER_NAME = S.FIRST_ADAPTER_NAME                   # PEFT's name for the adapter load_generate attaches ("default")


def score_tokens(model, prompt_ids, cont_ids):
    """Log-prob of each cont token given everything before it: one forward over prompt + cont, log_softmax, gather. Returns len(cont_ids) floats."""
    import torch
    n_p, n_c = len(prompt_ids), len(cont_ids)
    x = torch.tensor([list(prompt_ids) + list(cont_ids)], device=getattr(model, "device", "cpu"))
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, n_p - 1:n_p + n_c - 1]          # position t predicts token t + 1
        lp = torch.log_softmax(logits.float(), -1).gather(-1, x[0, n_p:].unsqueeze(-1)).squeeze(-1)
    return [float(v) for v in lp.cpu()]


def default_loader(adapter_dir):
    import run_eval
    return run_eval.load_generate(MODEL_ID, adapter_dir, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 1}, "eager")


def run_hf_score(launch, fn_timeout, dl, volume, score, out_dir, loader=None, adapter_dir=CKPT50, exit_fn=None):
    """Writes out_dir/hf_score.json {hf_base_lp, hf_lora_lp, fingerprint, since_launch_s, ...} after the load and after each arm, committing the
    volume each time. Never raises: a load, fingerprint or scoring failure is recorded under `error` / `<arm>_error`."""
    t_fn = time.time(); deadline_end = min(launch + dl - 12, t_fn + fn_timeout - 12)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = L.Guard(volume, deadline_end, exit_fn=exit_fn).start()
    res = {"id": score.get("id"), "n_prompt": len(score["prompt_ids"]), "n_cont": len(score["cont_ids"]), "adapter_dir": adapter_dir,
           "boot_s_since_launch": round(t_fn - launch, 1), "hf_base_lp": None, "hf_lora_lp": None, "fingerprint": None, "skipped": []}

    def flush():
        res["since_launch_s"] = round(time.time() - launch, 1)
        (out / "hf_score.json").write_text(json.dumps(res, indent=1))
        if volume is not None: volume.commit()
    try:
        try:
            f_sum, f_n = S.file_fingerprint(adapter_dir)
            gen, _tok = (loader or default_loader)(adapter_dir); model = gen.model
            res["load_done_since_launch"] = round(time.time() - launch, 1)
            model.set_adapter(ADAPTER_NAME); l_sum, l_n = S.live_fingerprint(model, ADAPTER_NAME)
            res["fingerprint"] = {"file_lora_B_abs_sum": f_sum, "file_lora_B_tensors": f_n, "live_lora_B_abs_sum": l_sum, "live_lora_B_tensors": l_n}
            if f_n == 0 or f_sum <= 0: raise ValueError(f"adapter {adapter_dir} has no non-zero lora_B tensors (a zero adapter is the base model)")
            if l_n != f_n or abs(l_sum - f_sum) > S.FP_REL_TOL * f_sum:
                raise ValueError(f"live lora_B fingerprint {l_sum} ({l_n} tensors) != file {f_sum} ({f_n} tensors), rel tol {S.FP_REL_TOL}")
        except Exception as e:
            res["error"] = repr(e)[:600]; flush(); return res
        flush()
        for arm in ("lora", "base"):
            if deadline_end - time.time() < 10: res["skipped"].append(arm); flush(); continue
            ctx = model.disable_adapter() if arm == "base" else contextlib.nullcontext()
            t0 = time.time()
            try:
                if arm == "lora": model.set_adapter(ADAPTER_NAME)
                with ctx: res[f"hf_{arm}_lp"] = score_tokens(model, score["prompt_ids"], score["cont_ids"])
            except Exception as e:
                res[f"{arm}_error"] = repr(e)[:600]
            res[f"{arm}_secs"] = round(time.time() - t0, 1); flush()
        res["done"] = res["hf_base_lp"] is not None and res["hf_lora_lp"] is not None; flush()
        return res
    finally:
        guard.close()


# ---------------------------------------------------------------- CPU twin (tiny fake torch model; the REAL run_hf_score body)
VOCAB = 32


def fake_tables():
    """(W, D) numpy tables: the fake model's next-token logits at a position are W[token] (+ D[token] while the adapter is on)."""
    import numpy as np
    rng = np.random.default_rng(7)
    return rng.standard_normal((VOCAB, VOCAB)), 0.5 * rng.standard_normal((VOCAB, VOCAB))


def reference_logprobs(prompt_ids, cont_ids, adapter_on):
    """numpy ground truth for the fake model: log-softmax of the logits at position t, read at token t + 1."""
    import numpy as np
    W, D = fake_tables(); seq = list(prompt_ids) + list(cont_ids); out = []
    for j, t in enumerate(cont_ids):
        z = W[seq[len(prompt_ids) - 1 + j]] + (D[seq[len(prompt_ids) - 1 + j]] if adapter_on else 0.0)
        out.append(float(z[t] - z.max() - np.log(np.exp(z - z.max()).sum())))
    return out


def build_fake_peft(first_dir, events, live_scale):
    """S._FakePeft (named adapters read from the adapter file, set_adapter, disable_adapter, named_parameters) with a torch forward over fake_tables."""
    import torch
    W, D = (torch.tensor(a, dtype=torch.float32) for a in fake_tables())

    class FakeScoringPeft(S._FakePeft):
        device = "cpu"

        def __call__(self, input_ids):
            self.events.append(("forward", "base" if self.disabled else self.active))
            ids = input_ids[0]; z = W[ids] + (0.0 if self.disabled else D[ids])
            return type("O", (), {"logits": z.unsqueeze(0)})()
    return FakeScoringPeft(first_dir, events, live_scale)


class _Gen:
    def __init__(self, model): self.model = model


def hf_score_twin():
    """The REAL run_hf_score with a fake loader/PeftModel and a fake adapter file: scores match the numpy reference, base runs inside
    disable_adapter, and a fingerprint mismatch, a failing loader and a passed deadline are recorded without raising. Needs torch + numpy."""
    import numpy as np
    out = {}
    score = {"id": "twin", "prompt_ids": [1, 5, 9, 2, 7, 3], "cont_ids": [4, 11, 0, 31, 8, 8, 20]}
    with tempfile.TemporaryDirectory() as td:
        ad = os.path.join(td, "ckpt50"); S._write_fake_adapter(ad, 1.0)

        def run(kind, live_scale=None, launch=None, loader=None):
            events, vol = [], S._Vol()
            ld = loader or (lambda d: (_Gen(build_fake_peft(d, events, live_scale or {})), None))
            r = run_hf_score(launch or time.time(), 170, 158, vol, score, os.path.join(td, kind), loader=ld, adapter_dir=ad, exit_fn=lambda c: None)
            return r, events, vol

        r, ev, vol = run("good")
        ref_l, ref_b = reference_logprobs(score["prompt_ids"], score["cont_ids"], True), reference_logprobs(score["prompt_ids"], score["cont_ids"], False)
        out["lora_matches_reference"] = r["hf_lora_lp"] is not None and np.allclose(r["hf_lora_lp"], ref_l, atol=1e-4)
        out["base_matches_reference"] = r["hf_base_lp"] is not None and np.allclose(r["hf_base_lp"], ref_b, atol=1e-4)
        out["arms_differ"] = out["lora_matches_reference"] and out["base_matches_reference"] and float(np.mean(np.abs(np.subtract(ref_l, ref_b)))) > 1e-2
        fw = [e for e in ev if e[0] in ("forward", "disable", "enable")]
        out["base_inside_disable_adapter"] = fw == [("forward", ADAPTER_NAME), ("disable",), ("forward", "base"), ("enable",)]
        fp = r["fingerprint"] or {}
        out["fingerprint_recorded"] = fp.get("file_lora_B_tensors", 0) > 0 and S._close(fp["file_lora_B_abs_sum"], fp["live_lora_B_abs_sum"], 1e-9)
        saved = json.load(open(os.path.join(td, "good", "hf_score.json")))
        out["written_and_committed"] = saved.get("done") is True and saved["hf_lora_lp"] == r["hf_lora_lp"] and "since_launch_s" in saved and vol.n >= 3

        rm, evm, _ = run("mismatch", live_scale={ADAPTER_NAME: 1.01})
        out["fingerprint_mismatch_recorded"] = "live lora_B fingerprint" in rm.get("error", "") and rm["hf_lora_lp"] is None and not any(e[0] == "forward" for e in evm)

        def bad_loader(d): raise RuntimeError("load failed")
        rl, _, _ = run("loadfail", loader=bad_loader)
        out["loader_error_recorded"] = "load failed" in rl.get("error", "") and os.path.isfile(os.path.join(td, "loadfail", "hf_score.json"))

        rd, evd, _ = run("late", launch=time.time() - 10_000)
        out["deadline_skips_arms"] = rd["skipped"] == ["lora", "base"] and rd["done"] is False and not any(e[0] == "forward" for e in evd)
    out["ok"] = all(out.values())
    return out


if __name__ == "__main__":
    print(json.dumps(hf_score_twin(), indent=1))

"""Stop-token probe body: next-token P(end-of-thinking ids) after each probe input, per arm, one model load.
Arms are PEFT adapters on one PeftModel; 'base' runs inside disable_adapter(). Results flushed after every arm (deadline-safe)."""
import contextlib, json, math, time
from pathlib import Path

STOP_IDS = [200010, 200001, 200004]                    # <|end_message|>, <|message_model|>, <|content_text|>
END_MSG = 200010


def summarize(rows):
    """rows: [{arm,id,k,src,p_end,p_stop3,top1}] -> {arm: {f"{src}@k": {n, mean_p_end, mean_p_stop3, frac_top1_end}}}"""
    out = {}
    for r in rows:
        key = f"{r['src']}@{r['k']}"; a = out.setdefault(r["arm"], {}).setdefault(key, {"n": 0, "sum_end": 0.0, "sum_s3": 0.0, "top1_end": 0})
        a["n"] += 1; a["sum_end"] += r["p_end"]; a["sum_s3"] += r["p_stop3"]; a["top1_end"] += int(r["top1"] == END_MSG)
    for arm in out.values():
        for key, a in arm.items():
            arm[key] = {"n": a["n"], "mean_p_end": round(a["sum_end"] / a["n"], 5), "mean_p_stop3": round(a["sum_s3"] / a["n"], 5), "frac_top1_end": round(a["top1_end"] / a["n"], 3)}
    return out


def next_token_probs(model, ids):
    import torch
    x = torch.tensor([ids], device=model.device if hasattr(model, "device") else "cpu")
    with torch.no_grad():
        try: lg = model(input_ids=x, logits_to_keep=1).logits[0, -1]
        except TypeError: lg = model(input_ids=x).logits[0, -1]
    return torch.softmax(lg.float(), -1)


def run_probe(model, inputs, arms, out_dir, deadline, flush, log=print):
    """arms = ordered [(name, peft_adapter_name | None)]. Writes out_dir/probe_result.json after every arm."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); rows = []; res = {"arms_done": [], "done": False}

    def write():
        res["summary"] = summarize(rows); res["rows"] = rows; (out_dir / "probe_result.json").write_text(json.dumps(res)); flush()
    for name, pname in arms:
        if time.time() > deadline - 8: res["skipped_deadline"] = res.get("skipped_deadline", []) + [name]; write(); continue
        if pname is None: ctx = model.disable_adapter()
        else: model.set_adapter(pname); ctx = contextlib.nullcontext()
        t0 = time.time()
        with ctx:
            for it in inputs:
                if time.time() > deadline - 5: res["partial"] = name; break
                p = next_token_probs(model, it["input_ids"])
                rows.append({"arm": name, "id": it["id"], "k": it["k"], "src": it["src"], "p_end": float(p[END_MSG]), "p_stop3": float(sum(p[i] for i in STOP_IDS)),
                             "top1": int(p.argmax())})
        res["arms_done"].append({"arm": name, "secs": round(time.time() - t0, 1)}); log("[probe]", name, round(time.time() - t0, 1), flush=True); write()
    res["done"] = "skipped_deadline" not in res and "partial" not in res; write(); return res


def probe_twin():
    """CPU twin: tiny fake model whose adapter flag shifts mass to END_MSG; checks the bookkeeping and the deadline path."""
    import torch, tempfile

    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.act = "default"; self.off = False; self.device = "cpu"
        def set_adapter(self, n): self.act = n
        @contextlib.contextmanager
        def disable_adapter(self):
            self.off = True
            try: yield
            finally: self.off = False
        def forward(self, input_ids, logits_to_keep=None):
            lg = torch.zeros(1, input_ids.shape[1], 200100)
            if not self.off and self.act == "grpo50" and input_ids.shape[1] < 5: lg[0, -1, END_MSG] = 20.0
            return type("O", (), {"logits": lg})()
    m = Fake(); d = tempfile.mkdtemp()
    inp = [{"id": "a", "k": 0, "src": "t", "input_ids": [1, 2, 200008]}, {"id": "a", "k": 200, "src": "t", "input_ids": list(range(10))}]
    r = run_probe(m, inp, [("grpo50", "grpo50"), ("base", None)], d, time.time() + 100, lambda: None, log=lambda *a, **k: None)
    s = r["summary"]; ok = s["grpo50"]["t@0"]["mean_p_end"] > 0.99 and s["grpo50"]["t@200"]["mean_p_end"] < 0.01 and s["base"]["t@0"]["mean_p_end"] < 0.01 and r["done"]
    r2 = run_probe(m, inp, [("grpo50", "grpo50")], d, time.time() + 1, lambda: None, log=lambda *a, **k: None)
    ok = ok and not r2["done"] and r2.get("skipped_deadline") == ["grpo50"]
    return {"ok": bool(ok)}

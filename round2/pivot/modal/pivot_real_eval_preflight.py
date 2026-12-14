"""CPU real-path preflight for E0: tiny Inkling2Loop + adapter, real Mini chat template, real L3 items, frozen scorer."""
from __future__ import annotations
import sys, time
from pathlib import Path


def eval_real_preflight(work: str, n_items: int = 2, adapter_dir: str | None = None) -> dict:
    """Load a tiny Inkling2Loop + adapter, generate on `n_items` real L3-full prompts, score with the frozen scorer."""
    import torch
    from peft import PeftModel
    import pivot_tiny_model as R
    t0 = time.time()
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    if adapter_dir is None:
        ad = work / "adapter"
        m = R.apply_lora(R.tiny_model()); m.save_pretrained(str(ad)); adapter_dir = str(ad)
    tok = R.mini_tokenizer()
    model = PeftModel.from_pretrained(R.tiny_model(), adapter_dir)
    model.eval()
    root = Path("/workspace/halo-staging")
    if not (root / "ladder").is_dir():
        # Modal eval image: /code/{ladder,eval,interp,round2}
        root = Path("/code")
    for p in (root / "ladder", root / "interp", root / "round2", root / "eval",
              Path("/code"), Path("/code/ladder"), Path("/code/eval"), Path("/code/interp"), Path("/code/round2")):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import pivot_stage_eval as E
    from ladder_score import score_text
    items = E.l3_items()[:n_items]
    recs = []
    with torch.no_grad():
        for it in items:
            msgs = [{"role": "user", "content": it["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=0.1)
            raw = tok(text, add_special_tokens=False)["input_ids"]
            cap = R.TINY_TEXT["unpadded_vocab_size"] - 1
            ids = torch.tensor([[1 + (i % cap) for i in raw[:64]]], dtype=torch.long)
            # Greedy decode via the same use_cache=False forward as the passing train preflight.
            # model.generate() on this hopper image calls CUDA-only causal_conv1d even with use_cache=False.
            cur = ids
            for _ in range(16):
                logits = model(input_ids=cur, use_cache=False).logits[:, -1, :]
                cur = torch.cat([cur, logits.argmax(-1, keepdim=True)], dim=-1)
            n_new = int(cur.shape[1] - ids.shape[1])
            out_text = tok.decode([min(int(x), 200000) for x in cur[0, ids.shape[1]:].tolist()])
            fin = n_new < 16
            recs.append((it, n_new, fin, score_text(it, out_text, fin)))
    scored = [{"id": it["id"], "n_tokens": n, "finished": fin, "bucket": sc.get("bucket"), "ok": bool(sc.get("ok"))} for it, n, fin, sc in recs]
    return {
        "ok": len(scored) == n_items and all("bucket" in r for r in scored),
        "n_items": len(scored), "rows": scored, "adapter_dir": adapter_dir,
        "secs": round(time.time() - t0, 1),
    }

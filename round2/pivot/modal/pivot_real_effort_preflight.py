"""CPU preflight for the e0_effort probe: real Mini chat template, real E0 L3 items, effort line verified at 0.2, 0.1, 0.9 and unset (default 0.9). No GPU, no Modal required when called locally."""
from __future__ import annotations
import re, sys
from pathlib import Path


def _tokdir():
    here = Path(__file__).resolve()
    cands = [
        here.parents[1] / "tok",
        Path("/code/tok"),
        Path("/workspace/halo-staging/round2/pivot/tok"),
        Path("/workspace/halo-pkg/mini-tok"),
        Path("/workspace/mini-tok"),
    ]
    for p in cands:
        if (p / "tokenizer.json").is_file() and (p / "chat_template.jinja").is_file():
            return str(p)
    raise FileNotFoundError("Mini tokenizer + chat_template.jinja not found")


def _effort_line(text: str):
    m = re.search(r"Thinking effort level: ([0-9.]+)", text)
    return m.group(0) if m else None, (float(m.group(1)) if m else None)


def effort_render_preflight(n_items: int = 1) -> dict:
    """Render real L3-full E0 prompts through the Mini template at 0.2, 0.1, 0.9 and unset."""
    from transformers import AutoTokenizer
    tokdir = _tokdir()
    tok = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=True)
    root = Path("/workspace/halo-staging")
    if not (root / "ladder").is_dir():
        root = Path("/code")
    cands = [root / "ladder", root / "interp", root / "round2",
             Path("/code"), Path("/code/ladder"), Path("/code/interp")]
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        cands.append(here.parents[3] / "ladder")
    for p in cands:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import pivot_stage_eval as E
    items = E.l3_items()[:n_items]
    rows = []
    ok = True
    for it in items:
        msgs = [{"role": "user", "content": it["prompt"]}]
        cases = [("set", 0.2, 0.2), ("set", 0.1, 0.1), ("set", 0.9, 0.9), ("unset", None, 0.9)]
        for kind, kw, expect in cases:
            kwargs = {} if kw is None else {"reasoning_effort": kw}
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
            line, got = _effort_line(text)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            match = got == expect
            ok = ok and match
            rows.append({"id": it["id"], "kind": kind, "kwarg": kw, "expected": expect, "got": got,
                         "line": line, "n_tokens": n, "ok": match, "head": text[:220]})
    # 0.1 vs 0.9 must differ in the effort line even when n_tokens is identical
    lines = {r["kwarg"]: r["got"] for r in rows if r["id"] == items[0]["id"]}
    distinct = lines.get(0.1) != lines.get(0.9) != None
    return {"ok": bool(ok and distinct), "tokdir": tokdir, "n_items": len(items), "rows": rows,
            "note": "token counts for 0.1/0.2/0.9 are typically identical; the effort line string is the check."}

"""Shared helpers for the forced-stop training prep (variant P and the combined arm). Pure python: no torch, no network.

Token facts (Mini tokenizer, asserted in the builders): <|message_model|>=200001, <|content_thinking|>=200008, <|end_message|>=200010,
<|content_text|>=200004, <|content_model_end_sampling|>=200006 (= eos). End-of-thinking triple = [200010, 200001, 200004]."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
REPO = PIVOT.parent.parent

MM, CT, END, CTX, EOS = 200001, 200008, 200010, 200004, 200006
HEADER_IDS = [MM, CT]
END_TRIPLE = [END, MM, CTX]
CLOSE_IDS = [END, EOS]
HEADER = "<|message_model|><|content_thinking|>"
END_TRIPLE_TEXT = "<|end_message|><|message_model|><|content_text|>"
END_TEXT = "<|end_message|>"
CLOSE_TEXT = "<|end_message|><|content_model_end_sampling|>"
SPECIAL_MIN = 199998          # Mini's added tokens are 199998..200057 (tok/tokenizer_config.json added_tokens_decoder)
SPECIAL_MAX = 200057

# Hard leak guard: training seeds come from the S1 main pool only; reserved screen / eval seeds may never appear.
SEED_RANGE = (300000, 400000)
RESERVED_SEED_RANGES = ((20000, 20100), (7700, 7736), (400000, 400120))


def is_special(tok_id, tokenizer=None) -> bool:
    if SPECIAL_MIN <= tok_id <= SPECIAL_MAX:
        return True
    ids = getattr(tokenizer, "all_special_ids", None) if tokenizer is not None else None
    return bool(ids) and tok_id in ids


def check_seed(seed: int) -> None:
    """Raises AssertionError when a seed is outside the training pool or inside a reserved screen/eval range."""
    seed = int(seed)
    assert SEED_RANGE[0] <= seed < SEED_RANGE[1], f"LEAK GUARD: seed {seed} outside the training pool [{SEED_RANGE[0]}, {SEED_RANGE[1]})"
    for lo, hi in RESERVED_SEED_RANGES:
        assert not (lo <= seed < hi), f"LEAK GUARD: seed {seed} is in the reserved range {lo}..{hi - 1}"


def check_seeds(seeds) -> int:
    n = 0
    for s in seeds:
        check_seed(s); n += 1
    return n


# ---------------------------------------------------------------- tokenizer
def default_tokdir() -> Path:
    env = os.environ.get("PIVOT_TOKDIR")
    cands = [Path(env)] if env else []
    cands += [PIVOT / "tok", Path("/code/tok"), Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")) / "round2/pivot/tok"]
    for c in cands:
        if (c / "tokenizer.json").is_file():
            return c
    raise FileNotFoundError(f"Mini tokenizer (tokenizer.json) not found in {[str(c) for c in cands]}; set PIVOT_TOKDIR")


def load_tokenizer(tokdir=None):
    from transformers import AutoTokenizer  # heavy, optional: the builders accept an injected tokenizer
    return AutoTokenizer.from_pretrained(str(tokdir or default_tokdir()), trust_remote_code=True)


def enc(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


def dec(tok, ids) -> str:
    return tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def assert_special_ids(tok) -> None:
    """The five special tokens the design rests on are single tokens with the expected ids."""
    want = {"<|message_model|>": MM, "<|content_thinking|>": CT, "<|end_message|>": END, "<|content_text|>": CTX, "<|content_model_end_sampling|>": EOS}
    for text, i in want.items():
        got = enc(tok, text)
        assert got == [i], f"special token {text} encodes to {got}, expected [{i}]"
    eos = getattr(tok, "eos_token_id", None)
    assert eos in (None, EOS), f"tokenizer eos {eos} != {EOS}"


# ---------------------------------------------------------------- Halo patches (pure functions, installed by fs_offline_grpo)
def is_bounded_length(n) -> bool:
    """Same rule as halo.models.introspection.context_window.is_bounded_length: unset or non-positive = no cap."""
    return n is not None and n > 0


def no_eos_close_completions(completion_ids, tokenizer, eos_token_ids, max_completion_length):
    """Replacement for halo.data.pipeline.prompt_completion._close_completions: NEVER appends an eos, only truncates to
    max_completion_length (the original's `[:max]`). Contrast rows are mid-thought slices and must not be taught an eos;
    forced rows already end in <|end_message|><|content_model_end_sampling|>."""
    if not is_bounded_length(max_completion_length):
        return [list(ids) for ids in completion_ids]
    return [list(ids)[:max_completion_length] for ids in completion_ids]


def is_prerendered_row(row) -> bool:
    return isinstance(row.get("prompt"), str)


def passthrough_render_row(row, *_, **__):
    """Replacement for render_offline_grpo_row on pre-rendered rows: returns the row unchanged (no chat template)."""
    comps = row.get("completions")
    assert isinstance(comps, list) and all(isinstance(c, str) for c in comps), "pre-rendered row: completions must be a list of str"
    return row


# ---------------------------------------------------------------- advantages
def _rankdata_average(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); ranks = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def local_group_advantages(rewards, method):
    """Pure-python twin of halo.trainers.grpo.objective.advantages.compute_group_advantages(rewards, method, 0.0) for
    z_norm and quantile_norm (used only when halo/torch cannot be imported; a test pins it to Halo's when both exist)."""
    r = [float(x) for x in rewards]; n = len(r)
    assert all(math.isfinite(x) for x in r)
    if method == "z_norm":
        mean = sum(r) / n
        std = statistics.stdev(r) if n > 1 else 1.0
        adv = [(x - mean) / (std + 1e-4) for x in r]
    elif method == "quantile_norm":
        nd = statistics.NormalDist(); adv = [nd.inv_cdf((rk - 0.5) / n) for rk in _rankdata_average(r)]
    else:
        raise ValueError(f"local twin implements z_norm and quantile_norm only, not {method!r}")
    return [max(-10.0, min(10.0, a)) for a in adv]


def group_advantages(rewards, method):
    """-> (advantages, impl). Halo's own function when importable, else the local twin."""
    try:
        sys.path.insert(0, str(REPO))
        from halo.trainers.grpo.objective.advantages import compute_group_advantages
        return list(compute_group_advantages(list(rewards), method, 0.0)), "halo"
    except ImportError:
        return local_group_advantages(rewards, method), "local_twin"


# ---------------------------------------------------------------- io / stats
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mmm(xs):
    xs = list(xs)
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "max": max(xs), "mean": round(statistics.mean(xs), 3)}

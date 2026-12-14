#!/usr/bin/env python3
"""Score a model (or adapter) on a JSONL eval set. No network APIs at eval time.

Intended for the stock Halo 1.3.0 image (transformers 5.24.1, peft 0.22.0, torch 2.11).
Use --mock to exercise the scorer without loading a model. In mock mode token counts
use a whitespace / special-token stub unless a tokenizer is passed in.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from thinking import (
    DEFAULT_ANSWER_START,
    DEFAULT_THINK_END,
    DEFAULT_THINK_START,
    WhitespaceTokenizer,
    count_tokens,
    split_output,
)
from report import breakdown, format_table
from verifiers import VERIFIERS, classify_answer, get_verifier

REQUIRED_SAMPLING = ("temperature", "top_p", "max_new_tokens", "chat_template_kwargs")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise SystemExit(f"{path}:{line_no}: each line must be a JSON object")
            items.append(item)
    if not items:
        raise SystemExit(f"{path}: no items")
    return items


def load_sampling(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: cannot read sampling file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"error: {path} must be a JSON object")
    missing = [key for key in REQUIRED_SAMPLING if key not in data]
    if missing:
        raise SystemExit(f"error: {path} missing {', '.join(missing)}")
    if not isinstance(data["chat_template_kwargs"], dict):
        raise SystemExit(f"error: {path} chat_template_kwargs must be an object")
    if not isinstance(data["max_new_tokens"], int) or data["max_new_tokens"] < 1:
        raise SystemExit(f"error: {path} max_new_tokens must be a positive integer")
    return data


def item_prompt(item: dict[str, Any]) -> str:
    if isinstance(item.get("prompt"), str):
        return item["prompt"]
    messages = item.get("messages")
    if isinstance(messages, list):
        parts = []
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                parts.append(message["content"])
            elif isinstance(message, dict) and isinstance(message.get("content"), list):
                for part in message["content"]:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        parts.append(part["text"])
        if parts:
            return "\n".join(parts)
    raise SystemExit(f"item {item.get('id', '<unknown>')}: needs a 'prompt' string or 'messages'")


def mock_output(item: dict[str, Any], model: str, seed: int, seed_index: int, effort: Any = None) -> str:
    payload = item.get("mock_output")
    if payload is None:
        raise SystemExit(
            f"item {item.get('id', '<unknown>')}: --mock requires a 'mock_output' field"
        )
    if isinstance(payload, dict) and not _is_plain_output_dict(payload):
        key = f"{model}@{effort:g}" if isinstance(effort, (int, float)) else f"{model}@{effort}"
        if effort is not None and key in payload:
            payload = payload[key]  # per reasoning_effort mock outputs
        elif model in payload:
            payload = payload[model]
        elif "default" in payload:
            payload = payload["default"]
    if isinstance(payload, list):
        if seed_index < len(payload):
            payload = payload[seed_index]
        else:
            raise SystemExit(
                f"item {item.get('id', '<unknown>')}: no mock_output for seed index {seed_index}"
            )
    if not isinstance(payload, str):
        raise SystemExit(
            f"item {item.get('id', '<unknown>')}: mock_output must resolve to a string"
        )
    return payload


def _is_plain_output_dict(payload: dict) -> bool:
    # allow {"0": "...", "1": "..."} keyed by seed, but not model-name maps mixed in
    return payload and all(str(key).isdigit() for key in payload)


def make_frac_stop(prompt_len: int, eos_ids, frac: float):
    """Stop the whole batch once >= frac of rows have produced an EOS token (the slow tail is cut, flagged unfinished).
    Used by the interp 4-round run to fit a wall-clock budget; off unless sampling sets stop_frac."""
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


def load_generate(model_id: str, adapter: str | None, sampling: dict[str, Any], attn_implementation: str):
    """Load a local/Hub checkpoint. Callers must already have weights on disk or in cache."""
    import torch

    tokenizer = None
    model = None
    processor = None
    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None) or processor
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    except ImportError:  # only if the multimodal auto classes are missing; real load errors must surface
        from transformers import AutoModelForCausalLM, AutoTokenizer

        processor = None
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None and eos_id is not None and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    timing: list[dict[str, Any]] = []

    def render(prompt: str, template_kwargs: dict[str, Any]) -> str:
        apply = getattr(processor or tokenizer, "apply_chat_template", None)
        if apply is None:
            return prompt
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]  # list = multi-turn messages
        return apply(msgs, tokenize=False, add_generation_prompt=True, **template_kwargs)

    def generate(prompts: list[str], seed: int, sp: dict[str, Any] | None = None) -> list[tuple[str, int, bool]]:
        """Batched generation. Returns (text, n_new_tokens, finished) per prompt; finished = EOS was produced.
        `sp` overrides the sampling dict given at load time (used to change reasoning_effort without reloading)."""
        sp = sp or sampling
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        kwargs = dict(sp.get("chat_template_kwargs") or {})
        enc = tokenizer([render(p, kwargs) for p in prompts], return_tensors="pt", padding=True,
                        add_special_tokens=False)
        device = next(model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items() if hasattr(v, "to")}
        prompt_len = enc["input_ids"].shape[1]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=sp["max_new_tokens"],
                do_sample=sp.get("temperature", 0) not in (0, 0.0),
                temperature=sp["temperature"],
                top_p=sp["top_p"],
                pad_token_id=pad_token_id,
                **({"max_time": sp["max_time"]} if sp.get("max_time") else {}),  # optional wall-clock cap (probe only)
                **({"stopping_criteria": __import__("transformers").StoppingCriteriaList([make_frac_stop(
                    prompt_len, getattr(model.generation_config, "eos_token_id", None) or eos_id, sp["stop_frac"])])}
                   if sp.get("stop_frac") else {}),
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        results = []
        for row in out[:, prompt_len:]:
            row = row[row != pad_token_id] if pad_token_id is not None else row
            results.append((tokenizer.decode(row, skip_special_tokens=False), int(row.shape[0]),
                            bool((row == eos_id).any())))
        timing.append({"effort": (sp.get("chat_template_kwargs") or {}).get("reasoning_effort"), "seed": seed,
                       "n_prompts": len(prompts), "prompt_len_padded": int(prompt_len), "seconds": secs,
                       "steps": int(out.shape[1] - prompt_len), "new_tokens": sum(r[1] for r in results)})
        return results

    generate.timing = timing
    generate.model, generate.processor, generate.render = model, processor, render  # for adapter toggling / loss checks
    return generate, tokenizer


def score_items(
    items: list[dict[str, Any]],
    outputs: list[str],
    n_new_tokens: list[int],
    verify,
    tokenizer,
    sampling: dict[str, Any],
    think_start: str,
    think_end: str,
    answer_start: str = DEFAULT_ANSWER_START,
    finished: list[bool] | None = None,
) -> dict[str, Any]:
    per_item = []
    correct = 0
    max_new = sampling["max_new_tokens"]
    fin = finished if finished is not None else [None] * len(items)
    for item, output, n_new, did_finish in zip(items, outputs, n_new_tokens, fin, strict=True):
        split = split_output(
            output,
            think_start=think_start,
            think_end=think_end,
            answer_start=answer_start,
        )
        thinking_tokens = count_tokens(tokenizer, split.thinking)
        answer_tokens = count_tokens(tokenizer, split.answer)
        total_tokens = n_new if n_new >= 0 else count_tokens(tokenizer, output)
        truncated = (not did_finish) if did_finish is not None else total_tokens >= max_new  # no EOS = cut off
        item_verify = get_verifier(item.get("verifier", "exact_answer")) if verify is None else verify
        ok = bool(item_verify(item, output))
        cls = classify_answer(output)
        correct += int(ok)
        per_item.append(
            {
                "id": item.get("id"),
                "difficulty": item.get("difficulty"),
                "answerable": item.get("answerable"),
                "correct": ok,
                "abstained": cls["abstained"],
                "committed": cls["committed"],
                "thinking_tokens": thinking_tokens,
                "answer_tokens": answer_tokens,
                "total_tokens": total_tokens,
                "truncated": truncated,
                "output": output,
            }
        )
    n = len(items)
    thinking = [row["thinking_tokens"] for row in per_item]
    totals = [row["total_tokens"] for row in per_item]
    return {
        "n": n,
        "n_correct": correct,
        "score": 100.0 * correct / n,
        "mean_thinking_tokens": statistics.fmean(thinking),
        "median_thinking_tokens": statistics.median(thinking),
        "mean_total_tokens": statistics.fmean(totals),
        "median_total_tokens": statistics.median(totals),
        "n_truncated": sum(row["truncated"] for row in per_item),
        "items": per_item,
    }


def evaluate(items, seeds, sampling, generate, tokenizer, verify, think_start, think_end, answer_start,
             batch_size, mock_model=None):
    """Generate (real or mock) and score every item for every seed. Returns per-seed result dicts."""
    effort = sampling["chat_template_kwargs"].get("reasoning_effort")
    per_seed = []
    for seed_index, seed in enumerate(seeds):
        outputs, n_new_tokens, finished = [], [], []
        if mock_model is not None:
            for item in items:
                text = mock_output(item, mock_model, seed, seed_index, effort)
                outputs.append(text)
                n_new_tokens.append(count_tokens(tokenizer, text))
            finished = None
        else:
            for lo in range(0, len(items), batch_size):
                for text, n_new, fin in generate([item_prompt(i) for i in items[lo:lo + batch_size]], seed, sampling):
                    outputs.append(text)
                    n_new_tokens.append(n_new)
                    finished.append(fin)
        result = score_items(items, outputs, n_new_tokens, verify, tokenizer, sampling, think_start=think_start,
                             think_end=think_end, answer_start=answer_start, finished=finished)
        result["seed"] = seed
        per_seed.append(result)
    return per_seed


def summarize(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [row["score"] for row in per_seed]
    all_thinking = [item["thinking_tokens"] for row in per_seed for item in row["items"]]
    all_total = [item["total_tokens"] for row in per_seed for item in row["items"]]
    return {
        "mean": statistics.fmean(scores),
        "sd": statistics.stdev(scores) if len(scores) >= 2 else 0.0,
        "mean_thinking_tokens": statistics.fmean(all_thinking),
        "median_thinking_tokens": statistics.median(all_thinking),
        "mean_total_tokens": statistics.fmean(all_total),
        "median_total_tokens": statistics.median(all_total),
        **{k: v for k, v in breakdown([row["items"] for row in per_seed])["overall"].items()
           if k in ("false_abstain_rate", "correct_abstain_rate", "truncation_rate")},
        "by_difficulty": breakdown([row["items"] for row in per_seed])["by_difficulty"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub id or local path")
    parser.add_argument("--adapter", default=None, help="optional PEFT adapter path")
    parser.add_argument("--data", required=True, type=Path, help="JSONL eval set")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sampling", required=True, type=Path, help="sampling.json")
    parser.add_argument("--verifier", default="auto", choices=sorted(VERIFIERS) + ["auto"],
                        help="auto = each item's own 'verifier' field (default exact_answer)")
    parser.add_argument("--batch-size", type=int, default=16, help="real-model generation batch size")
    parser.add_argument("--quiet", action="store_true", help="print one summary line only")
    parser.add_argument("--think-start", default=DEFAULT_THINK_START)
    parser.add_argument("--think-end", default=DEFAULT_THINK_END)
    parser.add_argument("--answer-start", default=DEFAULT_ANSWER_START)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="do not load a model; use each item's mock_output and the whitespace tokenizer",
    )
    parser.add_argument("--attn-implementation", default="eager",
                        help="Inkling2 loop supports neither sdpa nor flash in stock transformers 5.24.1 (verified)")
    args = parser.parse_args(argv)

    # Token-id forms: if the flag is an int string, wrap it as a numeric marker name.
    # Real token-id splitting is applied after a real tokenizer is loaded.
    think_start, think_end = args.think_start, args.think_end
    items = load_jsonl(args.data)
    sampling = load_sampling(args.sampling)
    verify = None if args.verifier == "auto" else get_verifier(args.verifier)
    effort = sampling["chat_template_kwargs"].get("reasoning_effort")

    tokenizer: Any
    generate = None
    if args.mock:
        tokenizer = WhitespaceTokenizer()
        tokenizer_name = "whitespace-stub"
    else:
        generate, tokenizer = load_generate(
            args.model, args.adapter, sampling, args.attn_implementation
        )
        tokenizer_name = type(tokenizer).__name__
        think_start = _resolve_marker(think_start, tokenizer)
        think_end = _resolve_marker(think_end, tokenizer)

    per_seed = evaluate(items, args.seeds, sampling, generate, tokenizer, verify, think_start, think_end,
                        args.answer_start, args.batch_size, args.model if args.mock else None)

    stats = summarize(per_seed)
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "data": str(args.data),
        "verifier": args.verifier,
        "mock": args.mock,
        "tokenizer": tokenizer_name,
        "think_start": think_start,
        "think_end": think_end,
        "sampling": sampling,
        "seeds": args.seeds,
        **stats,
        "timing": getattr(generate, "timing", None),
        "per_seed": [
            {
                key: row[key]
                for key in (
                    "seed",
                    "score",
                    "n",
                    "n_correct",
                    "mean_thinking_tokens",
                    "median_thinking_tokens",
                    "mean_total_tokens",
                    "median_total_tokens",
                    "n_truncated",
                )
            }
            for row in per_seed
        ],
        "details": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}  tokenizer={tokenizer_name}  effort={effort}")
    print(
        f"accuracy mean={stats['mean']:.2f} sd={stats['sd']:.2f}  "
        f"thinking mean={stats['mean_thinking_tokens']:.1f} median={stats['median_thinking_tokens']:.1f}  "
        f"total mean={stats['mean_total_tokens']:.1f} median={stats['median_total_tokens']:.1f}  "
        f"truncated={stats['truncation_rate']:.1f}%"
    )
    if args.quiet:
        return 0
    for row in summary["per_seed"]:
        print(f"  seed {row['seed']}: acc={row['score']:.2f} ({row['n_correct']}/{row['n']})  "
              f"think mean={row['mean_thinking_tokens']:.1f} med={row['median_thinking_tokens']:.1f}  "
              f"total mean={row['mean_total_tokens']:.1f} med={row['median_total_tokens']:.1f}  "
              f"truncated={row['n_truncated']}")
    if stats["by_difficulty"]:
        print(format_table([("run", {"overall": breakdown([r["items"] for r in per_seed])["overall"],
                                     "by_difficulty": stats["by_difficulty"]})]))
    return 0


def _resolve_marker(value: str, tokenizer) -> str:
    """Allow --think-start 200008 (token id) when a real tokenizer is present."""
    if value.lstrip("-").isdigit() and hasattr(tokenizer, "decode"):
        return tokenizer.decode([int(value)], skip_special_tokens=False)
    return value


if __name__ == "__main__":
    sys.exit(main())

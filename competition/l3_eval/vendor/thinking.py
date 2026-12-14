"""Split a generation into thinking vs answer using configurable markers."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_THINK_START = "<|content_thinking|>"
DEFAULT_THINK_END = "<|end_message|>"
DEFAULT_ANSWER_START = "<|content_text|>"
DEFAULT_ANSWER_END = "<|end_message|>"
EOS_MARKERS = ("<|content_model_end_sampling|>",)

SPECIAL = re.compile(r"(<\|[^|]+?\|>)")


@dataclass(frozen=True)
class Split:
    thinking: str
    answer: str
    raw: str


class WhitespaceTokenizer:
    """Stub tokenizer for --mock when the real model tokenizer is not on disk.

    Each `<|special|>` marker is one token; every other whitespace-separated
    chunk is one token. encode() returns the token strings themselves, so
    len(encode(text)) is the count.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        if not text:
            return []
        tokens: list[str] = []
        for chunk in SPECIAL.split(text):
            if not chunk:
                continue
            if chunk.startswith("<|") and chunk.endswith("|>"):
                tokens.append(chunk)
            else:
                tokens.extend(chunk.split())
        return tokens

    def decode(self, ids: list[str], skip_special_tokens: bool = False) -> str:
        pieces = [p for p in ids if not (skip_special_tokens and p.startswith("<|") and p.endswith("|>"))]
        return " ".join(pieces)


def first_index(text: str, needle: str) -> int:
    return text.find(needle) if needle else -1


def split_output(
    text: str,
    think_start: str = DEFAULT_THINK_START,
    think_end: str = DEFAULT_THINK_END,
    answer_start: str = DEFAULT_ANSWER_START,
    answer_end: str = DEFAULT_ANSWER_END,
) -> Split:
    raw = text or ""
    thinking = ""
    rest = raw
    start = first_index(raw, think_start) if think_start else -1
    if start != -1:
        after = start + len(think_start)
        end = raw.find(think_end, after) if think_end else -1
        if end == -1:
            thinking = raw[after:]
            rest = ""
        else:
            thinking = raw[after:end]
            rest = raw[end + len(think_end) :]
    answer = ""
    if rest:
        a_start = first_index(rest, answer_start) if answer_start else -1
        if a_start != -1:
            after = a_start + len(answer_start)
            a_end = rest.find(answer_end, after) if answer_end else -1
            answer = rest[after:] if a_end == -1 else rest[after:a_end]
        else:
            answer = rest
            for marker in EOS_MARKERS:
                if marker in answer:
                    answer = answer.split(marker, 1)[0]
            answer = re.sub(r"<\|message_model\|>", "", answer).strip()
    return Split(thinking=thinking, answer=answer, raw=raw)


def count_tokens(tokenizer, text: str) -> int:
    if tokenizer is None:
        tokenizer = WhitespaceTokenizer()
    ids = tokenizer.encode(text or "", add_special_tokens=False)
    return len(ids)


def extract_answer_text(
    output: str,
    think_start: str = DEFAULT_THINK_START,
    think_end: str = DEFAULT_THINK_END,
) -> str:
    return split_output(output, think_start=think_start, think_end=think_end).answer.strip()

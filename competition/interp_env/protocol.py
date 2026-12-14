"""Mini response splitting and CALL-line parsing for the interp agent.
Verbatim extract (split_resp, parse_calls and their constants) of hcr/protocol.py from halo-staging, where the HCR environment lives;
only these two functions are used by the interp environment. Extracted so competition/ needs no HCR code."""
from __future__ import annotations
import json, re


TOOL_JSON = "<|content_invoke_tool_json|>"


def split_resp(text):
    """-> (thinking, answer, left_thinking).
    Mini emits one or more model messages after thinking, in three observed forms (HCR real run 1, 3 Dec):
      <|message_model|><|content_text|>ANSWER<|end_message|>      (tagged text)
      <|message_model|>ANSWER<|end_message|>                       (untagged text)
      <|message_model|>CALL x<|content_invoke_tool_json|>{"name": x, "args": {...}}<|end_message|>   (native tool call)
    All non-thinking messages are concatenated into the answer; native tool calls become CALL lines.
    left_thinking = the first thinking span was closed. Plain text without tags (mocks) = answer."""
    if "<|content_thinking|>" not in text and "<|message_model|>" not in text and "<|content_text|>" not in text:
        return "", text, True
    think, ans, left = [], [], "<|content_thinking|>" not in text
    segs = re.split(r"(<\|message_model\|>|<\|end_message\|>)", text)
    for j, body in enumerate(segs):
        if body in ("<|message_model|>", "<|end_message|>") or not body.strip():
            continue
        closed = j + 1 < len(segs) and segs[j + 1] == "<|end_message|>"
        body = body.replace("<|content_model_end_sampling|>", "")
        if body.startswith("<|content_thinking|>"):
            think.append(body[len("<|content_thinking|>"):])
            if closed:
                left = True
            continue
        left = True
        if TOOL_JSON in body:
            pre, js = body.split(TOOL_JSON, 1)
            pre = re.sub(r"(?m)^\s*CALL\s+\w+\s*$", "", pre.replace("<|content_text|>", "")).strip()
            if pre:
                ans.append(pre)
            try:
                d = json.loads(js.strip())
                ans.append(f"CALL {d.get('name')} {json.dumps(d.get('args', d.get('arguments', {})))}")
            except (json.JSONDecodeError, AttributeError):
                ans.append(f"CALL {js.strip()[:200]}")
            continue
        ans.append(re.sub(r"<\|[a-z_]+\|>", "", body).strip())
    return "\n".join(think), "\n".join(a for a in ans if a), left


CALL_RE = re.compile(r"^\s*(?:[-*>]\s*)?`*CALL\s+([A-Za-z_][\w]*)\s*(\{.*\})\s*`*\s*$", re.M)


def parse_calls(answer):
    calls = []
    for m in CALL_RE.finditer(answer):
        try:
            args = json.loads(m.group(2))
            if isinstance(args, dict):
                calls.append((m.group(1), args)); continue
        except json.JSONDecodeError:
            pass
        calls.append((m.group(1), {"__unparsed__": m.group(2)[:200]}))
    return calls

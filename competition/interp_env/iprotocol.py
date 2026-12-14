"""Prompts and CLAIM parsing for the interp agent. Tool-call parsing: protocol.py (all 3 Mini formats)."""
from __future__ import annotations
import json, re
from protocol import split_resp, parse_calls   # verbatim extract of hcr/protocol.py (see protocol.py)

TOOL_ROUNDS = 2


def first_prompt(target, limit, rounds=None):
    rounds = rounds or TOOL_ROUNDS
    k = target["target_output"]
    return f"""You are an interpretability researcher. A small neural network is in front of you; find the circuit that makes output {k} fire.

Network: input x = 8 binary features f0..f7, written as an 8-bit string with f0 first (e.g. 10010011 means f0=1, f3=1, f6=1, f7=1).
x -> layer L1 (neurons L1.0..L1.7, ReLU) -> layer L2 (neurons L2.0..L2.7, ReLU) -> outputs y0, y1, y2 (linear).

Tools. Write one line per call: CALL <tool> <JSON arguments>. Several calls per message are fine; you see all results in the next message.
- run {{"inputs": [bitstrings] or "all"}}  - outputs y0 y1 y2 (with "all": means over all 256 inputs)
- read_activations {{"layer": "L1" or "L2", "inputs": [bitstrings] or "all"}}  - activations (with "all": mean and fraction>0 per neuron)
- ablate {{"component": "L1.3" or "L1.3,L2.5", "inputs": "all" or [bitstrings]}}  - zero the component(s); outputs before -> after
- patch {{"component": "L2.5", "src": bitstring, "dst": bitstring}}  - run dst with the component's activation taken from src
- steer {{"component": "L1.3", "value": number, "inputs": "all" or [bitstrings]}}  - force the component's activation
At most 16 inputs per call, {limit} calls in total, {rounds} messages of calls. After that you must give your final claim.

Final claim: end your last message with exactly this block.
CLAIM
output: {k}
components: <every neuron on the causal path to {k}, e.g. L1.3, L2.5>
function: <boolean function of input features computed by the circuit, using AND / OR / NOT and f0..f7, e.g. f1 AND NOT f6>
ablation_effect: <the drop in the mean of {k} over all 256 inputs when all your components are zeroed, one number>
The claim is checked against the network: the components must be causally responsible (correlated-but-irrelevant neurons fail), the
function must be exactly right, and the scorer re-runs your ablation and compares the drop with your number.

Send your first batch of tool calls."""


def results_msg(results, used, limit, rounds_left):
    parts = [f"Results ({used} of {limit} calls used):"]
    for i, (tool, args, out) in enumerate(results, 1):
        parts.append(f"[{i}] {tool} {json.dumps(args)}\n{out}")
    if not results:
        parts.append("(no tool calls were found in your message)")
    if rounds_left > 0:
        parts.append(f"You may send {rounds_left} more message(s) of tool calls, or give your final CLAIM now if you are sure.")
    else:
        parts.append("No more tool calls. Give your final answer now, ending with the CLAIM block.")
    return "\n\n".join(parts)


def parse_claim(answer):
    txt = answer.replace("**", "").replace("`", "")
    idx = [m.start() for m in re.finditer(r"(?m)^\s*#*\s*CLAIM\s*:?\s*$", txt)]
    if not idx:
        return None
    c = {}
    for line in txt[idx[-1]:].split("\n")[1:]:
        m = re.match(r"\s*[-*]?\s*(output|components|function|ablation[_ ]effect)\s*:\s*(.*)$", line, re.I)
        if m:
            c[m.group(1).lower().replace(" ", "_")] = m.group(2).strip()
    if "components" not in c or "function" not in c:
        return None
    c["components_list"] = sorted(set(re.findall(r"L[12]\.[0-7]", c["components"])))
    num = re.search(r"-?\d+(?:\.\d+)?", c.get("ablation_effect", ""))
    c["effect"] = float(num.group(0)) if num else None
    return c

"""Agent-facing tools over a toy target. Compact outputs (Mini truncates). Every call is ledgered."""
from __future__ import annotations
import json, re
import numpy as np
from toy import Model, ALL_X, D

MAX_IN = 16
SIG = {"run": "inputs", "read_activations": "layer, inputs", "ablate": "component, inputs", "patch": "component, src, dst",
       "steer": "component, value, inputs"}
COMP_RE = re.compile(r"^(L1|L2)\.([0-7])$")


LIST_HINT = 'inputs must be "all" or a JSON list of 8-bit strings, e.g. ["10010011","00000001"]'


def parse_inputs(inputs):
    """Strict (round 1): "all", or a JSON list of 1..16 strings of exactly 8 chars 0/1. Anything else raises a short,
    recoverable error (round 0 silently split comma strings and truncated >16; the trained model leaned on that)."""
    if inputs in (None, "all", "ALL"):
        return ALL_X, "all 256"
    if isinstance(inputs, str):
        raise ValueError(f"{LIST_HINT}; got one string - put each input in its own quotes")
    if not isinstance(inputs, list):
        raise ValueError(f"{LIST_HINT}; got {type(inputs).__name__}")
    if not inputs:
        raise ValueError(f"{LIST_HINT}; got an empty list")
    if len(inputs) > MAX_IN:
        raise ValueError(f"at most {MAX_IN} inputs per call (got {len(inputs)}); split into several calls")
    xs = []
    for s in inputs:
        if not (isinstance(s, str) and re.fullmatch(r"[01]{8}", s)):
            raise ValueError(f"input {json.dumps(s)[:14]} is not an 8-bit string like \"10010011\" (f0 first, quoted)")
        xs.append([int(c) for c in s])
    return np.array(xs, dtype=np.float64), None


def one_input(s, name):
    if not (isinstance(s, str) and re.fullmatch(r"[01]{8}", s)):
        raise ValueError(f"{name} must be one 8-bit string like \"10010011\"")
    return parse_inputs([s])[0]


def bits(x):
    return "".join(str(int(v)) for v in x)


def comps(c):
    cs = [s.strip() for s in (c if isinstance(c, list) else re.split(r"[,\s]+", str(c))) if s.strip()]
    for s in cs:
        if not COMP_RE.match(s):
            raise ValueError(f"bad component '{s}' (use L1.0..L1.7 or L2.0..L2.7)")
    return cs


def f1(v):
    return f"{v:.1f}"


class InterpEnv:
    def __init__(self, target, limit=24):
        self.t = target; self.M = Model(target["params"]); self.ledger = []; self.limit = limit; self.used = 0

    def call(self, tool, args):
        e = {"i": len(self.ledger), "tool": tool, "args": args}
        self.ledger.append(e)
        if self.used >= self.limit:
            e["ok"] = False; return "ERROR: tool-call limit reached"
        fn = getattr(self, "t_" + tool, None)
        if fn is None:  # malformed calls are rejected without using budget, with a short fix-it message
            e["ok"] = False; return f"ERROR: unknown tool {tool[:20]}; tools: run, read_activations, ablate, patch, steer. Not counted."
        try:
            out = fn(**args)
        except TypeError:
            e["ok"] = False; return f"ERROR: bad arguments for {tool}; expected {SIG[tool]}. Not counted."
        except (ValueError, KeyError) as ex:
            e["ok"] = False; return "ERROR: " + str(ex)[:150] + ". Not counted."
        self.used += 1; e["ok"] = True; return out

    def _rows(self, X, Y, label):
        if len(X) == 256:
            return label
        return "\n".join(f"{bits(x)}: " + " ".join(f1(v) for v in y) for x, y in zip(X, Y))

    def _summary(self, Y):
        return "mean over all 256 inputs: " + ", ".join(f"y{i}={f1(Y[:, i].mean())}" for i in range(Y.shape[1]))

    def t_run(self, inputs):
        X, all_ = parse_inputs(inputs); y = self.M.forward(X)["y"]
        if all_: return self._summary(y)
        return "input: y0 y1 y2\n" + self._rows(X, y, "")

    def t_read_activations(self, layer, inputs):
        if layer not in ("L1", "L2"): raise ValueError("layer must be L1 or L2")
        X, all_ = parse_inputs(inputs); h = self.M.forward(X)[layer]
        if all_:
            return (f"{layer} over all 256 inputs: mean " + " ".join(f1(v) for v in h.mean(0)) +
                    " | fraction>0 " + " ".join(f"{v:.2f}" for v in (h > 1e-9).mean(0)))
        return f"input: {layer}.0..{layer}.7\n" + "\n".join(f"{bits(x)}: " + " ".join(f1(v) for v in r) for x, r in zip(X, h))

    def t_ablate(self, component, inputs="all"):
        cs = comps(component); X, all_ = parse_inputs(inputs)
        y0 = self.M.forward(X)["y"]; y1 = self.M.forward(X, ablate=cs)["y"]
        if all_:
            return (f"zero {','.join(cs)}; mean over all 256 inputs before -> after (drop): " +
                    ", ".join(f"y{i} {f1(y0[:, i].mean())} -> {f1(y1[:, i].mean())} ({f1(y0[:, i].mean() - y1[:, i].mean())})" for i in range(3)))
        return f"zero {','.join(cs)}; input: y0 y1 y2 before -> after\n" + "\n".join(
            f"{bits(x)}: {' '.join(f1(v) for v in a)} -> {' '.join(f1(v) for v in b)}" for x, a, b in zip(X, y0, y1))

    def t_patch(self, component, src, dst):
        cs = comps(component); Xs = one_input(src, "src"); Xd = one_input(dst, "dst")
        a_src = self.M.forward(Xs)
        pf = {c: a_src[c.split(".")[0]][0, int(c.split(".")[1])] for c in cs}
        yd = self.M.forward(Xd)["y"][0]; ys = a_src["y"][0]; yp = self.M.forward(Xd, patch_from=pf)["y"][0]
        return (f"patch {','.join(cs)} from {bits(Xs[0])} into {bits(Xd[0])}: y(dst)={' '.join(f1(v) for v in yd)} "
                f"y(src)={' '.join(f1(v) for v in ys)} y(patched)={' '.join(f1(v) for v in yp)}")

    def t_steer(self, component, value, inputs="all"):
        cs = comps(component); X, all_ = parse_inputs(inputs); v = float(value)
        y0 = self.M.forward(X)["y"]; y1 = self.M.forward(X, set_vals={c: v for c in cs})["y"]
        if all_:
            return (f"set {','.join(cs)}={v:g}; mean over all 256 before -> after: " +
                    ", ".join(f"y{i} {f1(y0[:, i].mean())} -> {f1(y1[:, i].mean())}" for i in range(3)))
        return f"set {','.join(cs)}={v:g}; input: y0 y1 y2 before -> after\n" + "\n".join(
            f"{bits(x)}: {' '.join(f1(q) for q in a)} -> {' '.join(f1(q) for q in b)}" for x, a, b in zip(X, y0, y1))

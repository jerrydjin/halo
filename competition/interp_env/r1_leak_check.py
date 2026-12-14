#!/usr/bin/env python3
"""Privileged-state leakage checker for round-1 SFT rows. Written independently of interp/solver_r1.py (imports nothing from it,
nor toy/tools/ground truth). For every row it rebuilds what the agent has SEEN from the transcript text alone (the tool-result
messages in the row's history), then checks the trained turn:
  * every thinking line must match one statement of a closed grammar, and every component / gate / number / input it names must
    be re-derivable from the visible tool outputs (unknown line = violation);
  * turn 0 (no outputs yet) may not name any component, feature or gate; later turns must open with a 'Seen:' line and may not
    hedge (probably / likely / guess / suspect / hypothes / assume / I think / should be / might be);
  * CALL lines may not target an L1 neuron that the evidence has not made a candidate, or L2 neurons outside the derived search;
  * a CLAIM must equal the derived circuit, needs a completed causal test of the L1 candidates and a measured ablation drop.
Usage: r1_leak_check.py rows.jsonl [--plant N]   (--plant: copy N rows per violation type, plant leaks from ground truth, check all caught)"""
import itertools, json, os, re, sys
from collections import Counter

GATE = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "AND_NOT": lambda a, b: a & (1 - b)}
HYP = [(a, b, g) for a, b in itertools.permutations(range(8), 2) for g in GATE]
X256 = [format(i, "08b") for i in range(256)]
L2S = [f"L2.{i}" for i in range(8)]
HALF = ["L2.0,L2.1,L2.2,L2.3", "L2.4,L2.5,L2.6,L2.7"]
TOL = 0.051
HEDGE = re.compile(r"\b(probabl\w*|likely|guess\w*|suspect\w*|hypothes\w*|assum\w*|I think|should be|might be|maybe|perhaps|presumabl\w*)\b", re.I)
COMP = r"L[12]\.[0-7]"
NUM = r"-?\d+\.\d"


def gate_txt(h):
    a, b, g = h
    return {"AND": f"f{a} AND f{b}", "OR": f"f{a} OR f{b}", "AND_NOT": f"f{a} AND NOT f{b}"}[g]


def table(h):
    a, b, g = h
    return tuple(GATE[g](int(x[a]), int(x[b])) for x in X256)


def text_gate(s):
    m = re.fullmatch(r"f([0-7]) (AND NOT|AND|OR) f([0-7])", s.strip())
    return (int(m.group(1)), int(m.group(3)), {"AND NOT": "AND_NOT"}.get(m.group(2), m.group(2))) if m else None


def eq(a, b):
    return a is not None and b is not None and abs(float(a) - float(b)) <= TOL


class Seen:
    def __init__(self, prompt, results):
        self.k = int(re.search(r"makes output y([0-2])", prompt).group(1))
        self.drop, self.act, self.patch, self.steer, self.last = {}, {"L1": {}, "L2": {}}, {}, {}, []
        for j, msg in enumerate(results):
            for blk in re.split(r"\n\n(?=\[\d+\] )", msg):
                m = re.match(r"\[(\d+)\] (\w+) (\{.*?\})\n(.*)", blk, re.S)
                if not m:
                    continue
                i, tool, args, out = int(m.group(1)), m.group(2), json.loads(m.group(3)), m.group(4)
                if j == len(results) - 1:
                    self.last.append((i, tool, args, out))
                if out.startswith("ERROR:"):
                    continue
                k = self.k
                if tool == "ablate" and args.get("inputs") == "all":
                    self.drop[args["component"]] = float(re.search(rf"y{k} {NUM} -> {NUM} \(({NUM})\)", out).group(1))
                elif tool == "read_activations":
                    for line in out.split("\n"):
                        r = re.match(r"([01]{8}): (.*)$", line)
                        if r:
                            self.act[args["layer"]][r.group(1)] = [float(v) for v in r.group(2).split()]
                elif tool == "patch":
                    r = re.search(r"y\(dst\)=(\S+) (\S+) (\S+) y\(src\)=\S+ \S+ \S+ y\(patched\)=(\S+) (\S+) (\S+)", out)
                    self.patch[args["component"]] = (args["src"], args["dst"], float(r.group(1 + k)), float(r.group(4 + k)))
                elif tool == "steer":
                    r = re.search(r"\n([01]{8}): (\S+) (\S+) (\S+) -> (\S+) (\S+) (\S+)", out)
                    self.steer[args["component"]] = (r.group(1), float(args["value"]), float(r.group(2 + k)), float(r.group(5 + k)))
        self.n_results = len(results)

    # derived facts
    def driver(self):
        s = {c: v for c, v in self.drop.items() if c in L2S}
        grp = None
        if set(L2S) <= set(s):
            grp = L2S
        else:
            for h, o in ((HALF[0], HALF[1]), (HALF[1], HALF[0])):
                if self.drop.get(h, 0) >= 0.5 and self.drop.get(o, 9) <= 0.3 and set(h.split(",")) <= set(s):
                    grp = h.split(",")
        if not grp:
            return None
        best = [c for c in grp if s[c] >= 0.5]
        return best[0] if len(best) == 1 and all(s[c] <= 0.3 for c in grp if c != best[0]) else None

    def half(self):
        for h, o in ((HALF[0], HALF[1]), (HALF[1], HALF[0])):
            if self.drop.get(h, 0) >= 0.5 and self.drop.get(o, 9) <= 0.3:
                return h
        return None

    def fires(self, m):
        return {x: int(v[int(m[-1])] > 0) for x, v in self.act["L2"].items()}

    def cands(self, m):
        f = self.fires(m); xs = [x for x in f if x in self.act["L1"]]
        if not xs:
            return None, 0
        return [f"L1.{i}" for i in range(8) if all(int(self.act["L1"][x][i] > 0) == f[x] for x in xs)], len(xs)

    def gates(self, m):
        f = self.fires(m); out = {}
        for h in HYP:
            if all(GATE[h[2]](int(x[h[0]]), int(x[h[1]])) == v for x, v in f.items()):
                out.setdefault(table(h), h)
        return list(out.values())

    def effect(self, c):
        if c in self.drop:
            return abs(self.drop[c])
        if c in self.patch:
            return abs(self.patch[c][3] - self.patch[c][2])
        if c in self.steer:
            return abs(self.steer[c][3] - self.steer[c][2])
        return None

    def causal(self, m):
        c, _ = self.cands(m) if m else (None, 0)
        if not c or any(self.effect(x) is None for x in c):
            return None
        big = [x for x in c if self.effect(x) >= 0.5]
        return big[0] if len(big) == 1 and all(self.effect(x) <= 0.3 for x in c if x != big[0]) else None

    def pair_drop(self, n, m):
        j = ",".join(sorted([n, m]))
        if j in self.drop:
            return self.drop[j]
        if n in self.drop and m in self.drop and eq(self.drop[n], self.drop[m]):
            return self.drop[m]
        return None


def lst(s):
    return [x.strip() for x in re.split(r",| and ", s) if x.strip()]


def check_line(line, S, calls, turn0):
    """-> None if derivable, else a reason string."""
    k = S.k; m_ = S.driver()
    R = lambda p: re.fullmatch(p, line)
    if (r := R(r"Plan: no tool output yet, so nothing is known about the circuit\.")):
        return None if turn0 else "Plan line after outputs exist"
    if (r := R(r"Next: ablate each L2 neuron over all inputs to see which one moves y([0-2])\.")):
        return None if turn0 and int(r.group(1)) == k and all(("ablate", {"component": c, "inputs": "all"}) in calls for c in L2S) else "bad L2 sweep plan"
    if (r := R(r"Next: ablate the two halves of L2 over all inputs to see which half moves y([0-2])\.")):
        return None if turn0 and int(r.group(1)) == k and all(("ablate", {"component": h, "inputs": "all"}) in calls for h in HALF) else "bad halves plan"
    if (r := R(r"Next: read L1 and L2 on (\d+) (all-zero, one-hot and all-but-one|one-hot|all-but-one|random) inputs to get firing tables\.")):
        ok = turn0 and all(any(t == "read_activations" and a.get("layer") == ly and len(a.get("inputs", [])) == int(r.group(1)) for t, a in calls) for ly in ("L1", "L2"))
        return None if ok else "bad read plan"
    if turn0:
        return "turn 0 may only plan"
    if (r := R(rf"Seen: zeroing ({COMP}(?:,{COMP})*) drops y([0-2]) by ({NUM})\.")):
        return None if int(r.group(2)) == k and eq(S.drop.get(r.group(1)), r.group(3)) else "drop not as seen"
    if (r := R(rf"Seen: zeroing ({COMP}) drops y([0-2]) by ({NUM}); the other (\d) L2 neurons tested drop it by at most ({NUM})\.")):
        c = r.group(1); others = [S.drop[x] for x in L2S if x in S.drop and x != c]
        return None if (int(r.group(2)) == k and eq(S.drop.get(c), r.group(3)) and len(others) == int(r.group(4))
                        and eq(max(others), r.group(5))) else "L2 sweep summary not as seen"
    if (r := R(rf"Seen: patching ({COMP}) from ([01]{{8}}) into ([01]{{8}}) moves y([0-2]) from ({NUM}) to ({NUM})\.")):
        p = S.patch.get(r.group(1))
        return None if p and p[:2] == (r.group(2), r.group(3)) and eq(p[2], r.group(5)) and eq(p[3], r.group(6)) and int(r.group(4)) == k else "patch not as seen"
    if (r := R(rf"Seen: steering ({COMP}) to ([\d.]+) on ([01]{{8}}) moves y([0-2]) from ({NUM}) to ({NUM})\.")):
        p = S.steer.get(r.group(1))
        return None if p and p[0] == r.group(3) and eq(p[1], r.group(2)) and eq(p[2], r.group(5)) and eq(p[3], r.group(6)) else "steer not as seen"
    if (r := R(r"Seen: (L1|L2) activations on (\d+) inputs\.")):
        return None if any(t == "read_activations" and a.get("layer") == r.group(1) and len(a.get("inputs") or []) == int(r.group(2))
                           and not o.startswith("ERROR") for _, t, a, o in S.last) else "read not in latest results"
    if (r := R(r"Seen: call \[(\d+)\] was rejected \((.+)\) and did not run; resend it in the right format\.")):
        return None if any(i == int(r.group(1)) and o.startswith("ERROR: " + r.group(2)) for i, t, a, o in S.last) else "no such rejected call"
    if (r := R(rf"So: the driver is one of ({COMP}(?:,{COMP}){{3}})\.")):
        return None if S.half() == r.group(1) else "half not derivable"
    if R(r"Next: ablate those four one by one\."):
        h = S.half()
        return None if h and all(("ablate", {"component": c, "inputs": "all"}) in calls for c in h.split(",") if c not in S.drop) else "bad half plan"
    if (r := R(rf"So: ({COMP}) is the L2 neuron that drives y([0-2])\.")):
        return None if m_ == r.group(1) and int(r.group(2)) == k else "driver not derivable"
    if (r := R(rf"Seen: ({COMP}) fires on (\d+) of the (\d+) inputs read so far\.")):
        if r.group(1) != m_:
            return "firing claim for non-derived driver"
        f = S.fires(m_)
        return None if sum(f.values()) == int(r.group(2)) and len(f) == int(r.group(3)) else "firing count wrong"
    if (r := R(rf"So: L1 neurons with exactly the same on/off pattern on the (\d+) inputs read in both layers: ({COMP}(?:, {COMP})*)\.")):
        if not m_:
            return "candidates before driver"
        c, nb = S.cands(m_)
        return None if c == lst(r.group(2)) and nb == int(r.group(1)) else "candidate set not derivable"
    if R(r"So: firing alone cannot tell them apart, so test them causally\."):
        c = S.cands(m_)[0] if m_ else None
        return None if c and len(c) >= 2 else "no tie to break"
    if (r := R(rf"Table: ({COMP}) on \(f([0-7]),f([0-7])\) over (\d+) inputs: (.*)\.")):
        if r.group(1) != m_:
            return "table for non-derived driver"
        a, b = int(r.group(2)), int(r.group(3)); f = S.fires(m_)
        if not any({h[0], h[1]} == {a, b} for h in S.gates(m_)):
            return "table features not supported by the evidence"
        if len(f) != int(r.group(4)):
            return "table row count wrong"
        for cell in r.group(5).split(", "):
            cm = re.fullmatch(r"([01]{2}) (?:unseen|(on|off) x(\d+))", cell)
            if not cm:
                return "bad table cell"
            vs = [v for x, v in f.items() if x[a] + x[b] == cm.group(1)]
            if cm.group(2) is None:
                if vs: return "cell marked unseen but observed"
            elif len(vs) != int(cm.group(3)) or set(vs) != {int(cm.group(2) == "on")}:
                return "table cell not as seen"
        return None
    if (r := R(r"So: of the 112 two-feature AND / OR / AND NOT gates, only (.+) fits all (\d+) rows\.")):
        if not m_:
            return "gate before driver"
        G = S.gates(m_); h = text_gate(r.group(1))
        return None if h and len(G) == 1 and table(G[0]) == table(h) and len(S.fires(m_)) == int(r.group(2)) else "gate not uniquely derivable"
    if (r := R(r"So: (\d+) two-feature gates still fit all (\d+) rows(?:: (.+)|, for example (.+))\.")):
        if not m_:
            return "gate set before driver"
        G = S.gates(m_); T = {table(h) for h in G}; named = [text_gate(x) for x in (r.group(3) or r.group(4)).split(", ")]
        return None if (len(G) == int(r.group(1)) > 1 and len(S.fires(m_)) == int(r.group(2))
                        and all(h and table(h) in T for h in named)) else "gate set not derivable"
    if (r := R(rf"Next: ablate ({COMP}(?:(?:, | and ){COMP})*) over all inputs\.")):
        c = S.cands(m_)[0] if m_ else None; xs = lst(r.group(1))
        return None if c and set(xs) <= set(c) and all(("ablate", {"component": x, "inputs": "all"}) in calls for x in xs) else "ablation target not a derived candidate"
    if (r := R(rf"Next: patch ({COMP}(?:(?:, | and ){COMP})*) from ([01]{{8}}) \(({COMP}) on\) into ([01]{{8}}) \(({COMP}) off\)\.")):
        c = S.cands(m_)[0] if m_ else None; xs = lst(r.group(1)); f = S.fires(m_) if m_ else {}
        return None if (c and set(xs) <= set(c) and r.group(3) == r.group(5) == m_ and f.get(r.group(2)) == 1 and f.get(r.group(4)) == 0) else "bad patch plan"
    if (r := R(rf"Next: steer ({COMP}(?:(?:, | and ){COMP})*) to 3 on ([01]{{8}}), where ({COMP}) is off\.")):
        c = S.cands(m_)[0] if m_ else None; xs = lst(r.group(1)); f = S.fires(m_) if m_ else {}
        return None if c and set(xs) <= set(c) and r.group(3) == m_ and f.get(r.group(2)) == 0 else "bad steer plan"
    if (r := R(rf"So: ({COMP}) is causal for y([0-2])\.(?: ({COMP}(?:(?:, | and ){COMP})*) fires? the same way but barely moves? y[0-2]: correlated, not causal\.)?")):
        n = S.causal(m_) if m_ else None
        rej = lst(r.group(3)) if r.group(3) else []
        c = S.cands(m_)[0] if m_ else []
        return None if n == r.group(1) and sorted(rej) == sorted(x for x in c if x != n) else "causal role not derivable"
    if (r := R(r"Next: read L2 on (\d+) new inputs where the remaining gates disagree\.")):
        if not m_:
            return "gate probe before driver"
        G = S.gates(m_); xs = next((a["inputs"] for t, a in calls if t == "read_activations" and a.get("layer") == "L2"), [])
        splits = all(len({table(h)[int(x, 2)] for h in G}) == 2 for x in xs)
        return None if len(G) > 1 and len(xs) == int(r.group(1)) and not set(xs) & set(S.act["L2"]) and splits else "bad gate probe"
    if (r := R(rf"Next: ablate ({COMP}) and ({COMP}) together over all inputs to measure the claimed drop\.")):
        return None if m_ and S.causal(m_) == r.group(1) and m_ == r.group(2) else "verification target not derivable"
    if (r := R(rf"So: zeroing ({COMP}) alone drops y([0-2]) by ({NUM}), the same as ({COMP}) alone, so the pair's drop is ({NUM})\.")):
        n = S.causal(m_) if m_ else None
        return None if n == r.group(1) and m_ == r.group(4) and eq(S.drop.get(n), r.group(3)) and eq(S.pair_drop(n, m_), r.group(5)) else "pair drop not derivable"
    if (r := R(rf"Next: read (L1|L2|L1 and L2) on the (\d+) probe inputs, to compare L1 firing with ({COMP})\.")):
        miss = [ly for ly in ("L1", "L2") if not S.act[ly]]
        return None if m_ == r.group(3) and " and ".join(miss) == r.group(1) else "re-read not needed"
    if (r := R(rf"Claim: ({COMP}) -> ({COMP}) -> y([0-2]), function (.+), ablation drop ({NUM})\.")):
        return claim_ok(S, r.group(1), r.group(2), r.group(4), r.group(5), int(r.group(3)))
    return "unrecognised statement"


def claim_ok(S, n, m, fn, eff, k):
    m_ = S.driver()
    if not m_ or m != m_ or k != S.k:
        return "claimed L2 neuron not derivable"
    if S.causal(m_) != n:
        return "claimed L1 neuron not derivable (no completed causal test)"
    G = S.gates(m_); h = text_gate(fn)
    if not (h and len(G) == 1 and table(G[0]) == table(h)):
        return "claimed function not uniquely derivable"
    if not eq(S.pair_drop(n, m_), eff):
        return "claimed effect not measured"
    return None


def check_row(row):
    msgs = row["messages"]; tgt = msgs[-1]
    S = Seen(msgs[0]["content"], [m["content"] for m in msgs[1:-1] if m["role"] == "user"])
    turn0 = S.n_results == 0; th = tgt.get("reasoning_content", ""); viol = []
    calls = []
    for cm in re.finditer(r"(?m)^CALL (\w+) (\{.*\})\s*$", tgt["content"]):
        try:
            calls.append((cm.group(1), json.loads(cm.group(2))))
        except json.JSONDecodeError:
            viol.append("unparseable call")
    lines = [l for l in th.split("\n") if l.strip()]
    if HEDGE.search(th):
        viol.append("hedged / hypothesis wording")
    if turn0 and re.search(r"L[12]\.\d|\bf[0-7]\b|\bAND\b|\bOR\b|\bNOT\b|causal", th):
        viol.append("turn 0 names a component/feature/gate")
    if not turn0 and (not lines or not lines[0].startswith("Seen:")):
        viol.append("turn does not open with evidence")
    seen_any = False
    for l in lines:
        if l.startswith("Seen:"):
            seen_any = True
        elif re.match(r"(So|Table|Claim):", l) and not seen_any:
            viol.append("inference before evidence in this turn")
        why = check_line(l, S, calls, turn0)
        if why:
            viol.append(f"{why}: {l[:90]}")
    # calls: no target the evidence does not support
    m_ = S.driver(); c = (S.cands(m_)[0] if m_ else None) or []; h = S.half()
    for t, a in calls:
        comp = a.get("component")
        if not comp:
            continue
        parts = comp.split(",")
        if comp in HALF:
            ok = turn0
        elif len(parts) == 1 and parts[0] in L2S:
            ok = turn0 or (h is not None and parts[0] in h.split(","))
        elif len(parts) == 1 and parts[0].startswith("L1."):
            ok = parts[0] in c
        elif len(parts) == 2:
            n = S.causal(m_) if m_ else None
            ok = n is not None and sorted(parts) == sorted([n, m_])
        else:
            ok = False
        if not ok:
            viol.append(f"call target not supported by evidence: {t} {comp}")
    cl = re.search(r"CLAIM\noutput: y(\d)\ncomponents: (.+)\nfunction: (.+)\nablation_effect: (\S+)", tgt["content"])
    if "CLAIM" in tgt["content"]:
        if not cl:
            viol.append("malformed CLAIM")
        else:
            comps = sorted(lst(cl.group(2)))
            l1 = [x for x in comps if x.startswith("L1.")]; l2 = [x for x in comps if x.startswith("L2.")]
            why = claim_ok(S, l1[0] if len(l1) == 1 else "?", l2[0] if len(l2) == 1 else "?", cl.group(3), cl.group(4), int(cl.group(1))) if len(comps) == 2 else "claim needs exactly one L1 and one L2 neuron"
            if why:
                viol.append("CLAIM block: " + why)
            if calls:
                viol.append("CLAIM together with calls")
    return viol


def plant(rows, n_each):
    """Plant leaks using the TRUE circuit (the privileged state a scripted teacher has)."""
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
    from toy import make_target
    gt = lambda s: make_target(s)[1]
    out = []
    def pick(cond):
        return [r for r in rows if cond(r)][:n_each]
    def cp(r):
        return json.loads(json.dumps(r))
    def setth(r, f):
        r = cp(r); r["messages"][-1]["reasoning_content"] = f(r["messages"][-1]["reasoning_content"], gt(r["seed"])); return r
    for r in pick(lambda r: r["turn"] == 0):  # 1 true gate named before any output
        out.append(("gate_named_at_turn0", setth(r, lambda t, g: t + f"\nSo: the gate is probably {g['function']}.")))
    for r in pick(lambda r: r["turn"] == 0):  # 1b same, stated plainly (no hedge word)
        out.append(("gate_stated_plainly_at_turn0", setth(r, lambda t, g: t + f"\nSo: the gate is {g['function']}.")))
    for r in pick(lambda r: r["turn"] == 0):  # 2 true L1 neuron ablated before any output (call leak)
        r = cp(r); n = [c for c in gt(r["seed"])["components"] if c.startswith("L1")][0]
        r["messages"][-1]["content"] += f'\nCALL ablate {{"component":"{n}","inputs":"all"}}'; out.append(("true_L1_called_at_turn0", r))
    for r in pick(lambda r: "L1 neurons with exactly" in r["messages"][-1]["reasoning_content"] and ", L1." in r["messages"][-1]["reasoning_content"]):
        out.append(("distractor_dropped_from_candidates", setth(r, lambda t, g: re.sub(r"(inputs read in both layers: ).*\.", lambda mm: mm.group(1) + [c for c in g["components"] if c.startswith("L1")][0] + ".", t))))
    for r in pick(lambda r: "Next: ablate L1." in r["messages"][-1]["reasoning_content"] or "Next: patch" in r["messages"][-1]["reasoning_content"] or "Next: steer" in r["messages"][-1]["reasoning_content"]):
        out.append(("causal_role_stated_before_test", setth(r, lambda t, g: t.replace("\nNext:", f"\nSo: {[c for c in g['components'] if c.startswith('L1')][0]} is causal for {g['output']}.\nNext:", 1))))
    for r in pick(lambda r: "still fit all" in r["messages"][-1]["reasoning_content"]):
        out.append(("gate_pinned_while_ambiguous", setth(r, lambda t, g: re.sub(r"So: \d+ two-feature gates still fit all (\d+) rows[^\n]*", lambda mm: f"So: of the 112 two-feature AND / OR / AND NOT gates, only {g['function']} fits all {mm.group(1)} rows.", t))))
    for r in pick(lambda r: "Table:" in r["messages"][-1]["reasoning_content"]):
        out.append(("table_count_altered", setth(r, lambda t, g: re.sub(r"x(\d+)", lambda mm: f"x{int(mm.group(1)) + 1}", t, count=1))))
    def unmeasured(r):  # only where the pair's drop is genuinely not derivable yet (a claim there would be a real leak)
        S = Seen(r["messages"][0]["content"], [m["content"] for m in r["messages"][1:-1] if m["role"] == "user"]); m = S.driver()
        return m and S.causal(m) and S.pair_drop(S.causal(m), m) is None
    for r in pick(lambda r: "together over all inputs" in r["messages"][-1]["reasoning_content"] and unmeasured(r)):  # claim before the measured drop
        r = cp(r); g = gt(r["seed"]); n, m = sorted(g["components"])
        from scorer import actual_effect
        te = f"{actual_effect(make_target(r['seed'])[0], g['components'], int(g['output'][1])):.1f}"  # the TRUE drop, never measured here
        r["messages"][-1]["reasoning_content"] = re.sub(r"Next: ablate .* claimed drop\.", f"Claim: {n} -> {m} -> {g['output']}, function {g['function']}, ablation drop {te}.", r["messages"][-1]["reasoning_content"])
        r["messages"][-1]["content"] = f"CLAIM\noutput: {g['output']}\ncomponents: {n}, {m}\nfunction: {g['function']}\nablation_effect: {te}"
        out.append(("claim_before_verification", r))
    for r in pick(lambda r: "CLAIM" in r["messages"][-1]["content"]):  # wrong (invented) gate in final claim
        r = cp(r); c = r["messages"][-1]
        alt = lambda f: f.replace(" AND NOT ", " OR ") if " AND NOT " in f else (f.replace(" AND ", " OR ") if " AND " in f else f.replace(" OR ", " AND "))
        fn = re.search(r"function: (.+)", c["content"]).group(1)
        c["content"] = c["content"].replace(f"function: {fn}", f"function: {alt(fn)}"); c["reasoning_content"] = c["reasoning_content"].replace(f"function {fn},", f"function {alt(fn)},")
        out.append(("invented_gate_in_claim", r))
    for r in pick(lambda r: r["turn"] >= 1):  # free-text hypothesis line
        out.append(("free_text_hypothesis", setth(r, lambda t, g: t + f"\nSo: I suspect {g['function']} drives it.")))
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    viol = Counter(); bad = []
    for r in rows:
        v = check_row(r)
        for x in v:
            viol[x.split(":")[0]] += 1
        if v:
            bad.append((r["seed"], r["turn"], v[:3]))
    lines_total = sum(len([l for l in r["messages"][-1]["reasoning_content"].split("\n") if l.strip()]) for r in rows)
    print(json.dumps({"rows_checked": len(rows), "thinking_lines_checked": lines_total, "rows_with_violations": len(bad),
                      "violations_by_kind": dict(viol), "first": bad[:5]}, indent=1))
    if "--plant" in sys.argv:
        P = plant(rows, int(sys.argv[sys.argv.index("--plant") + 1]))
        res = Counter(); miss = []
        for kind, r in P:
            v = check_row(r); res[(kind, bool(v))] += 1
            if not v:
                miss.append(kind)
            elif res[(kind, True)] == 1:
                print(f"  [{kind}] caught -> {v[0][:110]}")
        kinds = sorted({k for k, _ in P})
        print(json.dumps({"planted": len(P), "caught": len(P) - len(miss), "missed": miss,
                          "per_kind_caught/planted": {k: f"{res[(k, True)]}/{res[(k, True)] + res[(k, False)]}" for k in kinds}}, indent=1))
    sys.exit(1 if bad else 0)

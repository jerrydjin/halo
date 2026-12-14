"""Round-1 scripted solver: evidence-first thinking derived ONLY from tool outputs visible in the transcript.
No access to ground truth or weights (it never touches env.t / env.M; it reads the results messages, like the agent).
Each thinking line is one statement of a closed grammar (checked by scripts/r1_leak_check.py):
  Plan: ...      (round 0 only: no hypothesis, no component/feature/gate named)
  Seen: ...      (a fact read off the latest tool outputs, numbers as printed)
  So: ...        (an inference that follows from everything seen so far)
  Table: ...     (truth table of the driver's firing, counts per cell over every probe read so far)
  Next: ...      (what the calls below test)
  Claim: ...     (only after a causal check and a measured ablation of the claimed pair)
Styles vary the path: l2 sweep|group, first probes onehot16|random16|random8, causal ablate|patch|steer, verify joint|single,
pace fast|split (split = causal test and gate probes in different rounds), err (one malformed call, then recovery)."""
from __future__ import annotations
import itertools, json, re
import numpy as np

T0, TE, END = "<|message_model|><|content_thinking|>", "<|end_message|>", "<|end_message|><|content_model_end_sampling|>"
GF = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "AND_NOT": lambda a, b: a & (1 - b)}
GS = {"AND": "f{} AND f{}", "OR": "f{} OR f{}", "AND_NOT": "f{} AND NOT f{}"}
ALL_H = [(a, b, g) for a, b in itertools.permutations(range(8), 2) for g in GF]
ALLX = ["".join(str((i >> (7 - j)) & 1) for j in range(8)) for i in range(256)]
L2ALL = [f"L2.{j}" for j in range(8)]
HALVES = ["L2.0,L2.1,L2.2,L2.3", "L2.4,L2.5,L2.6,L2.7"]


def fmt(v):
    return f"{v:.1f}"


def gname(h):
    return GS[h[2]].format(h[0], h[1])


def tt(h):
    a, b, g = h
    return tuple(GF[g](int(x[a]), int(x[b])) for x in ALLX)


def distinct(H):
    seen = {}
    for h in H:
        seen.setdefault(tt(h), h)
    return [seen[k] for k in sorted(seen, key=lambda k: ALL_H.index(seen[k]))]


def parse_results(msg):
    """results message -> (used, [(idx, tool, args, output)])."""
    m = re.match(r"Results \((\d+) of (\d+) calls used\)", msg)
    out = []
    for b in re.split(r"\n\n(?=\[\d+\] )", msg):
        mm = re.match(r"\[(\d+)\] (\w+) (\{.*?\})\n(.*)", b, re.S)
        if mm:
            body = mm.group(4).split("\n\nYou may send")[0].split("\n\nNo more tool calls")[0]
            out.append((int(mm.group(1)), mm.group(2), json.loads(mm.group(3)), body))
    return (int(m.group(1)) if m else 0), out


class Obs:
    """Everything the agent has seen, rebuilt from results messages."""
    def __init__(self, k):
        self.k = k; self.drops = {}; self.acts = {"L1": {}, "L2": {}}; self.causal = {}; self.errors = []; self.used = 0

    def ingest(self, msg):
        self.used, blocks = parse_results(msg); new = []
        for i, tool, args, out in blocks:
            if out.startswith("ERROR:"):
                self.errors.append((i, tool, args, out)); new.append(("error", i, tool, args, out)); continue
            if tool == "ablate" and args.get("inputs", "all") == "all":
                mm = re.search(rf"y{self.k} (-?[\d.]+) -> (-?[\d.]+) \((-?[\d.]+)\)", out)
                self.drops[args["component"]] = float(mm.group(3)); new.append(("drop", args["component"]))
            elif tool == "read_activations" and isinstance(args.get("inputs"), list):
                for l in out.split("\n")[1:]:
                    x, v = l.split(":"); self.acts[args["layer"]][x.strip()] = [float(t) for t in v.split()]
                new.append(("read", args["layer"], len(args["inputs"])))
            elif tool == "patch":
                mm = re.search(r"y\(dst\)=(\S+) (\S+) (\S+) y\(src\)=\S+ \S+ \S+ y\(patched\)=(\S+) (\S+) (\S+)", out)
                a, b = float(mm.group(1 + self.k)), float(mm.group(4 + self.k))
                self.causal[args["component"]] = ("patch", args["src"], args["dst"], a, b); new.append(("causal", args["component"]))
            elif tool == "steer":
                mm = re.search(r"\n(\S+): (\S+) (\S+) (\S+) -> (\S+) (\S+) (\S+)", out)
                a, b = float(mm.group(2 + self.k)), float(mm.group(5 + self.k))
                self.causal[args["component"]] = ("steer", mm.group(1), args["value"], a, b); new.append(("causal", args["component"]))
        return new

    # ---- derived facts (pure functions of what was seen) ----
    def m(self):
        s = {c: d for c, d in self.drops.items() if c in L2ALL}
        if all(c in s for c in L2ALL):
            top = max(s, key=s.get)
            if s[top] >= 0.5 and all(d <= 0.3 for c, d in s.items() if c != top):
                return top
            return None
        for h, o in (HALVES, HALVES[::-1]):
            if self.drops.get(h, 0) >= 0.5 and o in self.drops and self.drops[o] <= 0.3 and all(c in s for c in h.split(",")):
                top = max(h.split(","), key=s.get)
                if s[top] >= 0.5 and all(s[c] <= 0.3 for c in h.split(",") if c != top):
                    return top
        return None

    def hot_half(self):
        for h, o in (HALVES, HALVES[::-1]):
            if self.drops.get(h, 0) >= 0.5 and self.drops.get(o, 9) <= 0.3:
                return h
        return None

    def on(self, layer, comp_idx):
        return {x: int(v[comp_idx] > 0) for x, v in self.acts[layer].items()}

    def cands(self, m):
        mon = self.on("L2", int(m[3])); both = [x for x in mon if x in self.acts["L1"]]
        if not both:
            return None, 0
        return [f"L1.{i}" for i in range(8) if all((self.acts["L1"][x][i] > 0) == bool(mon[x]) for x in both)], len(both)

    def H(self, m):
        mon = self.on("L2", int(m[3]))
        return [h for h in ALL_H if all(GF[h[2]](int(x[h[0]]), int(x[h[1]])) == v for x, v in mon.items())]

    def effect(self, c):
        if c in self.drops:
            return self.drops[c]
        if c in self.causal:
            return abs(self.causal[c][4] - self.causal[c][3])
        return None

    def n(self, cands):
        if not cands or any(self.effect(c) is None for c in cands):
            return None
        big = [c for c in cands if self.effect(c) >= 0.5]
        return big[0] if len(big) == 1 and all(self.effect(c) <= 0.3 for c in cands if c != big[0]) else None

    def pair_drop(self, n, m, allow_single=True):
        j = ",".join(sorted([n, m]))
        if j in self.drops:
            return self.drops[j], "joint"
        if allow_single and n in self.drops and m in self.drops and abs(self.drops[n] - self.drops[m]) <= 0.1:
            return self.drops[m], "single"
        return None, None


def split_inputs(Hd, seen, n):
    """Greedy: pick unseen inputs separating the most still-unseparated pairs of surviving gates."""
    T = [tt(h) for h in Hd]; idx = {x: i for i, x in enumerate(ALLX)}
    pairs = {(i, j) for i in range(len(T)) for j in range(i + 1, len(T))}; pick = []
    pool = [x for x in ALLX if x not in seen]
    while pairs and len(pick) < n:
        best = max(pool, key=lambda x: sum(T[i][idx[x]] != T[j][idx[x]] for i, j in pairs))
        gain = {(i, j) for i, j in pairs if T[i][idx[best]] != T[j][idx[best]]}
        if not gain:
            break
        pick.append(best); pool.remove(best); pairs -= gain
    return pick


def onehot16():
    return ["00000000"] + ["".join("1" if i == j else "0" for i in range(8)) for j in range(8)] + \
           ["".join("0" if i == j else "1" for i in range(8)) for j in range(7)]


class SolverR1:
    def __init__(self, rounds=4, limit=24, rng_seed=0, err_rate=0.08, style=None):
        self.rounds, self.limit, self.rs, self.err_rate, self.style = rounds, limit, rng_seed, err_rate, style

    def _style(self, seed):
        if self.style:
            return dict(self.style)
        r = np.random.default_rng(seed * 13 + self.rs)
        d = {"l2": str(r.choice(["sweep", "group"], p=[0.55, 0.45])),
                "probe0": None, "_p": float(r.random()),
                "causal": str(r.choice(["ablate", "patch", "steer"])), "verify": str(r.choice(["joint", "single"])),
                "pace": str(r.choice(["fast", "split"], p=[0.65, 0.35])),
                "err": int(r.choice([-1, 0, 1, 2], p=[1 - self.err_rate, self.err_rate / 3, self.err_rate / 3, self.err_rate / 3])),
                "split_n": int(r.choice([8, 16]))}
        # turn-0 length budget: a full L2 sweep (8 calls) goes with 8 probe inputs, the 2-call half split with up to 16
        opts = (["random8", "onehot8", "allbutone8"], [0.5, 0.25, 0.25]) if d["l2"] == "sweep" else (["onehot16", "random16", "random8"], [0.35, 0.35, 0.3])
        d["probe0"] = opts[0][int(np.searchsorted(np.cumsum(opts[1]), d.pop("_p")))]
        return d

    def __call__(self, msgs_list, cap, metas):
        outs = []
        for msgs, (t, env, rnd) in zip(msgs_list, metas):
            st = getattr(env, "_r1", None)
            if st is None:
                k = int(re.search(r"makes output y(\d)", msgs[0]["content"]).group(1))
                st = env._r1 = {"S": self._style(t["seed"]), "O": Obs(k), "rng": np.random.default_rng(t["seed"] + 977 * self.rs),
                                "said": set(), "err_turns": []}
            new = st["O"].ingest(msgs[-1]["content"]) if rnd > 0 else []
            think, calls, claim = self.step(st, rnd, new)
            body = claim if claim else "\n".join(f"CALL {a} {json.dumps(b, separators=(',', ':'))}" for a, b in (calls or []))
            outs.append((T0 + "\n".join(think) + TE + "<|message_model|><|content_text|>" + body + END, 0, True))
        return outs

    # ---------------- policy ----------------
    def step(self, st, rnd, new):
        S, O, k = st["S"], st["O"], st["O"].k; L = []
        if rnd == 0:
            pz = S["probe0"]
            P0 = (onehot16() if pz == "onehot16" else onehot16()[1:9] if pz == "onehot8" else
                  ["".join("0" if i == j else "1" for i in range(8)) for j in range(8)] if pz == "allbutone8" else
                  [ALLX[i] for i in st["rng"].permutation(256)[:16 if pz == "random16" else 8]])
            st["P0"] = P0
            kind = {"onehot16": "all-zero, one-hot and all-but-one", "onehot8": "one-hot", "allbutone8": "all-but-one"}.get(pz, "random")
            L.append("Plan: no tool output yet, so nothing is known about the circuit.")
            if S["l2"] == "sweep":
                L.append(f"Next: ablate each L2 neuron over all inputs to see which one moves y{k}.")
                calls = [("ablate", {"component": c, "inputs": "all"}) for c in L2ALL]
            else:
                L.append(f"Next: ablate the two halves of L2 over all inputs to see which half moves y{k}.")
                calls = [("ablate", {"component": h, "inputs": "all"}) for h in HALVES]
            L.append(f"Next: read L1 and L2 on {len(P0)} {kind} inputs to get firing tables.")
            calls += [("read_activations", {"layer": "L1", "inputs": P0}), ("read_activations", {"layer": "L2", "inputs": P0})]
            return L, self._maybe_err(st, rnd, calls), None
        L += self.seen_lines(st, new)
        last_call = rnd >= self.rounds - 1  # deadline-aware: the last call round uses ablation (gives the drop directly), no splitting
        m = O.m(); calls = []  # a rejected call is not resent blindly: the plan below re-requests whatever evidence is still missing
        if m is None:
            h = O.hot_half()
            if h is None:
                return L + ["So: no L2 neuron stands out yet."], None, None  # never happens on these targets; trajectory dropped
            if "half" not in st["said"]:
                st["said"].add("half"); L.append(f"So: the driver is one of {h}.")
            L.append("Next: ablate those four one by one.")
            calls += [("ablate", {"component": c, "inputs": "all"}) for c in h.split(",") if c not in O.drops]
            return L, self._maybe_err(st, rnd, calls), None
        if "m" not in st["said"]:
            st["said"].add("m"); L.append(f"So: {m} is the L2 neuron that drives y{k}.")
        c, nb = O.cands(m)
        if c is None:
            miss = [ly for ly in ("L1", "L2") if not O.acts[ly]]
            L.append(f"Next: read {' and '.join(miss)} on the {len(st['P0'])} probe inputs, to compare L1 firing with {m}.")
            return L, self._maybe_err(st, rnd, [("read_activations", {"layer": ly, "inputs": st["P0"]}) for ly in miss]), None
        mon = O.on("L2", int(m[3])); non = sum(mon.values())
        if "c" not in st["said"]:
            st["said"].add("c")
            L.append(f"Seen: {m} fires on {non} of the {len(mon)} inputs read so far.")
            L.append(f"So: L1 neurons with exactly the same on/off pattern on the {nb} inputs read in both layers: {', '.join(c)}.")
            if len(c) > 1:
                L.append("So: firing alone cannot tell them apart, so test them causally.")
        n = O.n(c); Hd = distinct(O.H(m))
        gate_done = len(Hd) == 1
        L += self.gate_lines(st, m, mon, Hd)
        untested = [x for x in c if O.effect(x) is None]
        if n is None and untested:
            c_all, c = c, untested
            ctype = "ablate" if last_call else S["causal"]
            on_x = next((x for x in st["P0"] if mon.get(x) == 1), None); off_x = next((x for x in st["P0"] if mon.get(x) == 0), None)
            if ctype == "patch" and not (on_x and off_x):
                ctype = "ablate"
            if ctype == "steer" and not off_x:
                ctype = "ablate"
            if ctype == "ablate":
                L.append(f"Next: ablate {self._and(c)} over all inputs.")
                calls += [("ablate", {"component": x, "inputs": "all"}) for x in c]
            elif ctype == "patch":
                L.append(f"Next: patch {self._and(c)} from {on_x} ({m} on) into {off_x} ({m} off).")
                calls += [("patch", {"component": x, "src": on_x, "dst": off_x}) for x in c]
            else:
                L.append(f"Next: steer {self._and(c)} to 3 on {off_x}, where {m} is off.")
                calls += [("steer", {"component": x, "value": 3, "inputs": [off_x]}) for x in c]
            c = c_all
            if S["pace"] == "split" and not gate_done and rnd <= 1:
                return L, self._maybe_err(st, rnd, calls), None
        elif n is None:
            return L + ["So: no single L1 neuron is causal."], None, None  # dropped
        else:
            if "n" not in st["said"]:
                st["said"].add("n")
                rej = [x for x in c if x != n]
                L.append(f"So: {n} is causal for y{k}." + (f" {self._and(rej)} fire{'s' if len(rej) == 1 else ''} the same way but "
                                                            f"barely move{'s' if len(rej) == 1 else ''} y{k}: correlated, not causal." if rej else ""))
        if not gate_done:
            xs = split_inputs(Hd, set(O.acts["L2"]), S["split_n"])
            L.append(f"Next: read L2 on {len(xs)} new inputs where the remaining gates disagree.")
            calls.append(("read_activations", {"layer": "L2", "inputs": xs}))
            return L, self._maybe_err(st, rnd, calls), None
        if n is not None:
            d, how = O.pair_drop(n, m, allow_single=S["verify"] == "single" or rnd >= self.rounds - 1)
            if d is None:
                L.append(f"Next: ablate {n} and {m} together over all inputs to measure the claimed drop.")
                calls.append(("ablate", {"component": ",".join(sorted([n, m])), "inputs": "all"}))
                return L, self._maybe_err(st, rnd, calls), None
            if how == "single":
                L.append(f"So: zeroing {n} alone drops y{k} by {fmt(O.drops[n])}, the same as {m} alone, so the pair's drop is {fmt(d)}.")
            h = Hd[0]
            L.append(f"Claim: {n} -> {m} -> y{k}, function {gname(h)}, ablation drop {fmt(d)}.")
            comps = ", ".join(sorted([n, m]))
            claim = (f"The circuit is {n} -> {m} -> y{k}.\n\nCLAIM\noutput: y{k}\ncomponents: {comps}\nfunction: {gname(h)}\n"
                     f"ablation_effect: {fmt(d)}")
            return L, None, claim
        return L, self._maybe_err(st, rnd, calls), None

    @staticmethod
    def _and(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    def seen_lines(self, st, new):
        O, k = st["O"], st["O"].k; L = []
        drops = [e[1] for e in new if e[0] == "drop"]
        l2s = [c for c in drops if c in L2ALL]; halves = [c for c in drops if c in HALVES]
        if halves:
            for h in halves:
                L.append(f"Seen: zeroing {h} drops y{k} by {fmt(O.drops[h])}.")
        if len(l2s) >= 2:
            top = max(l2s, key=O.drops.get); rest = max(O.drops[c] for c in l2s if c != top)
            L.append(f"Seen: zeroing {top} drops y{k} by {fmt(O.drops[top])}; the other {len(l2s) - 1} L2 neurons tested drop it by at most {fmt(rest)}.")
        for c in drops:
            if c not in L2ALL and c not in HALVES:
                L.append(f"Seen: zeroing {c} drops y{k} by {fmt(O.drops[c])}.")
            elif c in L2ALL and len(l2s) == 1:
                L.append(f"Seen: zeroing {c} drops y{k} by {fmt(O.drops[c])}.")
        for e in new:
            if e[0] == "causal":
                c = e[1]; kind, a, b, y0, y1 = O.causal[c]
                if kind == "patch":
                    L.append(f"Seen: patching {c} from {a} into {b} moves y{k} from {fmt(y0)} to {fmt(y1)}.")
                else:
                    L.append(f"Seen: steering {c} to {b:g} on {a} moves y{k} from {fmt(y0)} to {fmt(y1)}.")
            elif e[0] == "read":
                L.append(f"Seen: {e[1]} activations on {e[2]} inputs.")
            elif e[0] == "error":
                why = e[4][len("ERROR: "):].split(";")[0].split(". Not counted")[0]
                L.append(f"Seen: call [{e[1]}] was rejected ({why}) and did not run; resend it in the right format.")
        return L

    def gate_lines(self, st, m, mon, Hd):
        key = ("gate", len(mon))
        if key in st["said"]:
            return []
        st["said"].add(key); n = len(mon)
        if len(Hd) == 1:
            a, b, g = Hd[0]; cells = {}
            for x, v in mon.items():
                cells.setdefault(x[a] + x[b], []).append(v)
            parts = []
            for cell in ("00", "01", "10", "11"):
                vs = cells.get(cell, [])
                parts.append(f"{cell} unseen" if not vs else f"{cell} {'on' if vs[0] else 'off'} x{len(vs)}")
            return [f"Table: {m} on (f{a},f{b}) over {n} inputs: " + ", ".join(parts) + ".",
                    f"So: of the 112 two-feature AND / OR / AND NOT gates, only {gname(Hd[0])} fits all {n} rows."]
        if len(Hd) == 0:
            return [f"So: no two-feature gate fits the {n} rows."]
        ex = ", ".join(gname(h) for h in Hd[:3])
        return [f"So: {len(Hd)} two-feature gates still fit all {n} rows" + (f": {ex}." if len(Hd) <= 3 else f", for example {ex}.")]

    # -------------- malformed-call injection (recovery examples) --------------
    def _maybe_err(self, st, rnd, calls):
        if st["S"]["err"] != rnd or not calls or st.get("erred"):
            return calls
        st["erred"] = True
        j = max(i for i, (t, a) in enumerate(calls))
        t, a = calls[j]
        if isinstance(a.get("inputs"), list):
            bad = dict(a, inputs=",".join(a["inputs"]))
        elif t == "ablate" and "L1." in a["component"]:
            bad = dict(a, component=a["component"].replace("L1.", "L1 "))  # 'L1 3' -> bad component 'L1'
        elif t == "patch":
            bad = dict(a, src=int(a["src"]))
        else:
            bad = None
        if bad is None:
            st["erred"] = False; return calls
        st["err_turns"].append(rnd)
        return calls[:j] + [(t, bad)] + calls[j + 1:]

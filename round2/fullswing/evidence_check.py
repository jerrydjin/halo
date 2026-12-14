#!/usr/bin/env python3
"""$0 CPU check (Andrej, 2026-12-08): for every DPO-pair candidate of the e6371479 FULL@2048 run (scorer comps_ok and
not fn_ok), did the episode's OWN tool output already pin down the planted (gold) function?

Per input x the agent "saw the circuit's on/off" when a tool output it received shows, for that x:
  R  read_activations per-input row of L1 or L2 (every row prints all 8 neurons, so the circuit neuron L1.n, its relay L2.m
     and the distractor L1.d/L2.e, which fire on exactly the same inputs, are all visible);
  Y  any per-input y row (run, or the BEFORE values of ablate/steer): y_k = w*L2.m + small noise, counted only when, for
     that target, y_k separates circuit-on from circuit-off over all 256 inputs (checked per target; reported);
  A  ablate per-input row whose component set contains L1.n or L2.m: the before->after drop of y_k is w*L2.m.
The gold on/off on the observed inputs is then matched against the 112 distinct two-feature gates of toy.py (the planted
family). "Determined" = exactly one gate is consistent. Also reported: the 'all'-input fraction>0 of the circuit neuron
(0.25 for AND/AND_NOT, 0.75 for OR) as an extra filter, and whether both planted features were varied in observed inputs.

Usage: python3 round2/fullswing/evidence_check.py [--run-dir round2/fullcap/cap2048_20261208] [--json-out PATH]
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fullcap"))
import failure_buckets as FB                     # noqa: E402
from toy import make_target, Model, ALL_X        # noqa: E402

def gold_onoff(target, gt):
    M = Model(target["params"]); n = int(gt["components"][0][3:]) if gt["components"][0].startswith("L1") else None
    l1 = [c for c in gt["components"] if c.startswith("L1")][0]; l2 = [c for c in gt["components"] if c.startswith("L2")][0]
    acts = M.forward(ALL_X); on = acts["L1"][:, int(l1[3:])] > 1e-9
    k = int(gt["output"][1:]); yk = acts["y"][:, k]
    sep = bool(on.any() and (~on).any() and yk[on].min() > yk[~on].max())
    return on, sep, l1, l2


def observed(msgs, l1, l2, sep):
    src = {}
    for tool, args, block in FB.tool_blocks(msgs):
        rows = FB.per_input_rows(tool, args, block)
        if not rows:
            continue
        if tool == "read_activations" and args.get("layer") in ("L1", "L2"):
            for i, _ in rows: src.setdefault(i, set()).add("R")
        elif tool in ("run", "ablate", "steer"):
            if sep:
                for i, _ in rows: src.setdefault(i, set()).add("Y")
            if tool == "ablate":
                cs = args.get("component"); cs = cs if isinstance(cs, list) else re.split(r"[,\s]+", str(cs or ""))
                if l1 in cs or l2 in cs:
                    for i, _ in rows: src.setdefault(i, set()).add("A")
    return src


def frac_seen(msgs, l1):
    for tool, args, block in FB.tool_blocks(msgs):
        if tool == "read_activations" and args.get("inputs") in (None, "all", "ALL") and "fraction>0" in block:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", default=str(FB.REPO / "round2/fullcap/cap2048_20261208"))
    ap.add_argument("--json-out", default=None); a = ap.parse_args()
    run = Path(a.run_dir); eps = FB.episode_rows(run); out = {}
    for arm in FB.ARMS:
        recs = {r["seed"]: r for r in json.load(open(run / arm / "records.json"))}
        rows = []
        for e in eps[arm]:
            sd = e["seed"]; target, gt = make_target(sd); on, sep, l1, l2 = gold_onoff(target, gt)
            src = observed(recs[sd]["msgs"], l1, l2, sep)
            obs = sorted(src)
            cons = [tt for tt in FB.GATE_TTS if all(tt[i] == bool(on[i]) for i in obs)]
            fs = frac_seen(recs[sd]["msgs"], l1); want_or = gt["gate"] == "OR"
            cons_f = [tt for tt in cons if (np.mean(tt) > 0.5) == want_or] if fs else cons
            fa, fb = gt["features"]
            var_a = len({int(ALL_X[i, fa]) for i in obs}) == 2; var_b = len({int(ALL_X[i, fb]) for i in obs}) == 2
            kinds = sorted(set().union(*src.values())) if src else []
            rows.append({"seed": sd, "gold": gt["function"], "claimed": e["claimed_function"], "dpo_candidate": e["dpo_candidate"],
                         "fn_ok": e["fn_ok"], "success": e["bucket"] == "success", "y_separable": sep,
                         "observed_inputs": len(obs), "sources": "".join(kinds), "on_inputs_seen": int(sum(on[i] for i in obs)),
                         "both_features_varied": var_a and var_b, "consistent_gates": len(cons),
                         "consistent_gates_with_fraction": len(cons_f), "fraction_seen": fs,
                         "determined": len(cons) == 1, "determined_with_fraction": len(cons_f) == 1})
        out[arm] = rows
    print("# Evidence check: did the episode's own tool output determine the gold function?\n")
    print(f"Run dir: {run}. 112 distinct two-feature gates (toy.py family). y_k separates circuit on/off for "
          f"{sum(r['y_separable'] for r in out['base'])}/30 targets.\n")
    for arm in FB.ARMS:
        c = [r for r in out[arm] if r["dpo_candidate"]]
        print(f"## {FB.ARM_LABEL[arm]}: {len(c)} DPO candidates (comps_ok, function wrong)\n")
        print(f"- determined uniquely by own per-input evidence: **{sum(r['determined'] for r in c)}/{len(c)}**; "
              f"with the 'all' fraction>0 filter: {sum(r['determined_with_fraction'] for r in c)}/{len(c)}")
        print(f"- any per-input circuit evidence: {sum(r['observed_inputs'] > 0 for r in c)}/{len(c)}; both planted features varied: "
              f"{sum(r['both_features_varied'] for r in c)}/{len(c)}; median consistent gates "
              f"{int(np.median([r['consistent_gates'] for r in c]))} of 112\n")
        print(FB.md_table(["seed", "gold", "claimed", "obs. inputs (src)", "on seen", "both feats varied", "consistent gates",
                           "w/ fraction", "determined"],
                          [[r["seed"], r["gold"], FB.short(r["claimed"], 30), f"{r['observed_inputs']} ({r['sources'] or '-'})",
                            r["on_inputs_seen"], "yes" if r["both_features_varied"] else "no", r["consistent_gates"],
                            r["consistent_gates_with_fraction"], "**yes**" if r["determined"] else "no"] for r in c]))
        print()
        rest = [r for r in out[arm] if not r["dpo_candidate"]]
        print(f"Other episodes in this arm ({len(rest)}): determined {sum(r['determined'] for r in rest)}; "
              f"successes {[(r['seed'], r['determined']) for r in rest if r['success']]}\n")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

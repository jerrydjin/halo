#!/usr/bin/env python3
"""Pivot pricing from MEASURED numbers only (zero spend). Writes PIVOT_COST.txt. CPU only.
Measured inputs and their sources:
  H200 worst-case rate $0.001414/s .... R1_BUDGET_LEDGER.md (billing reads)
  Ladder 2048 greedy rows (30/cell) .... proof/real/ladder/LADDER2048_SCORES.json (finish, ok, second_pass, n_tokens), log.json (chunk secs)
  Transformers decode fit ............. ladder/PLAN_COST_V2.txt  sec/step = 0.175137 + 1.903e-5*(n/30)*(L+gen/2)
  R1 SFT ................................ 47.6 s/step, 52 steps, sft_wall 2474 s, billed $3.538, 6.20M tokens
  R1 eval ............................... base 484.6 s / $0.7461, trained 687.3 s / $0.9989 (deadline hit), regress $0.4115
  Rendered prompt lengths .............. Mini tokenizer + chat template (CPU), this directory
UNMEASURED (formulas / sensitivity, flagged where used): vLLM decode throughput R on H200 for Mini; vLLM server start time; T=0.7 vs greedy token lengths."""
import json, math, os, sys, statistics, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ST, "interp"), os.path.join(ST, "ladder"), os.path.join(ST, "round2")]
import pivot_items as pi
from ladder_score import wilson

RATE = 0.001414
OVH = 25.1                       # billed seconds beyond since-launch (ladder v1 measurement; the 2048 run measured 9 s)
LOAD_HF = 51.1                   # R1 eval base: load done since launch (s); trained 47.8
A0, A1 = 0.175137, 1.903e-5
SC = json.load(open(os.path.join(ST, "proof/real/ladder/LADDER2048_SCORES.json")))
LOGC = json.load(open(os.path.join(ST, "proof/real/ladder/run2048/ladder2048/log.json")))["chunks"]
VLLM_START = 300.0               # ASSUMPTION (unmeasured): vLLM weights load + compile + graph capture on H200; probe gate P0 caps it at 330 s
DRAIN = 100.0                    # tail drain: one 2048-token request at ~20 tok/s/seq when 128 seqs share ~2,500 tok/s
RS = [500, 1000, 1500, 2500, 4000]
usd = lambda s: s * RATE
rows = collections.defaultdict(list)
for r in SC["rows"]: rows[r["cell"]].append(r)
CELLS = ["L3-full", "L3-mid", "L3-mini", "L1-full", "L2-full", "L2-mid"]
INF = ["L3-full", "L3-mid", "L3-mini", "L1-full"]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def sample_rate(c):                # ok ∧ finished ∧ not second pass
    rs = rows[c]; return sum(1 for r in rs if r["ok"] and r["finished"] and not (r["sp"].get("applies") and r["sp"].get("second_pass"))) / len(rs), len(rs)


cell = {}
for c in CELLS:
    p, n = sample_rate(c); k = round(p * n); lo, hi = wilson(k, n)
    toks = [r["n_tokens"] for r in rows[c]]
    acc_len = [r["n_tokens"] for r in rows[c] if r["ok"] and r["finished"] and not (r["sp"].get("applies") and r["sp"].get("second_pass"))]
    fin_ok_len = [r["n_tokens"] for r in rows[c] if r["ok"] and r["finished"]]
    cell[c] = dict(p=p, k=k, n=n, lo=lo, hi=hi, mean_tok=statistics.mean(toks), fin=sum(r["finished"] for r in rows[c]) / n,
                   fin_ok=len(fin_ok_len), acc_len=(statistics.mean(acc_len) if acc_len else statistics.mean(fin_ok_len)),
                   B=1 - (1 - p) ** 4, B_lo=1 - (1 - lo) ** 4)

sched = collections.Counter(pi.SCHEDULE)
P("PIVOT PRICING  (concise self-distillation of base Inkling-2-Mini). ZERO spend; nothing launched.  Written 5 Dec 2026.")
P("Rate $0.001414/s (H200 worst case). All token/second figures below come from the measured ladder 2048 run, R1 SFT/eval, or are flagged UNMEASURED.\n")
P("=" * 100); P("1. YIELD MODEL from the greedy ladder rows (n=30 per cell; accepted-candidate = ok ∧ finished ∧ no second pass)"); P("=" * 100)
P(f"{'cell':8s} {'finish':>7s} {'ok∧fin':>7s} {'accepted':>9s} {'p (A)':>6s} {'Wilson95':>14s} {'B=1-(1-p)^4':>12s} {'C=mid':>6s} {'mean tok/row':>13s} {'mean accepted len':>18s}")
for c in CELLS:
    x = cell[c]; P(f"{c:8s} {x['fin']:7.1%} {x['fin_ok']:>4d}/30 {x['k']:>6d}/30 {x['p']:6.3f} [{x['lo']:.3f},{x['hi']:.3f}] {x['B']:12.3f} {(x['p'] + x['B']) / 2:6.3f} {x['mean_tok']:13.0f} {x['acc_len']:18.0f}")
P("A = item-level acceptance equals the greedy per-sample rate (the 4 samples of an item are fully correlated); B = the 4 samples are independent;")
P("C = midpoint. The truth is between A and B and is UNMEASURED at T=0.7: the probe's candidates-per-item histogram measures it directly.")
P("Item mix (period-40 schedule): " + ", ".join(f"{c} {sched[c]}/40" for c in CELLS) + "  -> informative 36/40, L2 4/40 (capped at 60 counted)\n")


def yields(sc):
    f = {"A": lambda c: cell[c]["p"], "B": lambda c: cell[c]["B"], "C": lambda c: (cell[c]["p"] + cell[c]["B"]) / 2,
         "A_lo": lambda c: cell[c]["lo"]}[sc]
    return {c: f(c) for c in CELLS}


def counted_after(n_items, y):
    inf = sum(n_items * sched[c] / 40 * y[c] for c in INF); l2 = sum(n_items * sched[c] / 40 * y[c] for c in ("L2-full", "L2-mid"))
    return inf, l2, inf + min(60.0, l2)


def items_for(y, target=300):
    n = 0
    while counted_after(n, y)[2] < target and n < 100000: n += 1
    return n


SCEN = {"A": "A  correlated (greedy rate)", "C": "C  midpoint", "B": "B  independent", "A_lo": "A_lo greedy rate at Wilson LOWER bounds"}
need = {}
P("=" * 100); P("2. ITEMS NEEDED for 300 counted accepted traces (informative + min(L2,60)); pool cap is 2,400 items"); P("=" * 100)
P(f"{'scenario':42s} {'items':>7s} {'rows(k=4)':>10s} {'informative':>12s} {'L2 counted':>11s} {'informative item yield':>23s}")
for s in ("B", "C", "A", "A_lo"):
    y = yields(s); n = items_for(y); inf, l2, tot = counted_after(n, y); need[s] = n
    yinf = sum(sched[c] * y[c] for c in INF) / sum(sched[c] for c in INF)
    P(f"{SCEN[s]:42s} {n:7d} {4 * n:10d} {inf:12.0f} {min(l2, 60):11.0f} {yinf:23.3f}" + ("   EXCEEDS 2,400-item pool" if n > 2400 else ""))
P("300 fits inside the 2,400-item pool in A, B and C (A needs 2,087 items, ~87% of the pool, so there is little slack); it does NOT in A_lo. Whether it is affordable is section 4.\n")


def tokens_for(n_items):  # measured mean tokens/row per cell x schedule share x k=4
    return sum(n_items * sched[c] / 40 * 4 * cell[c]["mean_tok"] for c in CELLS)


P("=" * 100); P("3. STAGE 0 - FIRST-GATE PROBE  (vLLM on one H200; 40 items x k=4 ladder + 4 FULL targets x k=4 trajectories)"); P("=" * 100)
ptok = tokens_for(40); full_tok = 16 * (4 * 335 + 2048)   # rounds 0-3 <= 335 steps (R1 base log max), final round <= 2048
PROBE_FN, PROBE_P0 = 720, 330
P(f"tokens to generate: ladder {ptok:,.0f} (measured greedy mean tokens/row x 160 rows) + FULL {full_tok:,} (upper bound) = {ptok + full_tok:,.0f}")
P(f"hard caps: server must answer by launch+{PROBE_P0} s (gate P0) else exit; function timeout {PROBE_FN} s; worst-case billed = ({PROBE_FN}+{OVH:.0f}) s -> ${usd(PROBE_FN + OVH):.2f}")
P(f"P0-fail cost (server never ready, e.g. missing sm_90 kernels, #69046): <= ({PROBE_P0}+25) s -> ${usd(PROBE_P0 + OVH):.2f}")
for R in RS:
    s = min(PROBE_FN, VLLM_START + (ptok + full_tok) / R + DRAIN) + OVH
    P(f"  R={R:5d} tok/s -> sampling {(ptok + full_tok) / R:5.0f} s; expected billed {s:5.0f} s = ${usd(s):.2f}" + ("  (sampling cut by deadline)" if VLLM_START + (ptok + full_tok) / R + DRAIN > PROBE_FN else ""))
P("The probe is the only stage that can reach 'start-up' unknowns; it prices every later stage by MEASURING R, candidates/item and accepted length.\n")

P("=" * 100); P("4. STAGE 1 - SAMPLING (vLLM, adaptive stop at 300 counted; cost = (start + tokens/R + drain + overhead) x rate)"); P("=" * 100)
P("Transformers path, MEASURED (ladder 2048): per-row $ = chunk secs/30 x rate -> " + ", ".join(f"{c} ${cell_sec / 30 * RATE:.4f}" for c, cell_sec in (("L3-full", 419.9), ("L3-mid", 408.8), ("L3-mini", 396.4), ("L1-full", 388.5), ("L2-full", 399.3), ("L2-mid", 178.7))))
for s in ("B", "C", "A"):
    n = need[s]; rows_n = 4 * n
    tf = sum(n * sched[c] / 40 * 4 * {"L3-full": 419.9, "L3-mid": 408.8, "L3-mini": 396.4, "L1-full": 388.5, "L2-full": 399.3, "L2-mid": 178.7}[c] / 30 for c in CELLS) * RATE
    P(f"  [{SCEN[s]}] {n} items, {rows_n} rows, {tokens_for(n) / 1e6:.2f}M tokens -> Transformers (measured) ${tf:,.0f}  => NOT viable; vLLM required")
P("vLLM (UNMEASURED R; sensitivity):")
hdr = f"{'scenario':32s} {'items':>6s} {'tokens':>8s} | " + " ".join(f"R={R:<5d}" for R in RS)
P(hdr)
samp = {}
for s in ("B", "C", "A"):
    n = need[s]; t = tokens_for(n)
    cs = [usd(VLLM_START + t / R + DRAIN + OVH) for R in RS]; samp[s] = dict(zip(RS, cs))
    P(f"{SCEN[s]:32s} {n:6d} {t / 1e6:7.2f}M | " + " ".join(f"${c:6.2f}" for c in cs))
SAMPLE_FN = 8400
P(f"hard cap for the stage: function timeout {SAMPLE_FN} s -> worst-case ${usd(SAMPLE_FN + OVH):.2f}; the stage also stops when counted accepted >= 300 (adaptive) or the 2,400-item pool is exhausted.")
P("Plausibility anchor (vendor, NOT ours, B200 not H200): 5,328 tok/s at 64 concurrent; H200 HBM3e is ~0.6x B200 bandwidth -> R of ~2,000-3,500 would be plausible; the probe gate requires R >= 1,000.\n")

P("=" * 100); P("5. STAGE 2 - SFT (R1 measured: 47.6 s/step, 119.2k tokens/step -> 3.99e-4 s/token; billed $3.538 incl. 28 s fixed)"); P("=" * 100)
import pivot_sample as psmp
_R = psmp.Renderer(os.path.join(HERE, "tok")); _items = pi.build_pool("main", 400)
lens = {c: statistics.mean(len(_R.ids(i["prompt"])) for i in _items if i["stratum"] == c) for c in CELLS}
SFT_S_PER_TOK = 2474.0 / 6.20e6; FIXED = 2502.0 - 2474.0
for s in ("B", "C", "A"):
    n = need[s]; y = yields(s)
    acc = {c: n * sched[c] / 40 * y[c] for c in CELLS}; l2 = acc["L2-full"] + acc["L2-mid"]
    scale = (60.0 / l2) if l2 > 60 else 1.0
    for c in ("L2-full", "L2-mid"): acc[c] *= scale
    tok_epoch = sum(acc[c] * (lens[c] + cell[c]["acc_len"]) for c in CELLS)
    for ep in (3,):
        T = tok_epoch * ep; secs = T * SFT_S_PER_TOK + FIXED; worst_steps = T / 119.2e3
        P(f"  [{SCEN[s]}] counted {sum(acc.values()):.0f} rows, {tok_epoch / 1e3:.0f}k tokens/epoch x {ep} epochs = {T / 1e6:.2f}M tokens -> {secs:.0f} s = ${usd(secs):.2f}; "
          f"gate worst (72 s/step x {worst_steps:.1f} steps + 28 s) = ${usd(worst_steps * 72 + FIXED):.2f}")
TRAIN_FN = 2400
P(f"hard cap: function timeout {TRAIN_FN} s -> worst-case ${usd(TRAIN_FN + OVH):.2f} (R1 needed 2,502 s for 52 steps; this run is ~5x fewer tokens). Fail-fast gate: after 3 steps, <=72 s/step, <=64 GiB, loss falling, else exit 2 + `modal app stop --yes`.")
tr_main = {s: None for s in ("B", "C", "A")}
# keep C as the headline
n = need["C"]; y = yields("C"); acc = {c: n * sched[c] / 40 * y[c] for c in CELLS}; l2 = acc["L2-full"] + acc["L2-mid"]
if l2 > 60:
    for c in ("L2-full", "L2-mid"): acc[c] *= 60 / l2
TR = usd((sum(acc[c] * (lens[c] + cell[c]["acc_len"]) for c in CELLS) * 3) * SFT_S_PER_TOK + FIXED)
P(f"(prompt tokens used: " + ", ".join(f"{c} {lens[c]:.0f}" for c in CELLS) + "; completion = mean measured accepted-candidate length per cell — conservative, shortest-of-4 will be shorter)\n")

P("=" * 100); P("6. STAGE 3 - STAGED EVAL (Transformers+PEFT, 2048 cap; chunk seconds MEASURED in the ladder 2048 run)"); P("=" * 100)
ch = {c["chunk"]: c["secs"] for c in LOGC}
L3F = ch[5]
E0 = LOAD_HF + L3F + OVH
E1 = LOAD_HF + 6 * L3F + OVH
chunk = lambda n, L, T=2048: T * (A0 + A1 * (n / 30) * (L + T / 2)) + 4
r4 = chunk(22, 2443) + chunk(8, 3146)
base_p = LOAD_HF + 238.5 + r4 + OVH
trn_p = 47.8 + 585.9 + r4 + OVH
worst_p = LOAD_HF + sum(chunk(n, L) for n, L in [(30, 631), (30, 986), (30, 1751), (28, 2144), (2, 2518), (22, 2443), (8, 3146)]) + OVH
P(f"E0  adapter-only greedy L3-full, 30 items, 2048 cap vs the EXISTING greedy base ladder row (11/30 finished): chunk {L3F:.1f} s (measured) + load {LOAD_HF:.0f} + {OVH:.0f} -> {E0:.0f} s = ${usd(E0):.2f}")
P(f"E1  L3-full, 3 seeds x {{base, adapter}} at T=1.0, 30 items, 2048 cap, stop_frac OFF: 6 chunks x {L3F:.1f} s + load + overhead -> {E1:.0f} s = ${usd(E1):.2f}  (function timeout 3,000 s -> worst ${usd(3000 + OVH):.2f})")
P(f"E2  FULL task, 30 targets, 2048 cap/turn, one (arm, seed) pass: rounds 0-3 from R1 logs (stop_frac-bound; base 238.5 s, trained 585.9 s) + round 4 priced at the worst-case fit ({r4:.0f} s)")
P(f"      expected pass: base {base_p:.0f} s = ${usd(base_p):.2f}; adapter {trn_p:.0f} s = ${usd(trn_p):.2f};  absolute worst (every round runs 2048 steps): {worst_p:.0f} s = ${usd(worst_p):.2f}")
E2a = usd(base_p) + usd(trn_p); E2b = 2 * E2a
P(f"      seed 0 (both arms) ${E2a:.2f}; seeds 1-2 (4 passes) ${E2b:.2f}  (hard cap per pass: function timeout 3,300 s = ${usd(3300 + OVH):.2f}; all 6 passes at the cap ${6 * usd(3300 + OVH):.2f})")
R3 = 0.4115
P(f"E3  regression check (R1 measured 167 s billed ${R3:.4f}): ${R3:.2f}")
P(f"E4  optional judged-condition (512/turn, T=1.0, official eval_interp.py), 3 repeats x (base $0.7461 + adapter $0.9989, R1 measured): ${3 * (0.7461 + 0.9989):.2f}\n")

P("=" * 100); P("7. TOTALS (headline: scenario C + R=2,500; other cells in brackets)"); P("=" * 100)
probe_exp = usd(min(PROBE_FN, VLLM_START + (ptok + full_tok) / 2500 + DRAIN) + OVH)
P(f"{'stage':44s} {'expected':>9s} {'worst-case (hard cap)':>22s}  go / stop rule")
tab = [("S0 probe (vLLM, 40 items x k=4 + 4 FULL x 4)", probe_exp, usd(PROBE_FN + OVH), "gates P0-P5 (preregistration)"),
       ("S1 sampling to 300 counted (C, R=2,500)", samp["C"][2500], usd(SAMPLE_FN + OVH), ">=300 counted or no training"),
       ("S2 SFT 3 epochs on ~300 rows (C)", TR, usd(TRAIN_FN + OVH), "health gate; finish +15pp"),
       ("E0 adapter L3-full greedy screen", usd(E0), usd(640 + OVH), "finish >= 16/30 (+15pp over 11/30)"),
       ("E1 L3-full 3 seeds x 2 arms (T=1.0)", usd(E1), usd(3000 + OVH), "finish +15pp, paired"),
       ("E2a FULL task seed 0, both arms", E2a, 2 * usd(3300 + OVH), "success rate under 2048 budget"),
       ("E2b FULL task seeds 1-2, both arms", E2b, 4 * usd(3300 + OVH), "only if E1 passes"),
       ("E3 regression check", R3, R3, "no drop > prereg margin")]
for nme, e, w, g in tab: P(f"{nme:44s} ${e:8.2f} ${w:21.2f}  {g}")
upto_e0 = sum(t[1] for t in tab[:4]); allx = sum(t[1] for t in tab); worst = sum(t[2] for t in tab)
P(f"{'cumulative to first learning signal (S0..E0)':44s} ${upto_e0:8.2f} ${sum(t[2] for t in tab[:4]):21.2f}")
P(f"{'ALL STAGES':44s} ${allx:8.2f} ${worst:21.2f}   (optional E4 judged-condition +${3 * (0.7461 + 0.9989):.2f})")
P("\nSampling sensitivity of the total (expected, all stages, R x scenario):")
base_rest = probe_exp + TR + usd(E0) + usd(E1) + E2a + E2b + R3
P(f"{'scenario':32s} " + " ".join(f"R={R:<5d}" for R in RS))
for s in ("B", "C", "A"): P(f"{SCEN[s]:32s} " + " ".join(f"${base_rest + samp[s][R]:6.2f}" for R in RS))
P("\nNOTE: the 3 pivot-specific stages (S0, S1, S2) are cheap compared with the staged eval, which is where the money goes; E1/E2b are conditional and can be skipped when E0 or E1 fails.")
open(os.path.join(HERE, "PIVOT_COST.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))

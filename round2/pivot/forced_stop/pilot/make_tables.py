import json
R=json.load(open('out/pilot_results.json'))
def fmt(b,f="any_of_4"):
    x=b[f]; return f"{x['rate']*100:.1f}% [{x['wilson95'][0]*100:.0f}–{x['wilson95'][1]*100:.0f}] ({x['k']}/{x['n']})"
CUTS=[1800,1600,1400,1200,1000]; T=["L3-full","L3-mid","L3-mini"]
o=[]
o.append("**Table A. Rescue by tier and cut** (all sampled traces for that tier/cut; design L3-full = 327 traces, mid/mini = 60 each). any-of-4 = share of traces with ≥1 of 4 forced answers scored correct (Wilson 95% over traces); per-sample = share of the 4×n samples correct (Wilson over samples, naive: siblings are correlated, so it is too narrow).\n")
o.append("| tier | cut | traces | any-of-4 | per-sample | mean per-trace p |\n|---|---|---|---|---|---|")
for t in T:
    for c in CUTS:
        b=R["rescue_by_tier_cut"].get(f"{t}|{c}")
        if b: o.append(f"| {t} | {c} | {b['traces']} | {fmt(b)} | {fmt(b,'per_sample')} | {b['mean_per_trace_p']:.3f} |")
o.append("\n**Table B. Same, split by whether the prefix already contained the correct function (P2).** All tiers pooled.\n")
o.append("| cut | P2 at the cut | traces | any-of-4 | per-sample | strict candidate (no 2nd pass) any-of-4 | strict per-sample |\n|---|---|---|---|---|---|---|")
for c in CUTS:
    for p in (True,False):
        b=R["rescue_all_tiers_by_cut_P2status"][f"{c}|P2={p}"]; s=R["strict_candidate_by_cut_P2status"][f"{c}|P2={p}"]
        o.append(f"| {c} | {'true' if p else 'false'} | {b['traces']} | {fmt(b)} | {fmt(b,'per_sample')} | {fmt(s)} | {fmt(s,'per_sample')} |")
o.append("\n**Table C. Share of truncated traces whose prefix already contains the answer** (population = all 1,504 truncated S1 L3 traces, from `population_flags.json`; P1 = both gold components named, P2 = P1 + the planted gate function written (truth-table equal), P3 = P2 + the gold effect number).\n")
o.append("| cut | P1 | P2 | P3 | P2 L3-full | P2 L3-mid | P2 L3-mini |\n|---|---|---|---|---|---|---|")
P=R["prefix_has_answer_population_truncated_L3"]
for c in CUTS:
    a=P[f"ALL|{c}"]; r=lambda k,p: f"{P[f'{k}|{c}'][p]['rate']*100:.1f}%"
    o.append(f"| {c} | {a['P1']['rate']*100:.1f}% | {a['P2']['rate']*100:.1f}% ({a['P2']['k']}/{a['P2']['n']}) [{a['P2']['wilson95'][0]*100:.0f}–{a['P2']['wilson95'][1]*100:.0f}] | {a['P3']['rate']*100:.1f}% | {r('L3-full','P2')} | {r('L3-mid','P2')} | {r('L3-mini','P2')} |")
o.append("\n**Table D. Population-weighted rescue (approximate).** Pilot rate within each P2 stratum, re-weighted to the population P2 share of that tier and cut. Assumes a P2 stratum behaves the same in the pilot as in the population; no CI.\n")
o.append("| tier | cut | population P2 share | any-of-4 | per-sample |\n|---|---|---|---|---|")
for t in T:
    for c in CUTS:
        b=R["population_weighted_rescue"].get(f"{t}|{c}")
        if b: o.append(f"| {t} | {c} | {b['pop_P2_share']*100:.1f}% | {b['any_of_4']*100:.1f}% | {b['per_sample']*100:.1f}% |")
o.append("\n**Table E. Strict candidate rate (correct ∧ no second pass), by tier and cut.**\n")
o.append("| tier | cut | any-of-4 | per-sample |\n|---|---|---|---|")
for t in T:
    for c in CUTS:
        b=R["strict_candidate_by_tier_cut"].get(f"{t}|{c}")
        if b: o.append(f"| {t} | {c} | {fmt(b)} | {fmt(b,'per_sample')} |")
open('out/tables.md','w').write("\n".join(o)); print("\n".join(o))

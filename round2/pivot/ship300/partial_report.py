#!/usr/bin/env python3
"""PARTIAL, information only, NO ship decision: success counts and paired diff on the seeds both arms completed. Does not call decide()/run()."""
import json, sys
import ship_decision as SD
SG, DPA = SD.SG, SD.DPA
files = sys.argv[1:-1]; out = sys.argv[-1]
docs = [json.load(open(f)) for f in files]
sd = {}
for a in (SD.CHAMP, SD.NEW):
    sd[a] = {}
    for d in docs: sd[a].update(d.get(a, {}))
items = SD.ship_items()
ids_both = [i["id"] for i in items if i["id"] in sd[SD.CHAMP] and i["id"] in sd[SD.NEW]]
sub = [i for i in items if i["id"] in set(ids_both)]
rec = {a: {i: sd[a][i] for i in ids_both} for a in sd}
g = SG.gate(sub, rec, [SD.NEW], SD.CHAMP, m=1)
stats = g["gates"][SD.NEW]["vs_champion"]["arms"]
res = {"LABEL": "PARTIAL: no ship decision (decide()/ship_decision.run never executed)", "n_paired_seeds": len(ids_both),
       "arm_seed_counts": {a: len(sd[a]) for a in sd},
       "table": {a: DPA.arm_table(rec[a], ids_both, stats[a]) for a in rec}, "headline": SD.paired_block(g)}
json.dump(res, open(out, "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str)[:3500])

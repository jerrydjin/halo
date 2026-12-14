#!/usr/bin/env python3
"""Cut a SMALL real-format fixture out of the finished forced-stop pilot ($0, CPU) so code can be built and tested without the 10 MB pilot files.
Writes fixtures/{pilot_data.json,samples.jsonl,s1_records.jsonl,README.txt}: N traces per tier, same schemas as the pilot (pilot_build.py / samples.jsonl) and the S1 pool record
(merged_samples.jsonl: id,j,stratum,seed,text,finished,finish_reason,n_tokens,...). Read-only on the pilot / S1 files."""
import json, os, random
from pathlib import Path
HERE = Path(__file__).resolve().parent; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging"))
PIL = STG / "round2/pivot/forced_stop/pilot"; S1 = STG / "proof/real/pivot/s1_sample/sample/filtered/merged_samples.jsonl"
N = {"L3-full": 8, "L3-mid": 3, "L3-mini": 3}
D = json.load(open(PIL / "data/pilot_data.json")); samples = [json.loads(l) for l in open(PIL / "out/samples.jsonl")]
have = {r["tid"] for r in samples}; rng = random.Random(5); pick = []
for tier, n in N.items():
    pool = [t for t in D["traces"] if t["stratum"] == tier and t["tid"] in have]; pick += rng.sample(pool, n)
tids = {t["tid"] for t in pick}
s1 = {}
for l in open(S1):
    r = json.loads(l); k = f'{r["id"]}|{r["j"]}'
    if k in tids and not r["finished"]: s1[k] = r
assert set(s1) == tids, tids - set(s1)
(HERE / "fixtures").mkdir(exist_ok=True)
json.dump({"meta": D["meta"], "traces": pick}, open(HERE / "fixtures/pilot_data.json", "w"), separators=(",", ":"))
with open(HERE / "fixtures/samples.jsonl", "w") as f:
    for r in samples:
        if r["tid"] in tids: f.write(json.dumps(r) + "\n")
with open(HERE / "fixtures/s1_records.jsonl", "w") as f:
    for r in s1.values(): f.write(json.dumps(r) + "\n")
print(len(pick), "traces", sum(1 for r in samples if r["tid"] in tids), "samples", len(s1), "s1 records", {k: v for k, v in list(s1.values())[0].items() if k != "text"})

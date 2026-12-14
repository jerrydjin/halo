#!/usr/bin/env python3
"""Local CPU test of run_pilot against the fake server (this box). Also re-derives the request ids independently with the tokenizer and compares with what the server received."""
import json, os, sys, tempfile, time, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; STG = Path("/workspace/halo-staging"); PIV = STG / "round2/pivot"
sys.path[:0] = [str(HERE), str(PIV / "modal")]
import pilot_stage as S, fake_server as F
D = json.load(open(HERE / "data/pilot_data.json")); work = tempfile.mkdtemp(prefix="pilot_local_")
small = {"meta": D["meta"], "traces": D["traces"][:10] + [t for t in D["traces"] if t["group"] == "ext"][:4]}; sp = os.path.join(work, "small.json"); json.dump(small, open(sp, "w"))
srv = F.start(18793); cfg = {"fn_timeout": 90, "dl": 80, "p0_s": 20, "parallel": 4, "metrics_every_s": 0.3}
res = S.run_pilot(cfg, time.time(), sp, start_server=lambda lp: (None, open(lp, "w")), base_url="http://127.0.0.1:18793", out_root=os.path.join(work, "out"), exit_fn=lambda c: None)
recs = [json.loads(l) for l in open(os.path.join(work, "out/samples.jsonl"))]; chains = [json.loads(l) for l in open(os.path.join(work, "out/chains.jsonl"))]
exp = 4 * sum(len(t["cuts"]) for t in small["traces"])
print(json.dumps({"verdict": res["verdict"], "samples": len(recs), "expected": exp, "received_by_fake": len(F.RECEIVED) - 1, "tails_ok": all(r["tail"] == S.TRIPLE for r in F.RECEIVED[1:]), "max_tokens": {r["max_tokens"] for r in F.RECEIVED}, "temps": {r["temperature"] for r in F.RECEIVED},
                  "optional_on_chains": sum(c["optional_on"] for c in chains), "chains": len(chains), "state": res["state"], "metrics_rows": sum(1 for _ in open(os.path.join(work, "out/metrics_series.jsonl")))}, default=list))
# gating: force a tiny budget so optional/ext are skipped
F.RECEIVED.clear(); import shutil
cfg2 = dict(cfg, dl=80, fn_timeout=90)
os.environ["X"] = "1"

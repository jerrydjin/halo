#!/usr/bin/env python3
"""CPU: write data/render_checks.json (prompt text + expected sha of the full token-id request) for a few traces; the Modal CPU preflight re-renders them inside the container."""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; STG = Path(os.environ.get("HALO_STAGING", "/workspace/halo-staging")); PIV = STG / "round2/pivot"
sys.path[:0] = [str(PIV), str(STG / "interp"), str(STG / "scripts"), str(STG / "ladder"), str(STG / "round2"), str(HERE)]
import pivot_items as PI
D = json.load(open(HERE / "data/pilot_data.json")); HEADER = [200001, 200008]; TRIPLE = [200010, 200001, 200004]
picks = [(D["traces"][0], 1800), (D["traces"][1], 1600), (D["traces"][5], 1000), (D["traces"][200], 1400), (next(t for t in D["traces"] if t["stratum"] == "L3-mid"), 1800), (next(t for t in D["traces"] if t["stratum"] == "L3-mini"), 1600)]
checks = []
for t, nom in picks:
    it = PI.build_item(t["seed"], t["stratum"]); c = next(x for x in t["cuts"] if x["nominal"] == nom)
    ids = t["prompt_ids"] + HEADER + t["body_ids"][:c["cut"]] + TRIPLE
    checks.append({"tid": t["tid"], "nominal": nom, "prompt_text": it["prompt"], "sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]})
json.dump({"checks": checks}, open(HERE / "data/render_checks.json", "w")); print(len(checks), [c["tid"] for c in checks])

#!/usr/bin/env python3
"""Sum Modal billing (today, hourly, by resource) for the given app ids. Provisional until the billing hour closes. Usage: billing.py ap-... [ap-...] [--json out]"""
import json, subprocess, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
rows = json.loads(subprocess.check_output(["/workspace/modal-venv/bin/modal", "billing", "report", "--for", "today", "-r", "h", "--show-resources", "--json"], text=True))
out = {}
for a in args:
    rs = [r for r in rows if r["object_id"] == a]
    out[a] = {"usd": round(sum(float(r["cost"]) for r in rs), 6), "by_resource": {}, "description": rs[0]["description"] if rs else None, "rows": len(rs)}
    for r in rs:
        out[a]["by_resource"][r["resource"]] = round(out[a]["by_resource"].get(r["resource"], 0) + float(r["cost"]), 6)
out["total_usd"] = round(sum(v["usd"] for k, v in out.items() if k.startswith("ap-")), 6)
print(json.dumps(out, indent=1))

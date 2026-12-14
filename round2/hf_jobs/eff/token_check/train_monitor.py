import subprocess, re, json, sys, math
jid = sys.argv[1]
t = subprocess.run(["hf","jobs","logs",jid],capture_output=True,text=True,timeout=120).stdout.replace("\r","\n")
rows = []
for m in re.finditer(r"\[grpo\] (\{.*?\})(?=\s|$)", t):
    try: rows.append(json.loads(m.group(1)))
    except Exception: pass
seen = {}
for r in rows: seen[r["step"]] = r
rows = [seen[k] for k in sorted(seen)]
print("steps logged", len(rows), "last", rows[-1]["step"] if rows else None)
keys = sorted({k for r in rows for k in r})
print("keys", keys)
bad = [r["step"] for r in rows if any(isinstance(v,(int,float)) and not math.isfinite(v) for v in r.values())]
print("nonfinite steps", bad)
def avg(xs): return sum(xs)/len(xs) if xs else float("nan")
for lo in range(0, len(rows), 10):
    c = rows[lo:lo+10]
    print(f"steps {c[0]['step']}-{c[-1]['step']}: loss {avg([r['loss'] for r in c]):.4f} gnorm {avg([r['grad_norm'] for r in c]):.4f} s/step {avg([r['step_s'] for r in c]):.1f} max {max(r['step_s'] for r in c):.1f} peak {max(r['peak_gib'] for r in c):.2f} lr {c[-1]['learning_rate']}")
print([l for l in t.split("\n") if "health" in l.lower() or "Traceback" in l or "OOM" in l or "out of memory" in l.lower()][-5:])

#!/usr/bin/env python3
"""$0 local preflight for e0_effort: real Mini template render at 0.2/0.1/0.9/unset, real L3 items, effort_twin, Modal function-spec literals. No Modal, no GPU."""
from __future__ import annotations
import ast, os, re, sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIVOT = HERE.parent
MD = PIVOT / "modal"
STAGING = Path("/workspace/halo-staging")
for p in (MD, PIVOT, STAGING / "ladder", STAGING / "interp", STAGING / "eval", STAGING / "round2", STAGING / "hcr"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def check_function_spec() -> dict:
    ev = (MD / "modal_pivot_eval.py").read_text()
    sh = (MD / "run_pivot.sh").read_text()
    # timeouts
    stages = dict((m[0], (int(m[1]), int(m[2]))) for m in re.findall(r"STAGES = (\{.*?\})", ev, re.S) and [])
    # parse STAGES literally
    m = re.search(r"STAGES = (\{[^}]+\})", ev)
    stages = ast.literal_eval(m.group(1)) if m else {}
    tab = dict((a, (int(t), int(d))) for a, t, d in re.findall(r"^\s*(\w+)\)\s+F=\S+;\s+T=(\d+);\s+DL=(\d+);;", sh, re.M))
    t, dl = stages.get("e0_effort", (None, None))
    # remote function uses **KW (gpu) and timeout=238; preflight uses **KW0, no gpu
    remote = re.search(r"@app\.function\(timeout=(\d+), \*\*KW\)\ndef remote_e0_effort", ev)
    pre = re.search(r"@app\.function\(timeout=(\d+), cpu=.*?\*\*KW0\)\ndef preflight", ev, re.S)
    worst = round((min(t, dl + 12) + 100) * 0.001414, 4) if t else None
    ok = (t == 238 and dl == 226 and tab.get("e0_effort") == (238, 226)
          and remote and int(remote.group(1)) == 238
          and pre and "gpu" not in pre.group(0)
          and worst == 0.4779 and worst < 0.50)
    return {"ok": bool(ok), "stages_e0_effort": [t, dl], "launcher": tab.get("e0_effort"),
            "remote_timeout": int(remote.group(1)) if remote else None, "worst_case_usd": worst,
            "preflight_is_cpu": bool(pre) and "gpu" not in (pre.group(0) if pre else "gpu")}


def main():
    import pivot_real_effort_preflight as EP
    import pivot_stage_eval as E
    out = {
        "effort_render": EP.effort_render_preflight(),
        "effort_twin": E.effort_twin(),
        "function_spec": check_function_spec(),
    }
    out["ok"] = all(out[k]["ok"] for k in out)
    dest = HERE / "LOCAL_PREFLIGHT.json"
    dest.write_text(json.dumps(out, indent=2, default=str))
    print("LOCAL_PREFLIGHT", "OK" if out["ok"] else "FAIL")
    print("  render", out["effort_render"]["ok"], "twin", out["effort_twin"]["ok"], "spec", out["function_spec"])
    # print effort lines only (short)
    for r in out["effort_render"].get("rows", [])[:8]:
        print(f"  {r['id']} kw={r['kwarg']!s:5} got={r['got']} ok={r['ok']} n={r['n_tokens']}")
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()

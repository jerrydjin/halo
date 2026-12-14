"""CPU re-score of a full-cap eval_interp run: python3 summarize_fullcap.py <run_dir> (needs competition/interp_env on the checkout).
finish = episode ended with a parsed-or-written CLAIM block (bucket != truncated); success = scorer bucket 'success';
CWF = success / finish. Wilson 95% per arm; exact two-sided McNemar on the paired per-seed outcomes."""
import json, sys
from collections import Counter
from math import comb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "competition" / "interp_env"))
from eval_metrics import wilson, score_records  # noqa: E402


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(run):
    run = Path(run); A = {}
    for arm in ("base", "trained"):
        recs = json.loads((run / arm / "records.json").read_text()); _, bk = score_records(recs)
        A[arm] = {r["seed"]: {"bucket": b, "success": b == "success", "finish": b != "truncated",
                              "max_turn_tokens": max([t["n_tokens"] for t in r["turns"]] + [(r.get("final") or {}).get("n_tokens", 0)])}
                  for r, b in zip(recs, bk)}
    out = {}
    for arm, d in A.items():
        n = len(d); s = sum(x["success"] for x in d.values()); f = sum(x["finish"] for x in d.values())
        out[arm] = {"n": n, "success": [s, n, *map(lambda v: round(v, 4), wilson(s, n))], "finish": [f, n, *map(lambda v: round(v, 4), wilson(f, n))],
                    "cwf": [s, f, *map(lambda v: round(v, 4), wilson(s, f))], "buckets": dict(Counter(x["bucket"] for x in d.values())),
                    "max_turn_tokens_max": max(x["max_turn_tokens"] for x in d.values()),
                    "episodes_all_turns_le_1024": sum(x["max_turn_tokens"] <= 1024 for x in d.values()),
                    "episodes_all_turns_le_512": sum(x["max_turn_tokens"] <= 512 for x in d.values())}
    seeds = sorted(A["base"])
    for key in ("success", "finish"):
        b = sum(1 for s in seeds if A["trained"][s][key] and not A["base"][s][key]); c = sum(1 for s in seeds if A["base"][s][key] and not A["trained"][s][key])
        out[f"mcnemar_{key}"] = {"trained_only": b, "base_only": c, "p_exact_two_sided": round(mcnemar(b, c), 6)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

import json, os, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), "/workspace/halo-staging/round2/pivot/modal"]
import pilot_stage as S, fake_server as F
D = json.load(open(HERE / "data/pilot_data.json")); work = tempfile.mkdtemp(); sp = os.path.join(work, "s.json"); json.dump(D, open(sp, "w"))
F.DELAY[0] = 0.15; srv = F.start(18794); cfg = {"fn_timeout": 62, "dl": 50, "p0_s": 20, "parallel": 24, "metrics_every_s": 1}
res = S.run_pilot(cfg, time.time(), sp, start_server=lambda lp: (None, open(lp, "w")), base_url="http://127.0.0.1:18794", out_root=work + "/out", exit_fn=lambda c: None)
ch = [json.loads(l) for l in open(work + "/out/chains.jsonl")]
print(res["verdict"], res["state"], "samples", res["samples_written"], "chains", len(ch), "with_opt", sum(c["optional_on"] for c in ch), "groups", {g: sum(1 for c in ch if c["group"] == g) for g in ("l3full","ext")} if False else "")
print("required cuts complete for all started chains:", all(set(c["cuts_run"]) >= {1800, 1600} for c in ch))

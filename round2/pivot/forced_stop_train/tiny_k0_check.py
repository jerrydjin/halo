#!/usr/bin/env python3
"""Tiny-model check for fix50 (CPU, $0): after training ONLY on k=0 anchor groups (run_tiny_fs_grpo.py --arm fix50 --dataset <k0 anchors>),
P(<|end_message|>) as the first thinking token must go DOWN vs the init adapter (the k=0 stop gets A < 0, the continuation A > 0).
Also re-states the advantages with Halo's compute_group_advantages for those rows. Usage: tiny_k0_check.py WORK K0_JSONL"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "modal"), str(HERE.parent / "grpo")]
import fs_common as F, build_groups as B


def main(work, k0):
    import torch
    from peft import PeftModel
    from run_tiny_offline_grpo import tiny_model_vocab
    work = Path(work); rows = F.read_jsonl(k0)
    tok = F.load_tokenizer("/workspace/halo-staging/round2/pivot/tok")
    adv = [B.advantage_probe(r, "quantile_norm") for r in rows]
    stop_adv = [p["advantages"][i] for p in adv for i in p["forced_index"]]; cont_adv = [p["advantages"][i] for p in adv for i in p["natural_index"]]
    last = sorted((work / "out").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))[-1]
    def p_end(adapter):
        m = PeftModel.from_pretrained(tiny_model_vocab(work / "tiny_model"), str(adapter)).eval(); out = []
        for r in rows:
            ids = F.enc(tok, r["prompt"])[-256:]; assert ids[-1] == F.HEADER_IDS[-1]
            with torch.no_grad(): out.append(float(torch.softmax(m(input_ids=torch.tensor([ids])).logits[0, -1].float(), -1)[F.END]))
        return out
    a, b = p_end(work / "init_adapter"), p_end(last)
    res = {"stop_advantages": stop_adv, "continue_advantages": cont_adv, "p_end_init": a, "p_end_trained": b, "trained_ckpt": last.name,
           "ok": all(x < 0 for x in stop_adv) and all(x > 0 for x in cont_adv) and all(y < x for x, y in zip(a, b))}
    print("TINY_K0_CHECK " + json.dumps(res)); return res


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3])["ok"] else 1)

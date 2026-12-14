"""Container-side bodies of modal_fullswing_train.py (importable on CPU without modal or torch; heavy imports happen inside the functions):
data staging and sha/row checks, the SFT rendering check (B3) through Halo's real data pipeline, the tiny-model CPU dry run of Halo's real SFT
trainer through fsw_sft.py, the guarded GPU training body with result.json, and the adapter on/off log-prob check."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
MARK = {"mm": "<|message_model|>", "think": "<|content_thinking|>", "text": "<|content_text|>", "end": "<|end_message|>",
        "eos": "<|content_model_end_sampling|>"}
CHILD_ENV_DROP = ("MODAL_APP_ID", "MODAL_CLOUD_APP_ID", "SEED", "REPEATS")   # the parent, not the child, stops the app after a gate abort
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")
LOGPROB_MIN_LEFT_S = 300
EFFECT_MIN = 1e-3


def _paths():
    for p in (REPO, REPO / "competition" / "interp_env", REPO / "competition" / "repro", REPO / "round2" / "pivot" / "forced_stop_train",
              REPO / "round2" / "pivot" / "modal", REPO / "round2" / "fullcap", HERE):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ---------------------------------------------------------------- files
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def count_rows(path):
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def verify_data(path, expect_sha, expect_rows):
    rep = {"path": str(path), "present": Path(path).is_file()}
    if rep["present"]:
        rep["sha256"] = sha256_file(path); rep["rows"] = count_rows(path)
    rep["ok"] = bool(rep["present"] and rep.get("sha256") == expect_sha and rep.get("rows") == expect_rows)
    return rep


def stage_data(src, dst, expect_sha, expect_rows):
    """Copy the committed rows to the path the config names, then check sha and row count of the copy."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return verify_data(dst, expect_sha, expect_rows)


def leak_report_ok(path):
    try:
        rep = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return {"ok": False, "error": repr(e)[:200]}
    return {"ok": rep.get("pass") is True and rep.get("overlaps") == {"seed": 0, "exact": 0, "struct": 0}, "n": rep.get("n"),
            "skipped": rep.get("skipped"), "overlaps": rep.get("overlaps")}


def read_rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def expected_completion(row):
    t = row["messages"][-1]
    return (f"{MARK['mm']}{MARK['think']}{t['reasoning_content']}{MARK['end']}{MARK['mm']}{MARK['text']}{t['content']}{MARK['end']}"
            f"{MARK['eos']}")


def pick_rows(rows, n=3):
    """Fixed, varied picks from the first kept episode: its first turn, a middle turn and its last (claim) turn."""
    s = rows[0]["seed"]; ep = [r for r in rows if r["seed"] == s]
    idx = sorted({0, len(ep) // 2, len(ep) - 1})
    out = [ep[i] for i in idx]
    return out[:n] if len(out) >= n else out + [r for r in rows if r["seed"] != s][: n - len(out)]


def pctl(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q / 100 * len(xs)) - 1)] if xs else None


def find_adapter(ckpt_root):
    """The largest checkpoint-N under ckpt_root holding adapter_config.json + adapter_model.safetensors, else None."""
    best = None
    for d in Path(ckpt_root).glob("checkpoint-*") if Path(ckpt_root).is_dir() else []:
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m and (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file():
            if best is None or int(m.group(1)) > best[0]:
                best = (int(m.group(1)), d)
    return str(best[1]) if best else None


def adapter_lora_b(adapter_dir):
    _paths()
    import fs_offline_grpo as W
    return W.file_checksum(adapter_dir)[1]


# ---------------------------------------------------------------- B3 rendering check (needs Mini's tokenizer)
def load_mini_tokenizer(revision=MODEL_REV):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, trust_remote_code=True)


def _halo_collator(args, sft_config, tok, hf_config, gen, packing):
    from halo.data.collators.factory import select_data_collator
    return select_data_collator(
        tokenizer=tok, padding_free=sft_config.padding_free, packing=packing, train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template, pad_to_multiple_of=sft_config.pad_to_multiple_of, use_context_parallel=False,
        train_on_last_assistant_only=args.train_on_last_assistant_only, model_config=hf_config, generation_config=gen,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, keeps_packed_rows=False,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention, emit_varlen_one_document=True)


def _one_row_check(row, x, y, tok):
    th, ans = row["messages"][-1]["reasoning_content"], row["messages"][-1]["content"]
    history = [{k: v for k, v in m.items() if k in ("role", "content")} for m in row["messages"][:-1]]
    trained = [i for i, lab in enumerate(y) if lab != -100]
    rep = {"seed": row["seed"], "turn": row["turn"], "tokens": len(x), "trained_tokens": len(trained)}
    if not trained:
        rep.update(ok=False, error="no trained token"); return rep
    contiguous_to_end = trained == list(range(trained[0], len(x)))
    prompt_ids, comp_ids = x[: trained[0]], x[trained[0]:]
    prompt_text = tok.decode(prompt_ids, skip_special_tokens=False); comp_text = tok.decode(comp_ids, skip_special_tokens=False)
    gen_prompt = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, reasoning_effort=0.1)
    gen_ids = tok(gen_prompt, add_special_tokens=False)["input_ids"]
    want = expected_completion(row)
    ids = {k: tok.convert_tokens_to_ids(v) for k, v in MARK.items()}
    region, think_n, ans_n = None, 0, 0
    for i, t in enumerate(x):
        if t == ids["think"]:
            region = "think"
        elif t == ids["text"]:
            region = "text"
        if i >= trained[0] and t not in ids.values():
            think_n += region == "think"; ans_n += region == "text"
    exact = prompt_text == gen_prompt and comp_text == want and prompt_ids == gen_ids
    shifted = (gen_prompt == prompt_text + MARK["mm"] and MARK["mm"] + comp_text == want)   # the marker sits in the generation prompt
    rep.update({
        "a_thinking_and_answer_trained": think_n > 0 and ans_n > 0 and th in comp_text and ans in comp_text,
        "trained_thinking_tokens": think_n, "trained_answer_tokens": ans_n,
        "b_no_history_trained": contiguous_to_end and not any(m["role"] == "assistant" and m["content"] in comp_text for m in history),
        "c_prompt_equals_eval_render": prompt_text == gen_prompt, "c_prompt_ids_equal": prompt_ids == gen_ids,
        "d_completion_equals_template": comp_text == want, "boundary": "exact" if exact else ("marker_in_generation_prompt" if shifted else "MISMATCH"),
        "prompt_tail": prompt_text[-80:], "gen_prompt_tail": gen_prompt[-80:], "completion_head": comp_text[:120], "want_head": want[:120]})
    rep["ok"] = bool(rep["a_thinking_and_answer_trained"] and rep["b_no_history_trained"] and rep["boundary"] != "MISMATCH")
    return rep


def rendering_check(cfg_path, rows_path, n=3, length_report=True):
    """Halo's real SFT data path (parse -> load JSONL -> prepare_chat_text_split -> collator) on n fixed rows with this config, checked
    against what eval_interp renders. Also: token lengths of every row, and the packed step count for one epoch. Reports, never raises."""
    _paths()
    rep = {"config": str(cfg_path), "rows_path": str(rows_path)}
    try:
        import fsw_sft
        from datasets import DatasetDict, load_dataset
        from transformers import AutoConfig, GenerationConfig
        from halo.entrypoints.data_setup import prepare_chat_text_split
        (args, sft_config, model_config, _dist), popped = fsw_sft.parse_config(cfg_path)
        tok = load_mini_tokenizer(); tok.pad_token = sft_config.pad_token or tok.pad_token
        hf_config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REV, trust_remote_code=True)
        try:
            gen = GenerationConfig.from_pretrained(MODEL_ID, revision=MODEL_REV)
        except OSError:
            gen = None
        rows = pick_rows(read_rows(rows_path), n)
        work = Path(tempfile.mkdtemp(prefix="fsw_render_")); p = work / "rows3.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        train = load_dataset("json", data_files=str(p), split="train")       # the Arrow path Halo's local-file loader takes
        tr, _ = prepare_chat_text_split(DatasetDict(train=train, test=train.select([0])), tok, args, sft_config, hf_config, gen,
                                        desc="fsw-render-check")
        col = _halo_collator(args, sft_config, tok, hf_config, gen, packing=False)
        checks, trained_ids = [], Counter()
        for i, row in enumerate(rows):
            b = col([{"input_ids": tr[i]["input_ids"], "attention_mask": tr[i]["attention_mask"]}])
            x, y = b["input_ids"][0].tolist(), b["labels"][0].tolist()
            checks.append(_one_row_check(row, x, y, tok)); trained_ids.update(t for t, lab in zip(x, y) if lab != -100)
        rep["rows"] = checks
        try:   # the packed path the run takes: same trained tokens as the three rows collated alone
            from halo.data.pipeline.coordinated_map import coordinated_pack
            packed = coordinated_pack(tr, seq_length=sft_config.max_length, strategy=sft_config.packing_strategy, num_proc=1, split="train")
            pcol = _halo_collator(args, sft_config, tok, hf_config, gen, packing=True); ptr = Counter()
            for j in range(len(packed)):
                b = pcol([{k: packed[j][k] for k in packed[j].keys()}])
                ptr.update(t for t, lab in zip(b["input_ids"][0].tolist(), b["labels"][0].tolist()) if lab != -100)
            rep["packed"] = {"rows": len(packed), "trained_tokens": sum(ptr.values()), "same_trained_tokens_as_unpacked": ptr == trained_ids}
        except Exception as e:  # noqa: BLE001
            rep["packed"] = {"error": repr(e)[:300]}
        rep["boundary"] = sorted({c.get("boundary") for c in checks})
        if length_report:
            rep["lengths"] = length_and_steps(rows_path, args, sft_config, tok, hf_config, gen)
        rep["ok"] = all(c.get("ok") for c in checks) and len(set(rep["boundary"])) == 1 and rep["packed"].get("same_trained_tokens_as_unpacked") is True
    except Exception as e:  # noqa: BLE001
        rep.update(ok=False, error=repr(e)[:600])
    return rep


def length_and_steps(rows_path, args, sft_config, tok, hf_config, gen):
    """Token length of every row (Halo's render) and the packed optimizer steps of one epoch with the config's test_size split."""
    from halo.data.sources.loading import load_datasets_auto
    from halo.entrypoints.data_setup import prepare_chat_text_split, template_column_kwargs
    from halo.data.pipeline.coordinated_map import coordinated_pack
    ds, _ = load_datasets_auto(str(rows_path), args.test_size, args.dataset_ratio, data_parallel_rank=0, data_parallel_size=1,
                               template_columns=template_column_kwargs(args), conversation_field=args.conversation_field)
    tr, ev = prepare_chat_text_split(ds, tok, args, sft_config, hf_config, gen, desc="fsw-length-report")
    lens = [len(r) for r in tr["input_ids"]]
    packed = coordinated_pack(tr, seq_length=sft_config.max_length, strategy=sft_config.packing_strategy, num_proc=1, split="train")
    accum = sft_config.gradient_accumulation_steps
    per_epoch = math.ceil(len(packed) / accum)
    return {"train_rows": len(tr), "eval_rows": len(ev), "token_len": {"p10": pctl(lens, 10), "p50": pctl(lens, 50), "p90": pctl(lens, 90),
            "max": max(lens), "sum": sum(lens)}, "packed_rows": len(packed), "steps_per_epoch_est": per_epoch,
            "max_steps": sft_config.max_steps, "max_steps_within_one_epoch": sft_config.max_steps <= per_epoch,
            "epochs_at_max_steps": round(sft_config.max_steps / max(1, per_epoch), 2)}


# ---------------------------------------------------------------- tiny CPU dry run of the real trainer
def build_tiny_model_dir(d, tokdir):
    _paths()
    from pivot_tiny_model import TINY_TEXT, force_cpu_conv_reference
    force_cpu_conv_reference()
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    t = dict(TINY_TEXT); t.update(vocab_size=201024, unpadded_vocab_size=200058, eos_token_id=2)
    Inkling2LoopForCausalLM(Inkling2LoopTextConfig(**t)).save_pretrained(d)
    for f in TOK_FILES:
        if (Path(tokdir) / f).is_file():
            shutil.copy(Path(tokdir) / f, Path(d) / f)
    return Path(d)


def make_tiny_init_adapter(mdir, out_dir, r, alpha, targets):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    torch.manual_seed(0)
    m = get_peft_model(Inkling2LoopForCausalLM.from_pretrained(str(mdir), dtype=torch.float32),
                       LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets, task_type=TaskType.CAUSAL_LM, init_lora_weights=False))
    m.save_pretrained(str(out_dir))
    return Path(out_dir)


def mini_tokdir(hf_home="/mnt/halo/hf", revision=MODEL_REV):
    p = Path(hf_home) / "hub" / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots" / revision
    return p if (p / "tokenizer.json").is_file() else None


def tiny_dry_run(work, cfg_path, rows_path, tokdir, mode, gate_src, timeout=420, n_rows=6, max_len=4096):
    """Halo's real sft.py main() through fsw_sft.py (subprocess tiny_sft_body.py) on a tiny Inkling2Loop for 1 step from a tiny init
    adapter (r4 / alpha 8, non-zero lora_B). ok = rc 0, FSW_INIT_JSON live == file, adapter saved, lora_B changed, saved adapter reloads."""
    _paths()
    import yaml
    from pivot_tiny_model import LORA_TARGETS
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    rep = {"mode": mode, "work": str(work)}
    try:
        mdir = build_tiny_model_dir(work / "tiny_model", tokdir)
        init = make_tiny_init_adapter(mdir, work / "init_adapter", 4, 8, LORA_TARGETS)
        rep["init_lora_B"] = adapter_lora_b(init)
        rows = sorted(read_rows(rows_path), key=lambda r: len(json.dumps(r)))[:n_rows]
        (work / "tiny_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cfg = yaml.safe_load(Path(cfg_path).read_text())
        cfg.update(model_name_or_path=str(mdir), dataset=[str(work / "tiny_rows.jsonl")], output_dir=str(work / "out"), lora_target_modules=LORA_TARGETS,
                   lora_r=4, lora_alpha=8, gradient_accumulation_steps=1, max_steps=1, warmup_steps=0, save_steps=1, bf16=False, fp16=False,
                   use_cpu=True, max_length=max_len, dataset_num_proc=1, packing=False, logging_steps=1)   # CPU has no varlen kernel: unpacked rows
        (work / "tiny_cfg.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        gate = work / "gate.yaml"; gate.write_text(Path(gate_src).read_text().replace("max_seconds_per_step: 72.0", "max_seconds_per_step: 600.0"))
        env = dict(os.environ, HALO_SFT_HEALTH_GATE=str(gate), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   WANDB_DISABLED="true", TOKENIZERS_PARALLELISM="false", FSW_REPO_ROOT=str(REPO), FSW_STEP_LOG=str(work / "steps.json"),
                   FSW_INIT_REPORT=str(work / "init.json"), PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
        for k in CHILD_ENV_DROP:
            env.pop(k, None)
        t0 = time.time()
        p = subprocess.run([sys.executable, str(HERE / "tiny_sft_body.py"), str(work / "tiny_cfg.yaml"), "--init-adapter", str(init), "--init-mode", mode,
                            "--expect-lora", "4,8"], cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr; (work / "stdout.txt").write_text(out)
        rep.update(rc=p.returncode, secs=round(time.time() - t0, 1))
        rep["init_report"] = json.loads((work / "init.json").read_text()) if (work / "init.json").is_file() else None
        rep["steps"] = json.loads((work / "steps.json").read_text()) if (work / "steps.json").is_file() else None
        saved = find_adapter(work / "out")
        rep["saved_adapter"] = saved
        if saved:
            rep["saved_lora_B"] = adapter_lora_b(saved)
            rep["lora_B_changed"] = rep["saved_lora_B"]["sha16"] != rep["init_lora_B"]["sha16"]
            try:
                import torch
                from peft import PeftModel
                from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
                import fsw_sft
                pm = PeftModel.from_pretrained(Inkling2LoopForCausalLM.from_pretrained(str(mdir), dtype=torch.float32), saved)
                rep["reload_matches_file"] = fsw_sft.live_lora_b(pm)["sha16"] == rep["saved_lora_B"]["sha16"]
            except Exception as e:  # noqa: BLE001
                rep["reload_matches_file"] = False; rep["reload_error"] = repr(e)[:300]
        ir = rep["init_report"] or {}
        rep["ok"] = bool(p.returncode == 0 and ir.get("live_lora_B_before_step1", {}).get("sha16") == rep["init_lora_B"]["sha16"]
                         and (ir.get("key_load") or {}).get("missing_lora_keys") == 0 and saved and rep.get("lora_B_changed") and rep.get("reload_matches_file"))
        if not rep["ok"]:
            rep["tail"] = out.splitlines()[-40:]
    except Exception as e:  # noqa: BLE001
        rep.update(ok=False, error=repr(e)[:600])
    return rep


# ---------------------------------------------------------------- GPU training body
def child_env(base=None):
    env = dict(os.environ if base is None else base)
    for k in CHILD_ENV_DROP:
        env.pop(k, None)
    return env


def _commit_loop(volume, stop, every=30):
    while not stop.wait(every):
        try:
            volume.commit()
        except Exception as e:  # noqa: BLE001 - a failed periodic commit must not kill the run
            print("[fullswing] commit failed", type(e).__name__, flush=True)


def _commit(volume):
    if volume is None:
        return
    try:
        volume.commit()
    except Exception as e:  # noqa: BLE001
        print("[fullswing] commit failed", type(e).__name__, flush=True)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def train_summary(run_dir, ckpt_root, init_dir, log_path):
    """Steps, losses, s/step, peak GiB and the new adapter's sha + lora_B against the init adapter's, from what the run left behind."""
    s = {}
    steps_p = Path(run_dir) / "steps.json"
    rec = json.loads(steps_p.read_text()) if steps_p.is_file() else {"steps": [], "logs": []}
    s["steps_done"] = max((r["step"] for r in rec["steps"]), default=0)
    s["per_step_loss"] = [{"step": lg["step"], "loss": lg["loss"]} for lg in rec["logs"] if "loss" in lg]
    walls = [r["wall_s"] for r in rec["steps"]]
    s["s_per_step_mean"] = round(sum(walls) / len(walls), 2) if walls else None
    s["s_per_step_mean_after_first"] = round(sum(walls[1:]) / len(walls[1:]), 2) if len(walls) > 1 else None
    s["peak_gib"] = max((r["peak_gib"] for r in rec["steps"] if r.get("peak_gib") is not None), default=None)
    end = [lg for lg in rec["logs"] if "train_loss" in lg]
    s["train_loss"] = end[-1]["train_loss"] if end else None
    log = Path(log_path).read_text(errors="replace") if Path(log_path).is_file() else ""
    s["loss_lines"] = [ln for ln in log.splitlines() if "'loss'" in ln][:60]
    s["gate_lines"] = [ln for ln in log.splitlines() if ln.startswith("[sft_health_gate]")][:6]
    s["init_json"] = next((json.loads(ln.split(" ", 1)[1]) for ln in log.splitlines() if ln.startswith("FSW_INIT_JSON ")), None)
    ad = find_adapter(ckpt_root)
    s["adapter_dir"] = ad
    if ad:
        s["adapter_sha256"] = sha256_file(Path(ad) / "adapter_model.safetensors")
        s["adapter_config"] = {k: json.loads((Path(ad) / "adapter_config.json").read_text()).get(k) for k in ("r", "lora_alpha", "target_modules")}
        new, old = adapter_lora_b(ad), adapter_lora_b(init_dir)
        s["lora_B"] = {"new": new, "init": old, "changed": new["sha16"] != old["sha16"]}
    return s


def train_body(launch, expect_sha, expect_rows, *, lit, volume=None, t_start=None, clock=time.time):
    """The GPU function's body. `lit` holds the modal file's literals (INIT, INIT_SHA, EXPECT_SHA, EXPECT_ROWS, T_FN, CONFIG, DATA_SRC,
    DATA_DST, CKPT_ROOT, RUN_ROOT, INIT_MODE, GATE). result.json is written whatever happens to the child. Optional: EXPECT_SHA None = no
    frozen data literal (the entrypoint already checked the local file; the staged copy is still checked against the arguments), and
    EFFECT_MIN for the log-prob gate (default the module's EFFECT_MIN)."""
    _paths()
    import fullcap_lib as FL
    t_start = t_start or clock()
    deadline = t_start + lit["T_FN"]
    run_dir = Path(lit["RUN_ROOT"]) / f"train_{int(launch)}"; run_dir.mkdir(parents=True, exist_ok=True)
    res = {"launch": launch, "run_dir": str(run_dir), "init": lit["INIT"], "init_mode": lit["INIT_MODE"], "config": lit["CONFIG"], "rc": None}
    out = run_dir / "result.json"

    def done(**kw):
        res.update(kw); res["wall_s"] = round(clock() - t_start, 1); write_json(out, res); _commit(volume); return res

    init_file = Path(lit["INIT"]) / "adapter_model.safetensors"
    res["init_sha256"] = sha256_file(init_file) if init_file.is_file() else None
    if res["init_sha256"] != lit["INIT_SHA"]:
        return done(error="ckpt-50 adapter sha256 mismatch or missing: nothing loaded")
    if lit["EXPECT_SHA"] is not None and (expect_sha, expect_rows) != (lit["EXPECT_SHA"], lit["EXPECT_ROWS"]):
        return done(error="entrypoint sha/rows differ from the frozen literals")
    res["data"] = stage_data(lit["DATA_SRC"], lit["DATA_DST"], expect_sha, expect_rows)
    if not res["data"]["ok"]:
        return done(error="staged data sha/rows mismatch")
    if find_adapter(lit["CKPT_ROOT"]) or (Path(lit["CKPT_ROOT"]).is_dir() and any(Path(lit["CKPT_ROOT"]).glob("checkpoint-*"))):
        return done(error=f"{lit['CKPT_ROOT']} already holds checkpoints: move them aside before a new run (the eval picks the largest)")
    env = child_env()
    env.update(FSW_STEP_LOG=str(run_dir / "steps.json"), FSW_INIT_REPORT=str(run_dir / "init.json"), HALO_SFT_HEALTH_GATE=lit["GATE"],
               FSW_REPO_ROOT=str(REPO), FSW_INIT_ADAPTER_MODE=lit["INIT_MODE"])
    cmd = [sys.executable, str(HERE / "fsw_sft.py"), lit["CONFIG"], "--init-adapter", lit["INIT"], "--init-mode", lit["INIT_MODE"]]
    res["argv"] = cmd
    stop = threading.Event()
    if volume is not None:
        threading.Thread(target=_commit_loop, args=(volume, stop), daemon=True).start()
    log = run_dir / "train.log"
    try:
        trip = max(60.0, deadline - clock() - 90)       # leave time to write result.json and commit
        res.update(FL.run_guarded(cmd, trip_s=trip, log_path=str(log), env=env))
        res["trip_s"] = round(trip, 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"run_guarded raised {type(e).__name__}: {str(e)[:300]}"
    finally:
        stop.set()
    try:
        res.update(train_summary(run_dir, lit["CKPT_ROOT"], lit["INIT"], log))
    except Exception as e:  # noqa: BLE001
        res["summary_error"] = repr(e)[:300]
    res["gate_abort"] = res.get("rc") == 2 and any("FAIL" in ln or "reasons=" in ln for ln in res.get("gate_lines", []))
    res["trained_ok"] = bool(res.get("rc") == 0 and not res.get("tripped") and res.get("adapter_dir") and (res.get("lora_B") or {}).get("changed"))
    done()
    if res["gate_abort"]:
        import sft_health_gate as G     # transformers-backed: loaded only on the abort path
        res["modal_app_stop"] = G.stop_modal_app(); done()
        return res
    left = deadline - clock()
    if not res["trained_ok"]:
        return done(logprob_check={"skipped": "training did not succeed"})
    if left < LOGPROB_MIN_LEFT_S:
        return done(logprob_check={"skipped": f"only {left:.0f} s left (< {LOGPROB_MIN_LEFT_S})"})
    try:
        res["logprob_check"] = logprob_check(res["adapter_dir"], lit["INIT"], lit["DATA_DST"], effect_min=lit.get("EFFECT_MIN", EFFECT_MIN))
    except Exception as e:  # noqa: BLE001
        res["logprob_check"] = {"error": repr(e)[:400]}
    res["adapter_effect_ok"] = bool((res["logprob_check"] or {}).get("adapter_effect_ok"))
    return done()


# ---------------------------------------------------------------- adapter on/off log-prob check
def completion_for(backend, row):
    """(prompt, completion, how): prompt = what eval_interp renders for the row's history; completion = the rest of the full render when the
    full render extends the prompt, else the literal Mini completion template."""
    hist = [{k: v for k, v in m.items() if k in ("role", "content")} for m in row["messages"][:-1]]
    prompt = backend.render(hist)
    apply = getattr(backend.processor or backend.tok, "apply_chat_template")
    full = apply(hist + [row["messages"][-1]], tokenize=False, add_generation_prompt=False, **backend.kw)
    if full.startswith(prompt) and row["messages"][-1]["reasoning_content"] in full[len(prompt):]:
        return prompt, full[len(prompt):], "full_render_suffix"
    want = expected_completion(row)
    return (prompt[: -len(MARK["mm"])], want, "template_literal_marker_moved") if prompt.endswith(MARK["mm"]) else (prompt, want, "template_literal")


def mean_logprob(backend, prompt, completion):
    torch = backend.torch
    p = backend.tok(prompt, add_special_tokens=False)["input_ids"]; c = backend.tok(completion, add_special_tokens=False)["input_ids"]
    dev = next(backend.model.parameters()).device
    ids = torch.tensor([p + c], device=dev)
    with torch.no_grad():
        logits = backend.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, len(p) - 1: -1].float()
    lp = torch.log_softmax(logits, dim=-1).gather(-1, torch.tensor(c, device=dev)[:, None])[:, 0]
    return float(lp.mean()), len(c)


def logprob_check(adapter_dir, ckpt50_dir, rows_path, n=2, effect_min=EFFECT_MIN):
    """Base Mini (eval_interp.HFBackend: multimodal loader, bf16, eager) + the new adapter ('default') + ckpt-50 ('ckpt50'). Mean per-token
    log-prob of n fixed completions under (i) new adapter, (ii) disable_adapter(), (iii) ckpt-50. adapter_effect_ok = mean |i-ii| and mean
    |i-iii| both > effect_min."""
    _paths()
    import eval_interp as EV
    a = argparse.Namespace(model=EV.MODEL_ID, revision=EV.MODEL_REV, loader="multimodal", attn="eager", adapter=adapter_dir, effort=0.1)
    t0 = time.time()
    be = EV.HFBackend(a, log=print)
    be.model.load_adapter(ckpt50_dir, adapter_name="ckpt50")
    rows = pick_rows(read_rows(rows_path), 3)
    rows = [rows[0], rows[-1]][:n]
    per = []
    for row in rows:
        prompt, comp, how = completion_for(be, row)
        be.model.set_adapter("default"); on, nt = mean_logprob(be, prompt, comp)
        with be.model.disable_adapter():
            off, _ = mean_logprob(be, prompt, comp)
        be.model.set_adapter("ckpt50"); c50, _ = mean_logprob(be, prompt, comp)
        be.model.set_adapter("default")
        per.append({"seed": row["seed"], "turn": row["turn"], "completion_tokens": nt, "how": how, "new": on, "off": off, "ckpt50": c50})
    m = {k: sum(r[k] for r in per) / len(per) for k in ("new", "off", "ckpt50")}
    return {"per_completion": per, "mean": m, "abs_new_minus_off": abs(m["new"] - m["off"]), "abs_new_minus_ckpt50": abs(m["new"] - m["ckpt50"]),
            "adapter_effect_ok": abs(m["new"] - m["off"]) > effect_min and abs(m["new"] - m["ckpt50"]) > effect_min, "secs": round(time.time() - t0, 1)}

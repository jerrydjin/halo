"""CPU data dry-run of the round-1 SFT data path at whatever Halo is on PYTHONPATH. No model weights, no GPU, no spend.
Usage: PYTHONPATH=<halo checkout> python competition/repro/cpu_dryrun.py <label> <out.json>
Needs: DRYRUN_CFG = the competition config with `dataset:` set to the local interp_round1.jsonl, `output_dir:` somewhere
writable and `use_cpu: true` added (TrainingArguments refuses bf16 without a GPU); MINI_TOK_DIR = a folder with only Mini's
tokenizer/config files (tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja, config.json,
generation_config.json, tiktoken/tokenizer.model; no weights). Not part of the judged rerun."""
import sys, os, json, hashlib, statistics, collections
label, outp = sys.argv[1], sys.argv[2]
sys.argv = ["sft.py", os.environ["DRYRUN_CFG"], f"--output_dir=/tmp/halo-dryrun-out-{label}"]
import halo
from halo.configs.sft import SFTScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from trl import SFTConfig
from halo.entrypoints.script import parse_script_args
args, sft_config, model_config, dist_args = parse_script_args(SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
print("HALO_FILE", halo.__file__)
from transformers import AutoTokenizer, AutoConfig, GenerationConfig
D = os.environ["MINI_TOK_DIR"]
tok = AutoTokenizer.from_pretrained(D); tok.pad_token = sft_config.pad_token
hf_config = AutoConfig.from_pretrained(D); gen = GenerationConfig.from_pretrained(D)
from halo.data.sources.loading import load_datasets_auto
from halo.entrypoints.data_setup import template_column_kwargs, prepare_chat_text_split
ds, pre = load_datasets_auto(args.dataset, args.test_size, args.dataset_ratio, data_parallel_rank=0, data_parallel_size=1,
                             template_columns=template_column_kwargs(args), conversation_field=args.conversation_field)
tr, ev = prepare_chat_text_split(ds, tok, args, sft_config, hf_config, gen, desc="dry-run-" + label)
from halo.data.collators.factory import select_data_collator
def collator(packing):
    return select_data_collator(tokenizer=tok, padding_free=sft_config.padding_free, packing=packing,
        train_on_completions_only=args.train_on_completions_only, assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=sft_config.pad_to_multiple_of, use_context_parallel=False,
        train_on_last_assistant_only=args.train_on_last_assistant_only, model_config=hf_config, generation_config=gen,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, keeps_packed_rows=False,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention, emit_varlen_one_document=True)
ids = {n: tok.convert_tokens_to_ids(n) for n in ["<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"]}
print("special ids", ids)
def classify(input_ids, labels):
    """Count trained tokens (labels != -100) by region: thinking body, answer body, structural markers."""
    c = collections.Counter(); state = None; segs = 0
    for t, l in zip(input_ids, labels):
        if t == ids["<|content_thinking|>"]: state = "thinking"
        elif t == ids["<|content_text|>"]: state = "answer"
        if l == -100: continue
        if t == ids["<|message_model|>"]: segs += 1
        if t in ids.values(): c["markers"] += 1
        else: c[state or "other"] += 1
        if t == ids["<|end_message|>"] or t == ids["<|content_model_end_sampling|>"]: pass
    return c, segs
# A) unpacked, one row per batch
col = collator(False)
lens = []; tot = collections.Counter(); h = hashlib.sha256(); trained_rows = 0; segs_hist = collections.Counter(); first_trained = None
train_ids = []
for i in range(len(tr)):
    r = tr[i]; b = col([{"input_ids": r["input_ids"], "attention_mask": r["attention_mask"]}])
    x = b["input_ids"][0].tolist(); y = b["labels"][0].tolist()
    lens.append(len(x)); train_ids.append(x)
    c, segs = classify(x, y); tot.update(c); segs_hist[segs] += 1
    n = sum(1 for l in y if l != -100); trained_rows += n > 0
    h.update(json.dumps([x, y]).encode())
    if i == 0: first_trained = tok.decode([t for t, l in zip(x, y) if l != -100])
def q(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
stats = {"label": label, "halo_file": halo.__file__, "train_rows": len(tr), "eval_rows": len(ev), "total_rows": len(tr)+len(ev),
  "token_len": {"min": min(lens), "median": statistics.median(lens), "p90": q(lens, .9), "max": max(lens), "sum": sum(lens)},
  "rows_with_trained_tokens": trained_rows, "trained_tokens_by_region": dict(tot),
  "trained_tokens_total": sum(tot.values()), "trained_fraction": round(sum(tot.values())/sum(lens), 4),
  "trained_message_model_segments_per_row": dict(segs_hist), "unpacked_ids_labels_sha256": h.hexdigest(),
  "first_row_trained_text": first_trained}
# B) packed
from halo.data.pipeline.coordinated_map import coordinated_pack, resolve_map_num_proc
packed = coordinated_pack(tr, seq_length=sft_config.max_length, strategy=sft_config.packing_strategy, num_proc=resolve_map_num_proc(sft_config.dataset_num_proc), split="train")
pcol = collator(True); ptot = collections.Counter(); plens = []; ph = hashlib.sha256()
for i in range(len(packed)):
    rr = packed[i]; b = pcol([{k: rr[k] for k in rr.keys()}])
    x = b["input_ids"][0].tolist(); y = b["labels"][0].tolist(); plens.append(len(x))
    c, _ = classify(x, y); ptot.update(c)
stats["packed"] = {"rows": len(packed), "max_len": max(plens), "sum_len": sum(plens), "trained_tokens_by_region": dict(ptot),
                   "trained_tokens_total": sum(ptot.values()), "columns": list(packed.column_names)}
json.dump(stats, open(outp, "w"), indent=1)
print("STATS", json.dumps({k: v for k, v in stats.items() if k != "first_row_trained_text"}, indent=1))
print("FIRST ROW TRAINED TEXT:", repr(first_trained[:700]))

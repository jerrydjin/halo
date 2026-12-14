"""Subprocess body for run_tiny_fs_grpo.py: fs_offline_grpo.run() on a tiny Inkling2Loop (real Mini vocab/tokenizer), CPU, float32.
Only load_model_and_tokenizer is replaced (Halo's loader maps to an accelerator); everything else is offline.py's own main() plus the wrapper's patches.
Also records what Halo's tokenizer produced (no eos on natural rows, template-exact forced rows) to $FS_TINY_TOKSTATS."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ.get("PIVOT_MODAL_DIR", str(HERE.parent / "modal"))]
import torch  # noqa: E402
from pivot_tiny_model import force_cpu_conv_reference  # noqa: E402

force_cpu_conv_reference()
import fs_common as F  # noqa: E402
import fs_offline_grpo as W  # noqa: E402


def tiny_loader(context, cfg, model_config, args, attn_default=None):
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    tok = AutoTokenizer.from_pretrained(model_config.model_name_or_path, trust_remote_code=True)
    tok.pad_token = args.pad_token or tok.pad_token
    model = Inkling2LoopForCausalLM.from_pretrained(model_config.model_name_or_path, dtype=torch.float32)
    return model, tok


def install_token_stats(path):
    import halo.trainers.grpo.offline.group_rows as GR
    stock = GR.tokenize_offline_grpo_rows
    stats = {"rows": 0, "forced_rows": 0, "forced_template_exact": 0, "natural_rows": 0, "natural_with_eos_or_end": 0, "max_prompt": 0, "max_completion": 0}

    def wrapped(batch, indices, **kw):
        out = stock(batch, indices, **kw)
        for p, c in zip(out["prompt_input_ids"], out["completion_input_ids"]):
            stats["rows"] += 1; stats["max_prompt"] = max(stats["max_prompt"], len(p)); stats["max_completion"] = max(stats["max_completion"], len(c))
            if c[:3] == F.END_TRIPLE:
                stats["forced_rows"] += 1; stats["forced_template_exact"] += c[-2:] == F.CLOSE_IDS
            elif c[:2] == F.HEADER_IDS:
                stats["grpo_rows"] = stats.get("grpo_rows", 0) + 1
            else:
                stats["natural_rows"] += 1; stats["natural_with_eos_or_end"] += (F.EOS in c) or (F.END in c)
        Path(path).write_text(json.dumps(stats))
        return out

    GR.tokenize_offline_grpo_rows = wrapped


if __name__ == "__main__":
    install_token_stats(os.environ["FS_TINY_TOKSTATS"])
    sys.exit(W.run(sys.argv[1:], model_loader=tiny_loader))

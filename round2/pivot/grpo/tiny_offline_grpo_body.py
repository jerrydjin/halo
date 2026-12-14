"""Body run in a subprocess by run_tiny_offline_grpo.py: Halo's offline-GRPO main() minus the GPU-only model load (the script's loader maps to an accelerator).
Everything else is the script's own code path: parse_script_args -> init_training_script -> render_offline_grpo_row (chat template) ->
configure_adapter_training (PEFT) -> OfflineGRPOTrainer (tokenize_offline_splits, advantages, drop_degenerate_groups) -> run_trainer, with our callbacks."""
import importlib.util, os, sys
from functools import partial
from pathlib import Path

REPO = Path(os.environ["PIVOT_REPO"]); sys.path.insert(0, str(REPO)); sys.path.insert(0, os.environ["PIVOT_GRPO_DIR"]); sys.path.insert(0, os.environ["PIVOT_MODAL_DIR"]); sys.path.insert(0, str(REPO / "competition" / "interp_env"))
import torch
from pivot_tiny_model import force_cpu_conv_reference
force_cpu_conv_reference()
spec = importlib.util.spec_from_file_location("offline_script", REPO / "scripts/training/grpo/offline.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
import sft_health_gate as G, grpo_callbacks as C
from transformers import AutoTokenizer
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map


def main():
    args, cfg, model_config, dist_args = S.parse_script_args(S.OfflineGRPOScriptArguments, S.OfflineGRPOConfig, S.ModelArguments, S.ParallelismArguments)
    context = S.init_training_script(args, cfg, model_config, dist_args, script_prefix="offline-grpo", trainer_cls=S.OfflineGRPOTrainer)
    ds, presharded = S.load_script_datasets(args, context.parallelism_config, conversation_field="prompt")
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    tok = AutoTokenizer.from_pretrained(model_config.model_name_or_path, trust_remote_code=True); tok.pad_token = args.pad_token or tok.pad_token
    model = Inkling2LoopForCausalLM.from_pretrained(model_config.model_name_or_path, dtype=torch.float32)
    tok, _ = S.apply_prompt_completion_window(args, model, tok, max_prompt_length=cfg.max_prompt_length, max_completion_length=cfg.max_completion_length)
    peft_config = S.configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    proc = coordinated_map(ds, partial(S.render_offline_grpo_row, tokenizer=tok, **template_column_kwargs(args)), desc="Applying chat templates", num_proc=1)
    callbacks = S.configure_balancing_and_build_callbacks(args, cfg, model, context, generate_callback=None)
    gate = G.load_gate_config(os.environ.get("HALO_SFT_HEALTH_GATE")); G.install(gate)
    C.install(os.environ["PIVOT_GRPO_OUT"], None)
    trainer = S.OfflineGRPOTrainer(model=model, args=cfg, train_dataset=proc["train"], eval_dataset=proc["test"], processing_class=tok, peft_config=peft_config, ref_model=None,
                                   callbacks=callbacks, resume_checkpoint=context.resume_checkpoint, **S.distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=presharded))
    ex = trainer.train_dataset
    cols = list(ex.column_names); print("TINY_COLS", cols, "rows", len(ex), flush=True)
    row0 = ex[0]; print("TINY_ROW0", {k: (len(v) if hasattr(v, "__len__") else v) for k, v in row0.items()}, flush=True)
    S.run_trainer(trainer, context, method_name="Offline GRPO")


if __name__ == "__main__":
    S.with_distributed_teardown(main)()

# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import subprocess
import json
import torch
import torch.distributed as dist
import transformers
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer

local_rank = None


class SyncCocoEvalCallback(transformers.TrainerCallback):
    def __init__(self, training_args: TrainingArguments, model_path: str):
        self.training_args = training_args
        self.model_path = model_path

    def on_save(self, args, state, control, **kwargs):
        if not self.training_args.coco_sync_eval_enable:
            return control
        if not self.training_args.coco_sync_eval_dataset_jsonl:
            return control

        is_distributed = dist.is_available() and dist.is_initialized()
        is_main_process = getattr(args, "process_index", 0) == 0

        # Keep all ranks in lockstep during sync eval to avoid NCCL collective mismatch/timeouts.
        if is_distributed:
            dist.barrier()

        if not is_main_process:
            if is_distributed:
                dist.barrier()
            return control

        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not (checkpoint_dir / "adapter_config.json").exists():
            print(f"[SYNC-COCO] Skip {checkpoint_dir.name}: adapter_config.json not ready")
            return control

        eval_script = project_root / "tools" / "eval_qwenvl_grounding.py"
        reports_dir = Path(args.output_dir) / "coco_reports_sync"
        reports_dir.mkdir(parents=True, exist_ok=True)
        output_json = reports_dir / f"eval_{checkpoint_dir.name}.json"

        cmd = [
            sys.executable,
            str(eval_script),
            "--model_path",
            self.model_path,
            "--adapter_path",
            str(checkpoint_dir),
            "--dataset_jsonl",
            self.training_args.coco_sync_eval_dataset_jsonl,
            "--device",
            self.training_args.coco_sync_eval_device,
            "--iou_thresholds",
            self.training_args.coco_sync_eval_iou_thresholds,
            "--max_new_tokens",
            str(self.training_args.coco_sync_eval_max_new_tokens),
            "--output_json",
            str(output_json),
        ]
        if self.training_args.coco_sync_eval_dataset_root:
            cmd.extend(["--dataset_root", self.training_args.coco_sync_eval_dataset_root])
        if self.training_args.coco_sync_eval_limit > 0:
            cmd.extend(["--limit", str(self.training_args.coco_sync_eval_limit)])

        env = os.environ.copy()
        if self.training_args.coco_sync_eval_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = self.training_args.coco_sync_eval_visible_devices

        print(f"[SYNC-COCO] Evaluating {checkpoint_dir.name} ...")
        ret = subprocess.run(cmd, env=env, check=False)
        if ret.returncode != 0:
            raise RuntimeError(f"[SYNC-COCO] eval failed for {checkpoint_dir.name}, exit_code={ret.returncode}")

        report = json.loads(output_json.read_text(encoding="utf-8"))
        coco = report.get("coco_like", {})
        per_class_coco = report.get("per_class_coco_like", {})
        print(
            "[SYNC-COCO] "
            f"step={state.global_step} "
            f"mAP50_95={float(coco.get('mAP50_95_like', 0.0)):.4f} "
            f"AP50={float(coco.get('AP50_like', 0.0)):.4f} "
            f"AP75={float(coco.get('AP75_like', 0.0)):.4f} "
            f"AR50={float(coco.get('AR50_like', 0.0)):.4f}"
        )
        if per_class_coco:
            print("[SYNC-COCO] Per-class metrics:")
            print("[SYNC-COCO] class\tgt\tpred\tmAP50_95\tAP50\tAP75\tAR50")
            for cls, metrics in sorted(
                per_class_coco.items(),
                key=lambda item: (-float(item[1].get("mAP50_95_like", 0.0)), item[0]),
            ):
                print(
                    "[SYNC-COCO] "
                    f"{cls}\t{int(metrics.get('gt_instances', 0))}\t{int(metrics.get('pred_instances', 0))}\t"
                    f"{float(metrics.get('mAP50_95_like', 0.0)):.4f}\t"
                    f"{float(metrics.get('AP50_like', 0.0)):.4f}\t"
                    f"{float(metrics.get('AP75_like', 0.0)):.4f}\t"
                    f"{float(metrics.get('AR50_like', 0.0)):.4f}"
                )

        if is_distributed:
            dist.barrier()
        return control


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    attn_implementation = getattr(model_args, "attn_implementation", "flash_attention_2")
    if isinstance(attn_implementation, str) and attn_implementation.startswith("flash"):
        # flash-attn v2 requires Ampere+ (sm80) in most setups; T4 is sm75.
        try:
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                if major < 8:
                    raise RuntimeError(f"device capability sm{major}{minor} is not supported by flash_attention_2")
            import flash_attn  # noqa: F401
        except Exception as e:
            attn_implementation = "sdpa"
            print(f"[WARN] Falling back to attn_implementation='sdpa' because flash attention is unavailable: {e}")

    requested_dtype = None
    if training_args.bf16:
        requested_dtype = torch.bfloat16
    elif getattr(training_args, "fp16", False):
        requested_dtype = torch.float16

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=requested_dtype,
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=requested_dtype,
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=requested_dtype,
        )
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=requested_dtype,
        )
        data_args.model_type = "qwen2vl"

    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

        # Optionally unfreeze vision-side modules while keeping LLM frozen (except LoRA adapters).
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        if model_args.tune_mm_vision:
            for _, p in base_model.visual.named_parameters():
                p.requires_grad = True
        if model_args.tune_mm_mlp:
            for _, p in base_model.visual.merger.named_parameters():
                p.requires_grad = True
    else:
        set_model(model_args, model)

        if torch.distributed.get_rank() == 0:
            model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()
    
    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )
    trainer.add_callback(SyncCocoEvalCallback(training_args=training_args, model_path=model_args.model_name_or_path))

    checkpoints = list(pathlib.Path(training_args.output_dir).glob("checkpoint-*"))
    if checkpoints and getattr(training_args, "auto_resume", False):
        logging.info("checkpoint found and auto_resume=True, resume training")
        try:
            trainer.train(resume_from_checkpoint=True)
        except ValueError as exc:
            # Hyper-parameter or trainable-module changes can alter optimizer groups,
            # making old DeepSpeed optimizer states incompatible with current run.
            if "different number of parameter groups" in str(exc):
                logging.warning(
                    "Auto-resume optimizer state is incompatible with current parameter groups; "
                    "falling back to fresh optimizer/scheduler state while keeping current model init."
                )
                trainer.train()
            else:
                raise
    else:
        if checkpoints:
            logging.info(
                "checkpoint found under output_dir but auto_resume=False, starting a fresh training run"
            )
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()

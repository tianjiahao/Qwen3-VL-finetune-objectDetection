import argparse
import json
import os
import random
import re
from typing import Dict, List, Tuple

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


CANONICAL_LABEL_ALIASES = {
    "漏水": "漏水",
    "漏液": "漏水",
    "液体泄漏": "漏水",
    "渗漏": "漏水",
    "滴漏": "漏水",
    "水蒸气泄漏": "水蒸气泄漏",
    "蒸汽泄漏": "水蒸气泄漏",
    "蒸气泄漏": "水蒸气泄漏",
    "气体泄漏": "水蒸气泄漏",
    "蒸汽": "水蒸气泄漏",
    "冒火星": "冒火星",
    "火花": "冒火星",
    "火星": "冒火星",
    "打火花": "冒火星",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-VL 目标检测微调脚本")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data/Qwen3-VL/weight/Qwen3-VL-4B-Instruct",
        help="本地模型路径或 Hugging Face 模型名",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="/data/Qwen3-VL/dataset",
        help="数据根目录（用于拼接相对图片路径）",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default="/data/Qwen3-VL/dataset/paomaodilou_train500_balanced.jsonl",
        help="训练集 JSON/JSONL 文件路径",
    )
    parser.add_argument(
        "--val_file",
        type=str,
        default="/data/Qwen3-VL/dataset/paomaodilou_val.jsonl",
        help="验证集 JSON/JSONL 文件路径，不存在则不做验证",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data/Qwen3-VL/output/qwen3vl_detection_lora",
        help="输出目录",
    )
    parser.add_argument("--max_length", type=int, default=2048, help="最大 token 长度")
    parser.add_argument(
        "--coord_mode",
        type=str,
        default="normalized",
        choices=["pixel", "normalized"],
        help="训练坐标格式，推荐 normalized 以提升跨分辨率定位稳定性",
    )
    parser.add_argument(
        "--coord_bins",
        type=int,
        default=1000,
        help="normalized 模式下坐标量化范围 [0, coord_bins]",
    )
    parser.add_argument(
        "--canonicalize_targets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否对 assistant JSON 做排序和格式统一，降低学习难度",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning_rate", type=float, default=8e-5)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--dataloader_workers", type=int, default=8)
    parser.add_argument(
        "--use_4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用 4bit QLoRA（默认启用，可用 --no-use_4bit 关闭）",
    )
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
        help="LoRA 目标模块，逗号分隔",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--enable_class_resample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用按类别重采样（默认启用）",
    )
    parser.add_argument(
        "--resample_classes",
        type=str,
        default="漏水,水蒸气泄漏,冒火星",
        help="参与重采样的类别，逗号分隔",
    )
    parser.add_argument(
        "--resample_target_count",
        type=int,
        default=0,
        help="每个类别目标样本数；0表示自动对齐到当前最大类别样本数",
    )
    parser.add_argument(
        "--resample_class_targets",
        type=str,
        default="漏水:220,水蒸气泄漏:180",
        help="按类别单独指定目标样本数，例如 漏水:220,水蒸气泄漏:180；为空则不单独指定",
    )
    parser.add_argument(
        "--cuda_visible_devices",
        type=str,
        default="0,1",
        help="默认使用的GPU编号（如 0,1）；如环境变量已设置则以环境变量为准",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        choices=["flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument(
        "--filter_invalid_samples",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在训练前过滤无效样本（默认开启，避免 eval_loss=nan）",
    )
    return parser.parse_args()


def _normalize_box(box: List[float], width: int, height: int, coord_bins: int) -> List[int]:
    x1, y1, x2, y2 = box
    width = max(width, 1)
    height = max(height, 1)
    vals = [
        round(max(0.0, min(float(x1), width)) / width * coord_bins),
        round(max(0.0, min(float(y1), height)) / height * coord_bins),
        round(max(0.0, min(float(x2), width)) / width * coord_bins),
        round(max(0.0, min(float(y2), height)) / height * coord_bins),
    ]
    vals = [int(max(0, min(v, coord_bins))) for v in vals]
    return vals


def normalize_label(label: str) -> str:
    key = re.sub(r"\s+", "", str(label).strip())
    return CANONICAL_LABEL_ALIASES.get(key, key or "unknown")


def parse_class_targets(spec: str) -> Dict[str, int]:
    targets: Dict[str, int] = {}
    if not spec.strip():
        return targets

    for item in spec.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        label, raw_target = item.split(":", 1)
        label = normalize_label(label)
        try:
            target = int(raw_target.strip())
        except ValueError:
            continue
        if target > 0:
            targets[label] = target
    return targets


def _canonicalize_assistant_text(
    text: str,
    image_size: Tuple[int, int],
    coord_mode: str,
    coord_bins: int,
    canonicalize_targets: bool,
) -> str:
    if not canonicalize_targets and coord_mode == "pixel":
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return text

    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return text

    boxes = obj.get("bboxes_2d", [])
    labels = obj.get("labels", [])
    scores = obj.get("scores", [])
    width, height = image_size

    items = []
    for idx, box in enumerate(boxes):
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            box_vals = [float(v) for v in box]
        except (TypeError, ValueError):
            continue

        if coord_mode == "normalized":
            box_vals = _normalize_box(box_vals, width=width, height=height, coord_bins=coord_bins)
        label = normalize_label(str(labels[idx]) if idx < len(labels) else "unknown")
        score = float(scores[idx]) if idx < len(scores) else 1.0
        items.append((label, box_vals, score))

    if canonicalize_targets:
        items.sort(key=lambda x: (x[0], x[1][0], x[1][1], x[1][2], x[1][3]))

    payload = {
        "bboxes_2d": [x[1] for x in items],
        "labels": [x[0] for x in items],
        "scores": [x[2] for x in items],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _rewrite_user_text(text: str, coord_mode: str, coord_bins: int) -> str:
    if coord_mode == "pixel":
        return text

    hint = (
        f"坐标请使用0到{coord_bins}之间的归一化整数，"
        f"不要输出像素坐标。输出格式保持 JSON 不变。"
    )
    return f"{text.strip()}\n{hint}".strip()


def _to_qwen_messages(
    example: Dict,
    dataset_dir: str,
    coord_mode: str,
    coord_bins: int,
    canonicalize_targets: bool,
) -> Tuple[List[Dict], List[Image.Image]]:
    conversations = example["conversations"]
    images_raw = example.get("image", [])
    if not isinstance(images_raw, list):
        images_raw = [images_raw]

    image_paths = []
    for p in images_raw:
        p = str(p)
        full_path = p if os.path.isabs(p) else os.path.join(dataset_dir, p)
        image_paths.append(full_path)

    image_pool = [{"type": "image", "image": p} for p in image_paths]
    messages: List[Dict] = []
    image_offset = 0

    for turn in conversations:
        role = "user" if turn["from"] == "human" else "assistant"
        text = str(turn["value"])

        if role == "user":
            content: List[Dict] = []
            segments = re.split(r"(<image>)", text)
            for seg in segments:
                if seg == "<image>":
                    if image_offset >= len(image_pool):
                        raise ValueError("<image> 数量超过样本内图片数量")
                    content.append(image_pool[image_offset])
                    image_offset += 1
                elif seg.strip():
                    content.append({"type": "text", "text": seg.strip()})
            messages.append({"role": role, "content": content})
        else:
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    if image_offset != len(image_pool):
        raise ValueError("存在未被 <image> 占位符使用的图片")

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]
    image_size = pil_images[0].size if pil_images else (1, 1)

    converted_messages: List[Dict] = []
    for message in messages:
        if message["role"] == "user":
            new_content = []
            for item in message["content"]:
                if item["type"] == "text":
                    new_content.append(
                        {"type": "text", "text": _rewrite_user_text(item["text"], coord_mode, coord_bins)}
                    )
                else:
                    new_content.append(item)
            converted_messages.append({"role": "user", "content": new_content})
        else:
            assistant_text = message["content"][0]["text"]
            assistant_text = _canonicalize_assistant_text(
                assistant_text,
                image_size=image_size,
                coord_mode=coord_mode,
                coord_bins=coord_bins,
                canonicalize_targets=canonicalize_targets,
            )
            converted_messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}
            )

    return converted_messages, pil_images


def build_collate_fn(
    processor: AutoProcessor,
    dataset_dir: str,
    max_length: int,
    coord_mode: str,
    coord_bins: int,
    canonicalize_targets: bool,
):
    tokenizer = processor.tokenizer

    def collate_fn(examples: List[Dict]) -> Dict[str, torch.Tensor]:
        all_texts: List[str] = []
        all_prompt_lens: List[int] = []
        all_images: List[List[Image.Image]] = []

        for ex in examples:
            messages, images = _to_qwen_messages(
                ex,
                dataset_dir=dataset_dir,
                coord_mode=coord_mode,
                coord_bins=coord_bins,
                canonicalize_targets=canonicalize_targets,
            )
            full_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            # prompt_text 用于将监督范围限定在 assistant 输出上
            # 关键修复：prompt 长度需包含图像 token，必须走 processor.apply_chat_template(..., tokenize=True)
            prompt_inputs = processor.apply_chat_template(
                messages[:-1],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )

            all_texts.append(full_text)
            all_prompt_lens.append(prompt_inputs["input_ids"].shape[1])
            all_images.append(images)

        batch = processor(
            text=all_texts,
            images=all_images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for i, prompt_len in enumerate(all_prompt_lens):
            clip_len = min(prompt_len, labels.shape[1])
            labels[i, :clip_len] = -100

        # 兜底：若某样本无任何监督 token（全 -100），将其最后一个有效 token 设为可监督，避免 loss=nan。
        for i in range(labels.shape[0]):
            if torch.all(labels[i] == -100):
                valid_pos = torch.where(batch["attention_mask"][i] == 1)[0]
                if len(valid_pos) > 0:
                    last_pos = int(valid_pos[-1].item())
                    labels[i, last_pos] = batch["input_ids"][i, last_pos]
        batch["labels"] = labels

        for imgs in all_images:
            for img in imgs:
                img.close()

        return batch

    return collate_fn


def load_split_dataset(train_file: str, val_file: str) -> Tuple[Dataset, Dataset]:
    data_files = {"train": train_file}
    if val_file and os.path.exists(val_file):
        data_files["validation"] = val_file

    ds = load_dataset("json", data_files=data_files)
    train_ds = ds["train"]
    val_ds = ds.get("validation")
    return train_ds, val_ds


def _has_valid_supervision(example: Dict) -> bool:
    conversations = example.get("conversations", [])
    if not isinstance(conversations, list) or len(conversations) < 2:
        return False

    has_human = False
    for turn in conversations:
        role = turn.get("from", "")
        text = str(turn.get("value", "")).strip()
        if role == "human" and text:
            has_human = True
        if role in ("gpt", "assistant") and text:
            return has_human
    return False


def _image_paths_exist(example: Dict, dataset_dir: str) -> bool:
    img_field = example.get("image", [])
    img_list = img_field if isinstance(img_field, list) else [img_field]
    if not img_list:
        return False

    for p in img_list:
        p = str(p)
        full_path = p if os.path.isabs(p) else os.path.join(dataset_dir, p)
        if not os.path.exists(full_path):
            return False
    return True


def filter_invalid_dataset(ds: Dataset, dataset_dir: str, split_name: str) -> Dataset:
    before = len(ds)
    ds = ds.filter(lambda ex: _has_valid_supervision(ex) and _image_paths_exist(ex, dataset_dir))
    after = len(ds)
    print(f"[Filter] {split_name}: {before} -> {after}")
    return ds


def _parse_labels_from_example(example: Dict) -> List[str]:
    conversations = example.get("conversations", [])
    for turn in conversations:
        if turn.get("from") not in ("gpt", "assistant"):
            continue
        text = str(turn.get("value", "")).strip()
        if not text:
            continue

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            continue

        payload = text[start : end + 1]
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue

        labels = obj.get("labels", [])
        if isinstance(labels, list):
                return [normalize_label(str(x)) for x in labels if str(x).strip()]
    return []


def apply_class_resampling(
    train_ds: Dataset,
    classes: List[str],
    target_count: int,
    class_targets: Dict[str, int],
    seed: int,
) -> Dataset:
    indices_by_class: Dict[str, List[int]] = {c: [] for c in classes}

    for idx, ex in enumerate(train_ds):
        label_set = set(_parse_labels_from_example(ex))
        for c in classes:
            if c in label_set:
                indices_by_class[c].append(idx)

    counts = {c: len(v) for c, v in indices_by_class.items()}
    available_counts = [v for v in counts.values() if v > 0]
    if not available_counts:
        print("[Resample] 未找到可重采样类别，跳过。")
        return train_ds

    default_target = target_count if target_count > 0 else max(available_counts)
    rng = random.Random(seed)

    new_indices = list(range(len(train_ds)))
    added = 0
    effective_targets: Dict[str, int] = {}
    for c in classes:
        cls_indices = indices_by_class[c]
        if not cls_indices:
            print(f"[Resample] 类别 {c} 在训练集中为0，跳过。")
            continue

        effective_target = max(default_target, class_targets.get(c, 0))
        effective_targets[c] = effective_target
        need = max(0, effective_target - len(cls_indices))
        if need > 0:
            sampled = [rng.choice(cls_indices) for _ in range(need)]
            new_indices.extend(sampled)
            added += need

    rng.shuffle(new_indices)
    if added == 0:
        print("[Resample] 各类别已平衡，无需补样。")
        return train_ds

    print(f"[Resample] 原始样本: {len(train_ds)}, 新增: {added}, 重采样后: {len(new_indices)}")
    print(f"[Resample] 类别覆盖统计: {counts}, 目标样本数: {effective_targets}")
    return train_ds.select(new_indices)


def main() -> None:
    args = parse_args()

    # 默认使用 0,1 两张卡；如果外部已设置环境变量，则尊重外部配置
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"模型路径不存在: {args.model_path}")
    if not os.path.exists(args.train_file):
        raise FileNotFoundError(f"训练文件不存在: {args.train_file}")

    os.makedirs(args.output_dir, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    device_map = {"": local_rank} if local_rank >= 0 else "auto"

    quant_config = None
    if args.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        quantization_config=quant_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    train_ds, val_ds = load_split_dataset(args.train_file, args.val_file)
    if args.filter_invalid_samples:
        train_ds = filter_invalid_dataset(train_ds, args.dataset_dir, "train")
        if val_ds is not None:
            val_ds = filter_invalid_dataset(val_ds, args.dataset_dir, "validation")

    if args.enable_class_resample:
        classes = [normalize_label(x) for x in args.resample_classes.split(",") if x.strip()]
        if classes:
            train_ds = apply_class_resampling(
                train_ds=train_ds,
                classes=classes,
                target_count=args.resample_target_count,
                class_targets=parse_class_targets(args.resample_class_targets),
                seed=args.seed,
            )
    collate_fn = build_collate_fn(
        processor=processor,
        dataset_dir=args.dataset_dir,
        max_length=args.max_length,
        coord_mode=args.coord_mode,
        coord_bins=args.coord_bins,
        canonicalize_targets=args.canonicalize_targets,
    )

    has_eval = val_ds is not None and len(val_ds) > 0
    if not has_eval:
        print("[Eval] 验证集为空或不可用，已自动关闭 eval。")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        eval_strategy="epoch" if has_eval else "no",
        save_total_limit=args.save_total_limit,
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss" if has_eval else None,
        greater_is_better=False if has_eval else None,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        dataloader_num_workers=args.dataloader_workers,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if has_eval else None,
        data_collator=collate_fn,
    )

    trainer.train()

    final_dir = os.path.join(args.output_dir, "final_lora")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)

    print(f"微调完成，LoRA 权重已保存到: {final_dir}")


if __name__ == "__main__":
    main()
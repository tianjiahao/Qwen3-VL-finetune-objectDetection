#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)


COLOR_MAP = {
    "漏水": "#1f77b4",
    "水蒸气泄漏": "#2ca02c",
    "冒火星": "#d62728",
}

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, type=Path, help="Base model path")
    ap.add_argument("--adapter_path", type=Path, default=None, help="Optional LoRA adapter path")
    ap.add_argument("--image", type=Path, default=None, help="Single image path to run inference on")
    ap.add_argument("--prompt", type=str, default=None, help="Prompt used for single-image inference")
    ap.add_argument("--dataset_jsonl", type=Path, default=None, help="Dataset JSONL used to pick one sample and optionally visualize ground truth")
    ap.add_argument("--dataset_root", type=Path, default=None, help="Root directory for resolving relative image paths in dataset_jsonl")
    ap.add_argument("--index", type=int, default=0, help="0-based sample index when using dataset_jsonl")
    ap.add_argument("--output_image", required=True, type=Path, help="Path to save the annotated image")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hide_ground_truth", action="store_true", help="Do not draw ground-truth boxes even if available")
    return ap.parse_args()


def load_records(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select_model_class(model_path: Path):
    lower = str(model_path).lower()
    name_lower = model_path.name.lower()
    if "qwen3" in lower and "a" in name_lower:
        return Qwen3VLMoeForConditionalGeneration
    if "qwen3" in lower:
        return Qwen3VLForConditionalGeneration
    if "qwen2.5" in lower:
        return Qwen2_5_VLForConditionalGeneration
    return Qwen2VLForConditionalGeneration


def load_model(model_path: Path, adapter_path: Optional[Path], attn_implementation: str, device: str):
    model_cls = select_model_class(model_path)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = model_cls.from_pretrained(
        str(model_path),
        attn_implementation=attn_implementation,
        dtype=dtype,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return model


def resolve_image_path(image_field: Any, dataset_root: Path) -> Path:
    if not isinstance(image_field, str):
        raise ValueError("Only single-image samples are supported")
    image_path = Path(image_field)
    if image_path.is_absolute():
        return image_path
    return (dataset_root / image_path).resolve()


def build_user_message(prompt: str, image_path: Path) -> List[Dict[str, Any]]:
    parts = prompt.split("<image>")
    content: List[Dict[str, str]] = []
    for idx, part in enumerate(parts):
        if idx > 0:
            content.append({"type": "image", "image": str(image_path)})
        text = part.strip()
        if text:
            content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    candidates: List[str] = []
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.append(cleaned)
    for match in re.finditer(r"\{.*?\}", cleaned, flags=re.S):
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def normalize_boxes_labels(text: str) -> Tuple[List[List[int]], List[str], List[float], bool]:
    obj = extract_json_object(text)
    if obj is None:
        return [], [], [], False

    bboxes = obj.get("bboxes_2d")
    if bboxes is None and obj.get("bbox_2d") is not None:
        bboxes = [obj["bbox_2d"]]
    labels = obj.get("labels")
    if labels is None and obj.get("label") is not None:
        labels = [obj["label"]]
    scores = obj.get("scores")
    if scores is None and obj.get("score") is not None:
        scores = [obj["score"]]

    if not isinstance(bboxes, list):
        bboxes = []
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list):
        labels = []
    if not isinstance(scores, list):
        scores = []

    norm_boxes: List[List[int]] = []
    for bbox in bboxes:
        if not isinstance(bbox, Sequence) or len(bbox) != 4:
            continue
        try:
            norm_boxes.append([int(round(float(x))) for x in bbox])
        except Exception:
            continue

    if len(labels) == 1 and len(norm_boxes) > 1:
        labels = labels * len(norm_boxes)
    labels = [str(label) for label in labels[: len(norm_boxes)]]
    norm_boxes = norm_boxes[: len(labels)]

    norm_scores: List[float] = []
    for score in scores[: len(norm_boxes)]:
        try:
            value = float(score)
        except Exception:
            value = 0.0
        norm_scores.append(max(0.0, min(1.0, value)))
    if len(norm_scores) == 1 and len(norm_boxes) > 1:
        norm_scores = norm_scores * len(norm_boxes)
    if len(norm_scores) < len(norm_boxes):
        norm_scores.extend([1.0] * (len(norm_boxes) - len(norm_scores)))
    norm_scores = norm_scores[: len(norm_boxes)]

    return norm_boxes, labels, norm_scores, True


def clip_boxes_to_image(
    boxes: List[List[int]], labels: List[str], scores: List[float], image_size: Tuple[int, int]
) -> Tuple[List[List[int]], List[str], List[float], int, int]:
    width, height = image_size
    clipped_boxes: List[List[int]] = []
    clipped_labels: List[str] = []
    clipped_scores: List[float] = []
    clipped_count = 0
    skipped_count = 0

    for bbox, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = bbox
        orig = [x1, y1, x2, y2]

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        if x1 == x2 or y1 == y2:
            skipped_count += 1
            continue

        if orig != [x1, y1, x2, y2]:
            clipped_count += 1

        clipped_boxes.append([x1, y1, x2, y2])
        clipped_labels.append(label)
        clipped_scores.append(score)

    return clipped_boxes, clipped_labels, clipped_scores, clipped_count, skipped_count


def generate_prediction(
    model,
    processor,
    image_path: Path,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> Tuple[str, bool]:
    messages = build_user_message(prompt, image_path)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = generated_ids[:, prompt_len:]
    decoded = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    reached_token_limit = int(new_tokens.shape[1]) >= int(max_new_tokens)
    return decoded, reached_token_limit


def get_font(size: int = 20) -> ImageFont.ImageFont:
    for font_path in FONT_CANDIDATES:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_boxes(
    image: Image.Image,
    boxes: List[List[int]],
    labels: List[str],
    scores: List[float],
    prefix: str,
    dashed: bool = False,
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = get_font(20)
    for bbox, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = bbox
        color = COLOR_MAP.get(label, "#ff7f0e")
        width = 3 if not dashed else 2
        if dashed:
            step = 10
            for x in range(x1, x2, step * 2):
                draw.line((x, y1, min(x + step, x2), y1), fill=color, width=width)
                draw.line((x, y2, min(x + step, x2), y2), fill=color, width=width)
            for y in range(y1, y2, step * 2):
                draw.line((x1, y, x1, min(y + step, y2)), fill=color, width=width)
                draw.line((x2, y, x2, min(y + step, y2)), fill=color, width=width)
        else:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=width)

        caption = f"{prefix}:{label} {score:.2f}" if prefix == "Pred" else f"{prefix}:{label}"
        if hasattr(draw, "textbbox"):
            tx1, ty1, tx2, ty2 = draw.textbbox((x1, max(0, y1 - 24)), caption, font=font)
            draw.rectangle((tx1 - 2, ty1 - 2, tx2 + 2, ty2 + 2), fill=color)
            draw.text((tx1, ty1), caption, fill="white", font=font)
        else:
            draw.text((x1, max(0, y1 - 18)), caption, fill=color, font=font)
    return canvas


def make_title_strip(width: int, lines: List[str]) -> Image.Image:
    font = get_font(20)
    strip_height = max(90, 12 + 26 * len(lines))
    strip = Image.new("RGB", (width, strip_height), color=(20, 20, 20))
    draw = ImageDraw.Draw(strip)
    y = 8
    for line in lines:
        draw.text((12, y), line, fill="white", font=font)
        y += 26
    return strip


def parse_ground_truth(record: Optional[Dict[str, Any]]) -> Tuple[List[List[int]], List[str], List[float]]:
    if record is None:
        return [], [], []
    answer = record["conversations"][1]["value"]
    boxes, labels, scores, ok = normalize_boxes_labels(answer)
    if not ok:
        return [], [], []
    return boxes, labels, scores


def main() -> None:
    args = parse_args()

    if args.image is None and args.dataset_jsonl is None:
        raise ValueError("Either --image or --dataset_jsonl must be provided")

    if args.image is not None and args.prompt is None and args.dataset_jsonl is None:
        raise ValueError("Single-image mode requires --prompt unless --dataset_jsonl is also provided")

    record = None
    if args.dataset_jsonl is not None:
        dataset_jsonl = args.dataset_jsonl.resolve()
        dataset_root = (args.dataset_root or dataset_jsonl.parent).resolve()
        records = load_records(dataset_jsonl)
        if args.index < 0 or args.index >= len(records):
            raise IndexError(f"index {args.index} out of range, dataset has {len(records)} samples")
        record = records[args.index]
        image_path = resolve_image_path(record["image"], dataset_root)
        prompt = record["conversations"][0]["value"]
    else:
        image_path = args.image.resolve()
        prompt = args.prompt

    model_path = args.model_path.resolve()
    adapter_path = args.adapter_path.resolve() if args.adapter_path else None
    output_image = args.output_image.resolve()
    output_image.parent.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(str(model_path))
    model = load_model(model_path, adapter_path, args.attn_implementation, args.device)

    raw_text, reached_token_limit = generate_prediction(
        model=model,
        processor=processor,
        image_path=image_path,
        prompt=prompt,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    pred_boxes, pred_labels, pred_scores, parse_ok = normalize_boxes_labels(raw_text)
    gt_boxes, gt_labels, gt_scores = parse_ground_truth(record)

    image = Image.open(image_path).convert("RGB")
    pred_boxes, pred_labels, pred_scores, clipped_pred, skipped_pred = clip_boxes_to_image(
        pred_boxes, pred_labels, pred_scores, image.size
    )
    gt_boxes, gt_labels, gt_scores, clipped_gt, skipped_gt = clip_boxes_to_image(
        gt_boxes, gt_labels, gt_scores, image.size
    )

    if gt_boxes and not args.hide_ground_truth:
        image = draw_boxes(image, gt_boxes, gt_labels, gt_scores, prefix="GT", dashed=True)
    image = draw_boxes(image, pred_boxes, pred_labels, pred_scores, prefix="Pred", dashed=False)

    adapter_text = str(adapter_path) if adapter_path else "None (base model)"
    title = make_title_strip(
        width=image.width,
        lines=[
            f"Image: {image_path.name}",
            f"Adapter: {adapter_text}",
            f"Parsed: {parse_ok} | Pred boxes: {len(pred_boxes)} | GT boxes: {len(gt_boxes)}",
            f"Pred clipped/skipped: {clipped_pred}/{skipped_pred} | GT clipped/skipped: {clipped_gt}/{skipped_gt}",
        ],
    )
    canvas = Image.new("RGB", (image.width, image.height + title.height), color=(255, 255, 255))
    canvas.paste(title, (0, 0))
    canvas.paste(image, (0, title.height))
    canvas.save(output_image)

    response_path = output_image.with_suffix(".response.txt")
    response_path.write_text(raw_text + "\n", encoding="utf-8")

    print(f"Saved visualization to: {output_image}")
    print(f"Saved raw response to: {response_path}")
    if clipped_pred or skipped_pred:
        print(
            f"WARN: prediction boxes were clipped={clipped_pred}, skipped={skipped_pred} because they were outside the image bounds {image.size}."
        )
    if not parse_ok:
        print("WARN: model output was not parsed as JSON; the raw response file contains the original text.")
    if reached_token_limit:
        print(
            f"WARN: generation reached max_new_tokens={args.max_new_tokens}; if the JSON looks cut off, rerun with a larger value such as --max_new_tokens 2048."
        )


if __name__ == "__main__":
    main()
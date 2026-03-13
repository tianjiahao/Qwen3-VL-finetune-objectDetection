#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from peft import PeftModel
from transformers import (
    AutoProcessor,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, type=Path, help="Base model path")
    ap.add_argument(
        "--adapter_path",
        type=Path,
        default=None,
        help="Optional LoRA adapter/checkpoint path produced by fine-tuning",
    )
    ap.add_argument("--dataset_jsonl", required=True, type=Path, help="Evaluation JSONL")
    ap.add_argument(
        "--dataset_root",
        type=Path,
        default=None,
        help="Root directory used to resolve relative image paths; defaults to dataset_jsonl parent",
    )
    ap.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Where to write the evaluation report JSON",
    )
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only the first N samples")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--iou_threshold", type=float, default=0.5)
    ap.add_argument(
        "--iou_thresholds",
        type=str,
        default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
        help="Comma-separated IoU thresholds for COCO-like summary metrics.",
    )
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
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


def build_user_message(prompt: str, image_path: str) -> List[Dict[str, Any]]:
    parts = prompt.split("<image>")
    content: List[Dict[str, str]] = []
    for idx, part in enumerate(parts):
        if idx > 0:
            content.append({"type": "image", "image": image_path})
        text = part.strip()
        if text:
            content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def resolve_image_path(image_field: Any, dataset_root: Path) -> str:
    if not isinstance(image_field, str):
        raise ValueError("Only single-image records are supported in this script")
    image_path = Path(image_field)
    if image_path.is_absolute():
        return str(image_path)
    return str((dataset_root / image_path).resolve())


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


def normalize_prediction(text: str) -> Tuple[List[List[int]], List[str], List[float], bool]:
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

    norm_labels = [str(label) for label in labels[: len(norm_boxes)]]
    norm_boxes = norm_boxes[: len(norm_labels)]

    if len(norm_labels) == 1 and len(norm_boxes) > 1:
        norm_labels = norm_labels * len(norm_boxes)
    norm_labels = norm_labels[: len(norm_boxes)]
    norm_boxes = norm_boxes[: len(norm_labels)]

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

    return norm_boxes, norm_labels, norm_scores, True


def normalize_ground_truth(text: str) -> Tuple[List[List[int]], List[str]]:
    boxes, labels, _, ok = normalize_prediction(text)
    if not ok:
        raise ValueError(f"Failed to parse ground truth JSON: {text[:200]}")
    return boxes, labels


def box_iou(box1: Sequence[int], box2: Sequence[int]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def match_detections(
    gt_boxes: List[List[int]],
    gt_labels: List[str],
    pred_boxes: List[List[int]],
    pred_labels: List[str],
    iou_threshold: float,
) -> Tuple[Counter, Dict[str, int]]:
    counts: Counter = Counter()
    per_class_tp: Dict[str, int] = defaultdict(int)

    classes = sorted(set(gt_labels) | set(pred_labels))
    for cls in classes:
        gt_indices = [i for i, label in enumerate(gt_labels) if label == cls]
        pred_indices = [i for i, label in enumerate(pred_labels) if label == cls]

        pairs: List[Tuple[float, int, int]] = []
        for gi in gt_indices:
            for pi in pred_indices:
                iou = box_iou(gt_boxes[gi], pred_boxes[pi])
                if iou >= iou_threshold:
                    pairs.append((iou, gi, pi))
        pairs.sort(reverse=True)

        matched_gt = set()
        matched_pred = set()
        for _, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)
            counts["tp"] += 1
            per_class_tp[cls] += 1

        counts["fp"] += len(pred_indices) - len(matched_pred)
        counts["fn"] += len(gt_indices) - len(matched_gt)

    return counts, per_class_tp


def parse_iou_thresholds(spec: str) -> List[float]:
    return [float(part.strip()) for part in spec.split(",") if part.strip()]


def coco_like_summary(metrics_by_iou: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    def get_metric(threshold: float, name: str) -> float:
        return metrics_by_iou[f"{threshold:.2f}"][name]

    thresholds = sorted(float(key) for key in metrics_by_iou.keys())
    precisions = [metrics_by_iou[f"{thr:.2f}"]["precision"] for thr in thresholds]
    recalls = [metrics_by_iou[f"{thr:.2f}"]["recall"] for thr in thresholds]
    f1s = [metrics_by_iou[f"{thr:.2f}"]["f1"] for thr in thresholds]
    return {
        "AP50_like": get_metric(0.50, "precision") if 0.50 in thresholds else 0.0,
        "AP75_like": get_metric(0.75, "precision") if 0.75 in thresholds else 0.0,
        "mAP50_95_like": sum(precisions) / len(precisions) if precisions else 0.0,
        "AR50_like": get_metric(0.50, "recall") if 0.50 in thresholds else 0.0,
        "mAR50_95_like": sum(recalls) / len(recalls) if recalls else 0.0,
        "mF1_50_95_like": sum(f1s) / len(f1s) if f1s else 0.0,
        "note": "These are COCO-like approximations computed from fixed-threshold matching, not full COCO PR-curve AP.",
    }


def summarize_per_class_at_threshold(
    gt_boxes: List[List[int]],
    gt_labels: List[str],
    pred_boxes: List[List[int]],
    pred_labels: List[str],
    threshold: float,
) -> Dict[str, Dict[str, float]]:
    classes = sorted(set(gt_labels) | set(pred_labels))
    counts_by_class: Dict[str, Dict[str, int]] = {}
    for cls in classes:
        gt_indices = [i for i, label in enumerate(gt_labels) if label == cls]
        pred_indices = [i for i, label in enumerate(pred_labels) if label == cls]

        pairs: List[Tuple[float, int, int]] = []
        for gi in gt_indices:
            for pi in pred_indices:
                iou = box_iou(gt_boxes[gi], pred_boxes[pi])
                if iou >= threshold:
                    pairs.append((iou, gi, pi))
        pairs.sort(reverse=True)

        matched_gt = set()
        matched_pred = set()
        for _, gi, pi in pairs:
            if gi in matched_gt or pi in matched_pred:
                continue
            matched_gt.add(gi)
            matched_pred.add(pi)

        tp = len(matched_gt)
        fp = len(pred_indices) - len(matched_pred)
        fn = len(gt_indices) - len(matched_gt)
        counts_by_class[cls] = {"tp": tp, "fp": fp, "fn": fn}

    return counts_by_class


def build_per_class_coco_like(
    per_class_metrics_by_iou: Dict[str, Dict[str, Dict[str, float]]],
    gt_by_class: Counter,
    pred_by_class: Counter,
) -> Dict[str, Dict[str, float]]:
    summaries: Dict[str, Dict[str, float]] = {}
    classes = sorted(set(gt_by_class) | set(pred_by_class) | set(per_class_metrics_by_iou))
    for cls in classes:
        metrics_by_iou = per_class_metrics_by_iou.get(cls, {})
        coco_like = coco_like_summary(metrics_by_iou) if metrics_by_iou else coco_like_summary({})
        coco_like.update(
            {
                "gt_instances": int(gt_by_class[cls]),
                "pred_instances": int(pred_by_class[cls]),
            }
        )
        summaries[cls] = coco_like
    return summaries


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def summarize_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def generate_prediction(
    model,
    processor,
    record: Dict[str, Any],
    dataset_root: Path,
    device: str,
    max_new_tokens: int,
) -> str:
    prompt = record["conversations"][0]["value"]
    image_path = resolve_image_path(record["image"], dataset_root)
    messages = build_user_message(prompt, image_path)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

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
    return processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def main() -> None:
    args = parse_args()

    dataset_jsonl = args.dataset_jsonl.resolve()
    dataset_root = (args.dataset_root or dataset_jsonl.parent).resolve()
    model_path = args.model_path.resolve()
    adapter_path = args.adapter_path.resolve() if args.adapter_path else None

    records = load_records(dataset_jsonl)
    if args.limit > 0:
        records = records[: args.limit]
    iou_thresholds = parse_iou_thresholds(args.iou_thresholds)

    processor = AutoProcessor.from_pretrained(str(model_path))
    model = load_model(model_path, adapter_path, args.attn_implementation, args.device)

    report_name = "finetuned" if adapter_path else "base"
    output_json = args.output_json
    if output_json is None:
        output_json = dataset_jsonl.parent / f"eval_{report_name}.json"
    output_json = output_json.resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)

    total_counts = Counter()
    threshold_counts: Dict[float, Counter] = {thr: Counter() for thr in iou_thresholds}
    threshold_class_counts: Dict[float, Dict[str, Counter]] = {
        thr: defaultdict(Counter) for thr in iou_thresholds
    }
    gt_by_class: Counter = Counter()
    pred_by_class: Counter = Counter()
    tp_by_class: Counter = Counter()
    parse_failures = 0
    sample_results: List[Dict[str, Any]] = []

    print(f"Evaluating {len(records)} samples")
    print(f"model_path={model_path}")
    print(f"adapter_path={adapter_path}")
    print(f"dataset_jsonl={dataset_jsonl}")

    for idx, record in enumerate(records, start=1):
        gt_boxes, gt_labels = normalize_ground_truth(record["conversations"][1]["value"])
        gt_by_class.update(gt_labels)

        raw_text = generate_prediction(
            model=model,
            processor=processor,
            record=record,
            dataset_root=dataset_root,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        pred_boxes, pred_labels, pred_scores, parse_ok = normalize_prediction(raw_text)
        if not parse_ok:
            parse_failures += 1
        pred_by_class.update(pred_labels)

        sample_counts, matched_by_class = match_detections(
            gt_boxes=gt_boxes,
            gt_labels=gt_labels,
            pred_boxes=pred_boxes,
            pred_labels=pred_labels,
            iou_threshold=args.iou_threshold,
        )
        total_counts.update(sample_counts)
        tp_by_class.update(matched_by_class)

        for threshold in iou_thresholds:
            threshold_sample_counts, _ = match_detections(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                iou_threshold=threshold,
            )
            threshold_counts[threshold].update(threshold_sample_counts)
            class_counts = summarize_per_class_at_threshold(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                threshold=threshold,
            )
            for cls, counts in class_counts.items():
                threshold_class_counts[threshold][cls].update(counts)

        sample_results.append(
            {
                "index": idx,
                "image": record["image"],
                "ground_truth": {"bboxes_2d": gt_boxes, "labels": gt_labels},
                "prediction": {"bboxes_2d": pred_boxes, "labels": pred_labels, "scores": pred_scores},
                "raw_response": raw_text,
                "parse_ok": parse_ok,
                "tp": sample_counts["tp"],
                "fp": sample_counts["fp"],
                "fn": sample_counts["fn"],
            }
        )

        if idx == 1 or idx % 5 == 0 or idx == len(records):
            print(
                f"[{idx}/{len(records)}] tp={total_counts['tp']} fp={total_counts['fp']} fn={total_counts['fn']} parse_failures={parse_failures}"
            )

    overall = summarize_counts(
        tp=total_counts["tp"],
        fp=total_counts["fp"],
        fn=total_counts["fn"],
    )

    classes = sorted(set(gt_by_class) | set(pred_by_class))
    per_class: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        tp = int(tp_by_class[cls])
        gt_count = int(gt_by_class[cls])
        pred_count = int(pred_by_class[cls])
        fp = pred_count - tp
        fn = gt_count - tp
        summary = summarize_counts(tp=tp, fp=fp, fn=fn)
        summary.update({"gt_instances": gt_count, "pred_instances": pred_count})
        per_class[cls] = summary

    metrics_by_iou: Dict[str, Dict[str, float]] = {}
    for threshold in iou_thresholds:
        counts = threshold_counts[threshold]
        metrics_by_iou[f"{threshold:.2f}"] = summarize_counts(
            tp=counts["tp"],
            fp=counts["fp"],
            fn=counts["fn"],
        )

    coco_like = coco_like_summary(metrics_by_iou)
    per_class_metrics_by_iou: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    for threshold in iou_thresholds:
        for cls in classes:
            counts = threshold_class_counts[threshold].get(cls, Counter())
            summary = summarize_counts(
                tp=counts.get("tp", 0),
                fp=counts.get("fp", 0),
                fn=counts.get("fn", 0),
            )
            summary.update(
                {
                    "gt_instances": int(gt_by_class[cls]),
                    "pred_instances": int(pred_by_class[cls]),
                }
            )
            per_class_metrics_by_iou[cls][f"{threshold:.2f}"] = summary
    per_class_coco_like = build_per_class_coco_like(per_class_metrics_by_iou, gt_by_class, pred_by_class)

    report = {
        "model_path": str(model_path),
        "adapter_path": str(adapter_path) if adapter_path else None,
        "dataset_jsonl": str(dataset_jsonl),
        "dataset_root": str(dataset_root),
        "samples": len(records),
        "parse_failures": parse_failures,
        "iou_threshold": args.iou_threshold,
        "overall": overall,
        "metrics_by_iou": metrics_by_iou,
        "coco_like": coco_like,
        "per_class": per_class,
        "per_class_metrics_by_iou": per_class_metrics_by_iou,
        "per_class_coco_like": per_class_coco_like,
        "sample_results": sample_results,
    }

    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Overall ===")
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    print("=== COCO-like ===")
    print(json.dumps(coco_like, ensure_ascii=False, indent=2))
    print("=== Per Class COCO-like ===")
    print(json.dumps(per_class_coco_like, ensure_ascii=False, indent=2))
    print("=== Per Class ===")
    print(json.dumps(per_class, ensure_ascii=False, indent=2))
    print(f"Saved report to: {output_json}")


if __name__ == "__main__":
    main()
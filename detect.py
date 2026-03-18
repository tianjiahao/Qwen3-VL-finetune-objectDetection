import argparse
import json
import os
import re
from collections import defaultdict
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]
DEFAULT_LATIN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LABEL_ASCII_FALLBACK = {
    "漏水": "Leak",
    "水蒸气泄漏": "SteamLeak",
    "冒火星": "Spark",
}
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
    parser = argparse.ArgumentParser(description="Qwen3-VL 目标检测推理与评测")
    parser.add_argument(
        "--cuda_visible_devices",
        type=str,
        default="1",
        help="默认使用的GPU编号；如环境变量已设置则以环境变量为准",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/data/Qwen3-VL/weight/Qwen3-VL-4B-Instruct",
        help="底座模型路径",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default="/data/Qwen3-VL/output/qwen3vl_detection_lora/final_lora",
        help="LoRA 权重路径（例如 /data/Qwen3-VL/output/.../final_lora），为空则不加载",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="单张图片路径",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="/data/Qwen3-VL/dataset/val_images",
        help="图片文件夹路径（将遍历全部图片）",
    )
    parser.add_argument(
        "--ann_file",
        type=str,
        default="/data/Qwen3-VL/dataset/paomaodilou_val.jsonl",
        help="标注 JSON/JSONL 文件，用于批量推理样本列表和指标评测",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
   
        default="/data/Qwen3-VL/dataset",
        help="数据根目录，用于拼接标注中的相对图像路径",
    )
    parser.add_argument(
        "--coord_mode",
        type=str,
        default="normalized",
        choices=["pixel", "normalized"],
        help="模型输出坐标模式；若训练采用 normalized，这里也应设置为 normalized",
    )
    parser.add_argument(
        "--coord_bins",
        type=int,
        default=1000,
        help="normalized 模式下坐标量化范围 [0, coord_bins]",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "请检测图中的泄漏/异常现象目标：漏水、水蒸气泄漏、冒火星。"
            "输出所有目标的bbox（0到1000的归一化坐标）及每个目标的置信度（0到1）。"
            "请仅输出JSON，格式为："
            "{\"bboxes_2d\": [[x1,y1,x2,y2], ...], \"labels\": [\"漏水\", ...], \"scores\": [0.93, ...]}"
        ),
        help="检测提示词",
    )
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true", help="是否采样生成")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    parser.add_argument("--save_vis_dir", type=str, default="/data/Qwen3-VL/output/detect_vis_eval", help="可视化输出目录")
    parser.add_argument(
        "--save_pred_jsonl",
        type=str,
        default="/data/Qwen3-VL/output/pred_eval.jsonl",
        help="预测结果保存路径（jsonl）",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="限制推理样本数，0 表示全部",
    ) 
    parser.add_argument(
        "--metrics_iou_thresholds",
        type=str,
        default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
        help="指标 IoU 阈值列表，逗号分隔",
    )
    parser.add_argument(
        "--font_path",
        type=str,
        default="",
        help="可视化字体路径；如为空会自动尝试中文字体，否则回退为英文字体",
    )
    parser.add_argument("--score_thr", type=float, default=0.20, help="后处理分数阈值")
    parser.add_argument("--nms_iou_thr", type=float, default=0.50, help="按类NMS阈值")
    parser.add_argument("--max_det", type=int, default=100, help="每张图保留的最大检测数")
    parser.add_argument(
        "--clip_boxes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否将预测框裁剪到图像边界内",
    )
    return parser.parse_args()


def load_model_and_processor(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    if args.lora_path:
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()
    return model, processor


def normalize_label(label: Any) -> str:
    key = re.sub(r"\s+", "", str(label).strip())
    return CANONICAL_LABEL_ALIASES.get(key, key or "unknown")


def contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def resolve_font(font_path: str, font_size: int) -> Tuple[ImageFont.FreeTypeFont, bool, str]:
    candidates = []
    if font_path:
        candidates.append(font_path)
    candidates.extend(CJK_FONT_CANDIDATES)
    candidates.append(DEFAULT_LATIN_FONT)

    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            try:
                font = ImageFont.truetype(candidate, font_size)
                is_cjk_font = candidate in CJK_FONT_CANDIDATES or "CJK" in os.path.basename(candidate) or "wqy" in candidate.lower()
                return font, is_cjk_font, candidate
            except OSError:
                continue

    return ImageFont.load_default(), False, "default"


def make_vis_label(label: str, score: float, has_cjk_font: bool) -> str:
    if contains_cjk(label) and not has_cjk_font:
        label = LABEL_ASCII_FALLBACK.get(label, label.encode("ascii", errors="ignore").decode("ascii") or "Object")
    return f"{label}:{score:.2f}"


def get_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def is_image_file(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in IMAGE_EXTS


def list_images_in_dir(image_dir: str) -> List[str]:
    files = []
    for p in glob(os.path.join(image_dir, "**", "*"), recursive=True):
        if os.path.isfile(p) and is_image_file(p):
            files.append(p)
    files.sort()
    return files


def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    first = cleaned.find("{")
    if first < 0:
        return None

    depth = 0
    start = -1
    for i, ch in enumerate(cleaned[first:], start=first):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = cleaned[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


def normalize_detection_json(obj: Optional[Dict[str, Any]]) -> Dict[str, List[Any]]:
    if not isinstance(obj, dict):
        return {"bboxes_2d": [], "labels": [], "scores": []}

    boxes = obj.get("bboxes_2d", [])
    labels = obj.get("labels", [])
    scores = obj.get("scores", [])

    if not isinstance(boxes, list):
        boxes = []
    if not isinstance(labels, list):
        labels = []
    if not isinstance(scores, list):
        scores = []

    norm_boxes = []
    for b in boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in b]
            norm_boxes.append([x1, y1, x2, y2])
        except (TypeError, ValueError):
            continue

    n = len(norm_boxes)
    norm_labels = []
    for i in range(n):
        if i < len(labels):
            norm_labels.append(normalize_label(labels[i]))
        else:
            norm_labels.append("unknown")

    norm_scores = []
    for i in range(n):
        if i < len(scores):
            try:
                norm_scores.append(float(scores[i]))
            except (TypeError, ValueError):
                norm_scores.append(1.0)
        else:
            norm_scores.append(1.0)

    return {
        "bboxes_2d": norm_boxes,
        "labels": norm_labels,
        "scores": norm_scores,
    }


def denormalize_box(box: List[float], width: int, height: int, coord_bins: int) -> List[float]:
    x1, y1, x2, y2 = box
    width = max(width, 1)
    height = max(height, 1)
    return [
        float(x1) / coord_bins * width,
        float(y1) / coord_bins * height,
        float(x2) / coord_bins * width,
        float(y2) / coord_bins * height,
    ]


def sanitize_and_clip_box(box: List[float], width: int, height: int, clip_boxes: bool) -> Optional[List[float]]:
    x1, y1, x2, y2 = box
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    if clip_boxes:
        x1 = max(0.0, min(x1, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        x2 = max(0.0, min(x2, width - 1.0))
        y2 = max(0.0, min(y2, height - 1.0))

    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def nms_indices(boxes: List[List[float]], scores: List[float], iou_thr: float) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    keep = []

    while order:
        i = order.pop(0)
        keep.append(i)
        remain = []
        for j in order:
            if iou_xyxy(boxes[i], boxes[j]) <= iou_thr:
                remain.append(j)
        order = remain

    return keep


def postprocess_detections(
    det: Dict[str, List[Any]],
    image_path: str,
    score_thr: float,
    nms_iou_thr: float,
    max_det: int,
    clip_boxes: bool,
    coord_mode: str,
    coord_bins: int,
) -> Dict[str, List[Any]]:
    with Image.open(image_path) as im:
        width, height = im.size

    items = []
    for box, label, score in zip(det["bboxes_2d"], det["labels"], det["scores"]):
        if score < score_thr:
            continue
        if coord_mode == "normalized":
            box = denormalize_box(box, width=width, height=height, coord_bins=coord_bins)
        box2 = sanitize_and_clip_box(box, width=width, height=height, clip_boxes=clip_boxes)
        if box2 is None:
            continue
        items.append((box2, str(label), float(score)))

    by_label: Dict[str, List[Tuple[List[float], float]]] = defaultdict(list)
    for box, label, score in items:
        by_label[label].append((box, score))

    merged = []
    for label, arr in by_label.items():
        boxes = [x[0] for x in arr]
        scores = [x[1] for x in arr]
        keep = nms_indices(boxes=boxes, scores=scores, iou_thr=nms_iou_thr)
        for k in keep:
            merged.append((boxes[k], label, scores[k]))

    merged.sort(key=lambda x: x[2], reverse=True)
    if max_det > 0:
        merged = merged[:max_det]

    return {
        "bboxes_2d": [x[0] for x in merged],
        "labels": [x[1] for x in merged],
        "scores": [x[2] for x in merged],
    }


def infer_single_image(
    model,
    processor,
    image_path: str,
    prompt: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> Tuple[Dict[str, List[Any]], str]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    if hasattr(model, "device"):
        inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
        )

    in_len = inputs.input_ids.shape[1]
    out_ids = generated_ids[:, in_len:]
    output_text = processor.batch_decode(
        out_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    parsed = normalize_detection_json(extract_json_from_text(output_text))
    return parsed, output_text


def draw_detections(
    image_path: str,
    det: Dict[str, List[Any]],
    save_path: str,
    font_path: str = "",
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font, has_cjk_font, resolved_font_path = resolve_font(font_path=font_path, font_size=22)

    for box, label, score in zip(det["bboxes_2d"], det["labels"], det["scores"]):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        text = make_vis_label(label=label, score=score, has_cjk_font=has_cjk_font)
        text_w, text_h = get_text_size(draw, text, font)
        text_x = max(0, int(x1) + 2)
        text_y = max(0, int(y1) - text_h - 6)
        bg_box = [text_x - 2, text_y - 2, text_x + text_w + 4, text_y + text_h + 2]
        draw.rectangle(bg_box, fill="red")
        draw.text((text_x, text_y), text, fill="white", font=font)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image.save(save_path)
    if contains_cjk("".join(det["labels"])) and not has_cjk_font:
        print(f"可视化未检测到中文字体，已自动使用英文标签回退。当前字体: {resolved_font_path}")


def iou_xyxy(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_ap_from_pr(recalls: List[float], precisions: List[float]) -> float:
    if not recalls:
        return 0.0

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def coco_like_metrics(
    predictions: Dict[str, Dict[str, List[Any]]],
    gts: Dict[str, Dict[str, List[Any]]],
    iou_thresholds: List[float],
) -> Dict[str, Any]:
    cls_set = set()
    for v in gts.values():
        cls_set.update(v["labels"])
    for v in predictions.values():
        cls_set.update(v["labels"])

    classes = sorted(cls_set)
    if not classes:
        return {
            "num_images": len(gts),
            "num_classes": 0,
            "mAP@50": 0.0,
            "mAP@50:95": 0.0,
            "AP_per_class@50": {},
        }

    ap_per_iou = defaultdict(dict)

    for iou_th in iou_thresholds:
        for cls in classes:
            pred_records = []
            npos = 0

            gt_by_image = {}
            for img_key, gt in gts.items():
                cls_gt_boxes = [
                    box
                    for box, label in zip(gt["bboxes_2d"], gt["labels"])
                    if label == cls
                ]
                gt_by_image[img_key] = {
                    "boxes": cls_gt_boxes,
                    "matched": [False] * len(cls_gt_boxes),
                }
                npos += len(cls_gt_boxes)

            for img_key, pred in predictions.items():
                for box, label, score in zip(pred["bboxes_2d"], pred["labels"], pred["scores"]):
                    if label != cls:
                        continue
                    pred_records.append((img_key, float(score), box))

            pred_records.sort(key=lambda x: x[1], reverse=True)

            tp = []
            fp = []
            for img_key, _score, pbox in pred_records:
                if img_key not in gt_by_image:
                    tp.append(0.0)
                    fp.append(1.0)
                    continue

                gt_item = gt_by_image[img_key]
                gt_boxes = gt_item["boxes"]
                matched = gt_item["matched"]

                best_iou = 0.0
                best_idx = -1
                for idx, gt_box in enumerate(gt_boxes):
                    if matched[idx]:
                        continue
                    val = iou_xyxy(pbox, gt_box)
                    if val > best_iou:
                        best_iou = val
                        best_idx = idx

                if best_iou >= iou_th and best_idx >= 0:
                    matched[best_idx] = True
                    tp.append(1.0)
                    fp.append(0.0)
                else:
                    tp.append(0.0)
                    fp.append(1.0)

            if npos == 0:
                ap = 0.0
            else:
                cum_tp = []
                cum_fp = []
                s_tp = 0.0
                s_fp = 0.0
                for t, f in zip(tp, fp):
                    s_tp += t
                    s_fp += f
                    cum_tp.append(s_tp)
                    cum_fp.append(s_fp)

                recalls = [x / npos for x in cum_tp]
                precisions = [
                    (cum_tp[i] / max(cum_tp[i] + cum_fp[i], 1e-12))
                    for i in range(len(cum_tp))
                ]
                ap = compute_ap_from_pr(recalls, precisions)

            ap_per_iou[iou_th][cls] = ap

    ap50 = ap_per_iou.get(0.5, {})
    map50 = sum(ap50.values()) / max(len(ap50), 1)

    all_aps = []
    for iou_th in iou_thresholds:
        all_aps.extend(list(ap_per_iou[iou_th].values()))
    map5095 = sum(all_aps) / max(len(all_aps), 1)

    return {
        "num_images": len(gts),
        "num_classes": len(classes),
        "mAP@50": map50,
        "mAP@50:95": map5095,
        "AP_per_class@50": ap50,
    }


def read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    if path.endswith(".jsonl"):
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        if isinstance(data, list):
            return data
        return [data]


def resolve_image_path(img_field: Any, dataset_dir: str) -> str:
    if isinstance(img_field, list):
        if not img_field:
            return ""
        img_field = img_field[0]

    p = str(img_field)
    if os.path.isabs(p):
        return p
    return os.path.join(dataset_dir, p)


def parse_gt_from_record(record: Dict[str, Any]) -> Dict[str, List[Any]]:
    conversations = record.get("conversations", [])
    gt_text = ""

    for turn in conversations:
        role = turn.get("from", "")
        if role in ("gpt", "assistant"):
            gt_text = str(turn.get("value", ""))
            break

    gt_obj = extract_json_from_text(gt_text)
    return normalize_detection_json(gt_obj)


def maybe_save_predictions(path: str, rows: List[Dict[str, Any]]) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()

    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"model_path 不存在: {args.model_path}")
    if args.lora_path and not os.path.exists(args.lora_path):
        raise FileNotFoundError(f"lora_path 不存在: {args.lora_path}")

    iou_thresholds = [float(x.strip()) for x in args.metrics_iou_thresholds.split(",") if x.strip()]

    model, processor = load_model_and_processor(args)

    image_list: List[str] = []
    gt_map: Dict[str, Dict[str, List[Any]]] = {}

    if args.image:
        image_list = [args.image]
    elif args.image_dir:
        image_list = list_images_in_dir(args.image_dir)
    elif args.ann_file:
        records = read_json_or_jsonl(args.ann_file)
        for r in records:
            p = resolve_image_path(r.get("image", ""), args.dataset_dir)
            if p:
                image_list.append(p)
                gt_map[p] = parse_gt_from_record(r)
    else:
        raise ValueError("必须至少提供 --image / --image_dir / --ann_file 之一")

    if args.ann_file and not gt_map:
        records = read_json_or_jsonl(args.ann_file)
        gt_map = {}
        for r in records:
            p = resolve_image_path(r.get("image", ""), args.dataset_dir)
            if p:
                gt_map[p] = parse_gt_from_record(r)

    if args.max_samples > 0:
        image_list = image_list[: args.max_samples]

    image_list = [p for p in image_list if os.path.exists(p)]
    if not image_list:
        raise ValueError("没有可用图片，请检查输入路径")

    if args.save_vis_dir:
        os.makedirs(args.save_vis_dir, exist_ok=True)

    predictions: Dict[str, Dict[str, List[Any]]] = {}
    pred_rows: List[Dict[str, Any]] = []

    for idx, img_path in enumerate(image_list, start=1):
        det, raw_text = infer_single_image(
            model=model,
            processor=processor,
            image_path=img_path,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        det = postprocess_detections(
            det=det,
            image_path=img_path,
            score_thr=args.score_thr,
            nms_iou_thr=args.nms_iou_thr,
            max_det=args.max_det,
            clip_boxes=args.clip_boxes,
            coord_mode=args.coord_mode,
            coord_bins=args.coord_bins,
        )
        predictions[img_path] = det

        pred_rows.append(
            {
                "image": img_path,
                "prediction": det,
                "raw_text": raw_text,
            }
        )

        print(f"[{idx}/{len(image_list)}] {img_path} -> {len(det['bboxes_2d'])} boxes")

        if args.save_vis_dir:
            rel_name = os.path.basename(img_path)
            save_path = os.path.join(args.save_vis_dir, rel_name)
            draw_detections(img_path, det, save_path, font_path=args.font_path)

    maybe_save_predictions(args.save_pred_jsonl, pred_rows)

    # 指标评测：需要 ann_file 中可解析出 GT
    if args.ann_file:
        eval_gt = {k: v for k, v in gt_map.items() if k in predictions}
        eval_pred = {k: v for k, v in predictions.items() if k in eval_gt}

        if eval_gt:
            metrics = coco_like_metrics(eval_pred, eval_gt, iou_thresholds=iou_thresholds)
            print("\n===== COCO-like Metrics =====")
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        else:
            print("\n未能构建有效 GT 对齐，跳过指标评测。")

    if args.save_pred_jsonl:
        print(f"\n预测结果已保存: {args.save_pred_jsonl}")
    if args.save_vis_dir:
        print(f"可视化已保存: {args.save_vis_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from PIL import Image

import visualize_qwenvl_grounding as viz


DEFAULT_PROMPT = (
    "<image>\n"
    "请检测图中的泄漏/异常现象目标：漏水、水蒸气泄漏、冒火星。"
    "输出所有目标的bbox（像素坐标）和每个目标的置信度分数。"
    "请仅输出JSON，格式为："
    '{"bboxes_2d": [[x1,y1,x2,y2], ...], "labels": ["漏水", ...], "scores": [0.98, ...]}'
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, type=Path, help="Base model path")
    ap.add_argument("--adapter_path", type=Path, default=None, help="Optional LoRA adapter path")
    ap.add_argument("--input_dir", required=True, type=Path, help="Directory containing images to predict")
    ap.add_argument("--output_dir", required=True, type=Path, help="Directory to save batch outputs")
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt used for every image")
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--attn_implementation", default="sdpa")
    ap.add_argument("--device", default="cuda:0" if viz.torch.cuda.is_available() else "cpu")
    ap.add_argument("--recursive", action="store_true", help="Recursively scan nested folders")
    ap.add_argument(
        "--extensions",
        type=str,
        default=".jpg,.jpeg,.png,.bmp,.webp",
        help="Comma-separated file extensions to include",
    )
    return ap.parse_args()


def iter_images(input_dir: Path, recursive: bool, extensions: List[str]) -> Iterable[Path]:
    pattern = "**/*" if recursive else "*"
    for path in sorted(input_dir.glob(pattern)):
        if path.is_file() and path.suffix.lower() in extensions:
            yield path


def make_title(image_path: Path, parse_ok: bool, num_boxes: int, clipped: int, skipped: int) -> Image.Image:
    return viz.make_title_strip(
        width=1,
        lines=[
            f"Image: {image_path.name}",
            f"Parsed: {parse_ok} | Pred boxes: {num_boxes}",
            f"Pred clipped/skipped: {clipped}/{skipped}",
        ],
    )


def save_visualization(
    image_path: Path,
    output_image: Path,
    pred_boxes: List[List[int]],
    pred_labels: List[str],
    pred_scores: List[float],
    parse_ok: bool,
    clipped_pred: int,
    skipped_pred: int,
) -> None:
    image = Image.open(image_path).convert("RGB")
    title = viz.make_title_strip(
        width=image.width,
        lines=[
            f"Image: {image_path.name}",
            f"Parsed: {parse_ok} | Pred boxes: {len(pred_boxes)}",
            f"Pred clipped/skipped: {clipped_pred}/{skipped_pred}",
        ],
    )
    image = viz.draw_boxes(image, pred_boxes, pred_labels, pred_scores, prefix="Pred", dashed=False)
    canvas = Image.new("RGB", (image.width, image.height + title.height), color=(255, 255, 255))
    canvas.paste(title, (0, 0))
    canvas.paste(image, (0, title.height))
    output_image.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_image)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = [part.strip().lower() for part in args.extensions.split(",") if part.strip()]
    images = list(iter_images(input_dir, args.recursive, extensions))
    if not images:
        raise FileNotFoundError(f"No images found under: {input_dir}")

    model_path = args.model_path.resolve()
    adapter_path = args.adapter_path.resolve() if args.adapter_path else None
    processor = viz.AutoProcessor.from_pretrained(str(model_path))
    model = viz.load_model(model_path, adapter_path, args.attn_implementation, args.device)

    results_jsonl = output_dir / "predictions.jsonl"
    with results_jsonl.open("w", encoding="utf-8") as handle:
        for idx, image_path in enumerate(images, start=1):
            raw_text, reached_token_limit = viz.generate_prediction(
                model=model,
                processor=processor,
                image_path=image_path,
                prompt=args.prompt,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
            )
            pred_boxes, pred_labels, pred_scores, parse_ok = viz.normalize_boxes_labels(raw_text)

            image = Image.open(image_path).convert("RGB")
            pred_boxes, pred_labels, pred_scores, clipped_pred, skipped_pred = viz.clip_boxes_to_image(
                pred_boxes,
                pred_labels,
                pred_scores,
                image.size,
            )

            rel_path = image_path.relative_to(input_dir)
            stem = rel_path.with_suffix("")
            output_image = output_dir / f"{stem}.png"
            response_path = output_dir / f"{stem}.response.txt"
            json_path = output_dir / f"{stem}.json"

            save_visualization(
                image_path=image_path,
                output_image=output_image,
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
                parse_ok=parse_ok,
                clipped_pred=clipped_pred,
                skipped_pred=skipped_pred,
            )

            response_path.parent.mkdir(parents=True, exist_ok=True)
            response_path.write_text(raw_text + "\n", encoding="utf-8")

            record: Dict[str, Any] = {
                "image": str(image_path),
                "relative_image": str(rel_path),
                "prediction": {
                    "bboxes_2d": pred_boxes,
                    "labels": pred_labels,
                    "scores": pred_scores,
                },
                "parse_ok": parse_ok,
                "reached_token_limit": reached_token_limit,
                "clipped_pred": clipped_pred,
                "skipped_pred": skipped_pred,
                "raw_response_path": str(response_path),
                "visualization_path": str(output_image),
            }
            json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(
                f"[{idx}/{len(images)}] {rel_path} | parsed={parse_ok} | boxes={len(pred_boxes)} | "
                f"clipped/skipped={clipped_pred}/{skipped_pred} | token_limit={reached_token_limit}",
                flush=True,
            )

    print(f"Saved batch predictions to: {output_dir}")
    print(f"Saved summary JSONL to: {results_jsonl}")


if __name__ == "__main__":
    main()
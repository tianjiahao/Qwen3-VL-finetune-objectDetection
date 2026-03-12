#!/usr/bin/env python3
"""Convert an Ultralytics/YOLO dataset (images/ + labels/ + data.yaml) into
Qwen-VL fine-tuning JSONL format, sampling only a small subset.

This repo's fine-tuning format is documented in qwen-vl-finetune/README.md.

Example:
  python qwen-vl-finetune/tools/convert_ultralytics_yolo_to_qwenvl_sample.py \
    --yaml /opt/tjh/ultralytics-main/ultralytics/datasets/coco_paomaodilou.yaml \
    --split train --num_samples 80 --seed 42 \
    --include_class_ids 2,3,5 \
    --output /opt/tjh/Qwen3VL/paomaodilou_sample.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml
from PIL import Image


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label_path: Optional[Path]


LABEL_REMAP = {
    # dataset yaml names -> desired training labels
    "water": "漏水",
    "oil stain": "漏油",
    "steam": "水蒸气泄漏",
    "sparks": "冒火星",
}


def _load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_dataset_root(spec: Dict, yaml_path: Path) -> Path:
    root = spec.get("path")
    if root is None:
        return yaml_path.parent
    return Path(root)


def _names_map(spec: Dict) -> Dict[int, str]:
    names = spec.get("names") or {}
    # Ultralytics supports dict mapping or list
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        out: Dict[int, str] = {}
        for k, v in names.items():
            out[int(k)] = str(v)
        return out
    raise ValueError("Unsupported 'names' format in yaml")


def _iter_images(img_dir: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(img_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def _label_path_for_image(dataset_root: Path, split: str, image_path: Path) -> Path:
    # expects .../images/{split}/xxx.jpg  -> .../labels/{split}/xxx.txt
    # Keep relative subpath after images/{split}
    try:
        rel = image_path.relative_to(dataset_root)
    except ValueError:
        # already absolute outside root
        rel = image_path
    rel_parts = list(rel.parts)
    # find the "images" component
    if "images" not in rel_parts:
        # best-effort: replace /images/ with /labels/
        return dataset_root / "labels" / split / (image_path.stem + ".txt")

    idx = rel_parts.index("images")
    # If split exists, skip it
    if idx + 1 < len(rel_parts) and rel_parts[idx + 1] in {"train", "val", "test"}:
        tail = rel_parts[idx + 2 :]
    else:
        tail = rel_parts[idx + 1 :]
    # tail includes file name
    if not tail:
        return dataset_root / "labels" / split / (image_path.stem + ".txt")

    tail[-1] = Path(tail[-1]).with_suffix(".txt").name
    return dataset_root / "labels" / split / Path(*tail)


def _yolo_to_xyxy(
    xc: float, yc: float, w: float, h: float, img_w: int, img_h: int
) -> List[int]:
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h

    x1 = max(0, min(img_w - 1, int(round(x1))))
    y1 = max(0, min(img_h - 1, int(round(y1))))
    x2 = max(0, min(img_w - 1, int(round(x2))))
    y2 = max(0, min(img_h - 1, int(round(y2))))

    # ensure (x1,y1) <= (x2,y2)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _read_labels(
    label_path: Path,
    img_w: int,
    img_h: int,
    names: Dict[int, str],
    include_class_ids: Optional[Sequence[int]],
) -> Tuple[List[List[int]], List[str]]:
    if not label_path.exists():
        return [], []

    bboxes: List[List[int]] = []
    labels: List[str] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if include_class_ids is not None and cls not in include_class_ids:
                continue
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            bbox = _yolo_to_xyxy(xc, yc, w, h, img_w, img_h)
            bboxes.append(bbox)
            raw_name = names.get(cls, str(cls))
            labels.append(LABEL_REMAP.get(raw_name, raw_name))

    return bboxes, labels


def _has_included_objects(label_path: Path, include_class_ids: Optional[Sequence[int]]) -> bool:
    if not label_path.exists():
        return False
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if include_class_ids is None or cls in include_class_ids:
                return True
    return False


def _count_classes_in_label_file(label_path: Path, include_class_ids: Optional[Sequence[int]]) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    if not label_path.exists():
        return counts
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            if include_class_ids is not None and cls not in include_class_ids:
                continue
            counts[cls] = counts.get(cls, 0) + 1
    return counts


def _select_balanced_images(
    *,
    images: Sequence[Path],
    dataset_root: Path,
    inferred_split: str,
    include_class_ids: Sequence[int],
    min_instances_per_class: int,
    seed: int,
    max_images: int,
) -> List[Path]:
    targets = {cls: int(min_instances_per_class) for cls in include_class_ids}
    current = {cls: 0 for cls in include_class_ids}

    per_image_counts: List[Tuple[Path, Dict[int, int]]] = []
    for img_path in images:
        lbl_path = _label_path_for_image(dataset_root, inferred_split, img_path)
        counts = _count_classes_in_label_file(lbl_path, include_class_ids)
        if counts:
            per_image_counts.append((img_path, counts))

    if not per_image_counts:
        raise RuntimeError("No candidate images with included classes were found")

    random.seed(seed)
    random.shuffle(per_image_counts)

    chosen: List[Path] = []

    def done() -> bool:
        return all(current[c] >= targets[c] for c in targets)

    # Greedy selection: pick the image that reduces the remaining deficit the most.
    # We only score a window of items each iteration for speed.
    window = 3000
    while not done() and per_image_counts and len(chosen) < max_images:
        best_idx = -1
        best_score = 0
        for i, (_, counts) in enumerate(per_image_counts[:window]):
            score = 0
            for cls, add in counts.items():
                deficit = max(0, targets[cls] - current[cls])
                if deficit:
                    score += min(deficit, add)
            if score > best_score:
                best_score = score
                best_idx = i
                if best_score >= 20:
                    # good enough, avoid scanning too long
                    break

        if best_idx < 0:
            break

        img_path, counts = per_image_counts.pop(best_idx)
        chosen.append(img_path)
        for cls in include_class_ids:
            current[cls] += counts.get(cls, 0)

    if not done():
        raise RuntimeError(
            f"Unable to reach min_instances_per_class={min_instances_per_class} for all classes. Current={current}, targets={targets}. Try increasing --max_images or check label distribution."
        )

    return chosen


def _build_conversation(bboxes: List[List[int]], labels: List[str]) -> List[Dict[str, str]]:
    prompt = (
        "<image>\n"
        "请检测图中的泄漏/异常现象目标：漏水、水蒸气泄漏、冒火星。"
        "输出所有目标的bbox（像素坐标）及每个目标的置信度（0到1）。"
        "请仅输出JSON，格式为：{\"bboxes_2d\": [[x1,y1,x2,y2], ...], \"labels\": [\"漏水\", ...], \"scores\": [0.93, ...]}"
    )
    answer = json.dumps(
        {"bboxes_2d": bboxes, "labels": labels, "scores": [1.0] * len(labels)},
        ensure_ascii=False,
    )
    return [
        {"from": "human", "value": prompt},
        {"from": "gpt", "value": answer},
    ]


def _select_split_dirs(spec: Dict, dataset_root: Path, split: str) -> Tuple[Path, str]:
    split_rel = spec.get(split)
    if split_rel is None:
        raise ValueError(f"yaml does not contain split '{split}'")
    img_dir = dataset_root / str(split_rel)
    # infer split name from folder (train/val/test)
    # Usually: images/train
    inferred_split = split
    parts = Path(str(split_rel)).parts
    if parts and parts[-1] in {"train", "val", "test"}:
        inferred_split = parts[-1]
    return img_dir, inferred_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True, type=Path, help="Ultralytics dataset yaml")
    ap.add_argument("--split", default="train", choices=["train", "val"], help="Which split to sample")
    ap.add_argument("--num_samples", type=int, default=80, help="How many images to sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--include_class_ids",
        default="3,5,6",
        help="Comma-separated class ids to keep (default: 3,5,6 for steam/water/sparks). Use 'all' to keep all.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path.cwd() / "paomaodilou_sample.jsonl",
        help="Output JSONL path (will be created/overwritten)",
    )
    ap.add_argument(
        "--absolute_image_paths",
        action="store_true",
        default=True,
        help="Store absolute image paths in annotation (recommended)",
    )

    ap.add_argument(
        "--min_instances_per_class",
        type=int,
        default=0,
        help="If > 0, build a balanced subset so that each included class has at least this many bbox instances (output size is determined automatically).",
    )
    ap.add_argument(
        "--max_images",
        type=int,
        default=3000,
        help="Safety cap for balanced selection (maximum images to include).",
    )

    pos_group = ap.add_mutually_exclusive_group()
    pos_group.add_argument(
        "--only_positive",
        action="store_true",
        default=True,
        help="Only sample images that contain at least one included object (default: True)",
    )
    pos_group.add_argument(
        "--allow_empty",
        action="store_true",
        default=False,
        help="Allow empty bbox samples (overrides --only_positive)",
    )
    args = ap.parse_args()

    spec = _load_yaml(args.yaml)
    dataset_root = _resolve_dataset_root(spec, args.yaml)
    names = _names_map(spec)

    img_dir, inferred_split = _select_split_dirs(spec, dataset_root, args.split)
    if not img_dir.exists():
        raise FileNotFoundError(f"images dir not found: {img_dir}")

    all_images = list(_iter_images(img_dir))
    if not all_images:
        raise RuntimeError(f"no images found under {img_dir}")

    random.seed(args.seed)
    if args.num_samples >= len(all_images):
        chosen = all_images
    else:
        chosen = random.sample(all_images, args.num_samples)

    include_class_ids: Optional[List[int]]
    if str(args.include_class_ids).strip().lower() == "all":
        include_class_ids = None
    else:
        include_class_ids = [int(x) for x in str(args.include_class_ids).split(",") if x.strip()]

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    only_positive = bool(args.only_positive) and not bool(args.allow_empty)
    if args.min_instances_per_class and int(args.min_instances_per_class) > 0:
        if include_class_ids is None:
            raise ValueError("--min_instances_per_class requires explicit --include_class_ids (not 'all')")
        chosen = _select_balanced_images(
            images=all_images,
            dataset_root=dataset_root,
            inferred_split=inferred_split,
            include_class_ids=include_class_ids,
            min_instances_per_class=int(args.min_instances_per_class),
            seed=int(args.seed),
            max_images=int(args.max_images),
        )
        print(f"Balanced mode: selected {len(chosen)} images")
        only_positive = True
    elif only_positive:
        candidates: List[Path] = []
        for img_path in all_images:
            lbl_path = _label_path_for_image(dataset_root, inferred_split, img_path)
            if _has_included_objects(lbl_path, include_class_ids):
                candidates.append(img_path)
        if not candidates:
            raise RuntimeError(
                "No positive samples found. Check include_class_ids, labels path mapping, or dataset split."
            )
        random.seed(args.seed)
        if args.num_samples >= len(candidates):
            chosen = candidates
        else:
            chosen = random.sample(candidates, args.num_samples)
        print(f"Positive-only mode: {len(candidates)} positive candidates, sampling {len(chosen)}")

    n_written = 0
    n_missing_labels = 0
    n_empty_after_filter = 0
    with out_path.open("w", encoding="utf-8") as out:
        for img_path in chosen:
            with Image.open(img_path) as im:
                img_w, img_h = im.size

            lbl_path = _label_path_for_image(dataset_root, inferred_split, img_path)
            if not lbl_path.exists():
                n_missing_labels += 1

            bboxes, labels = _read_labels(lbl_path, img_w, img_h, names, include_class_ids)
            if only_positive and not bboxes:
                n_empty_after_filter += 1
                continue

            record = {
                "image": str(img_path.resolve()) if args.absolute_image_paths else str(img_path),
                "conversations": _build_conversation(bboxes, labels),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"Wrote {n_written} samples to: {out_path}")
    if n_missing_labels:
        print(f"WARN: {n_missing_labels} images had no matching label txt under labels/{inferred_split}/")
    if n_empty_after_filter:
        print(f"WARN: skipped {n_empty_after_filter} images that became empty after filtering")


if __name__ == "__main__":
    main()

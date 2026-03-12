#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml
from PIL import Image


LABEL_REMAP = {
    "water": "漏水",
    "steam": "水蒸气泄漏",
    "sparks": "冒火星",
}

PROMPT = (
    "<image>\n"
    "请检测图中的泄漏/异常现象目标：漏水、水蒸气泄漏、冒火星。"
    "输出所有目标的bbox（像素坐标）及每个目标的置信度（0到1）。"
    "请仅输出JSON，格式为：{\"bboxes_2d\": [[x1,y1,x2,y2], ...], \"labels\": [\"漏水\", ...], \"scores\": [0.93, ...]}"
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--target_images", required=True, type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include_class_ids", default="3,5,6")
    ap.add_argument("--output_jsonl", required=True, type=Path)
    ap.add_argument("--output_image_dir", required=True, type=Path)
    ap.add_argument("--image_prefix", required=True, help="Relative image path prefix in JSONL, e.g. images or val_images")
    return ap.parse_args()


def load_yaml(path: Path) -> Dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve_dataset_root(spec: Dict, yaml_path: Path) -> Path:
    root = spec.get("path")
    return Path(root) if root else yaml_path.parent


def names_map(spec: Dict) -> Dict[int, str]:
    names = spec.get("names") or {}
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {int(key): str(value) for key, value in names.items()}


def select_split_dir(spec: Dict, dataset_root: Path, split: str) -> Path:
    split_rel = spec.get(split)
    if split_rel is None:
        raise ValueError(f"yaml does not contain split '{split}'")
    return dataset_root / str(split_rel)


def iter_images(img_dir: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for path in sorted(img_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def label_path_for_image(dataset_root: Path, split: str, img_dir: Path, image_path: Path) -> Path:
    rel = image_path.relative_to(img_dir).with_suffix(".txt")
    return dataset_root / "labels" / split / rel


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> List[int]:
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    x1 = max(0, min(img_w - 1, int(round(x1))))
    y1 = max(0, min(img_h - 1, int(round(y1))))
    x2 = max(0, min(img_w - 1, int(round(x2))))
    y2 = max(0, min(img_h - 1, int(round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def read_label_file(
    label_path: Path,
    img_w: int,
    img_h: int,
    class_names: Dict[int, str],
    include_class_ids: Sequence[int],
) -> Tuple[List[List[int]], List[str], Counter]:
    boxes: List[List[int]] = []
    labels: List[str] = []
    counts: Counter = Counter()
    if not label_path.exists():
        return boxes, labels, counts

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        if class_id not in include_class_ids:
            continue
        raw_name = class_names.get(class_id, str(class_id))
        remapped = LABEL_REMAP.get(raw_name)
        if remapped is None:
            continue
        xc, yc, w, h = map(float, parts[1:5])
        boxes.append(yolo_to_xyxy(xc, yc, w, h, img_w, img_h))
        labels.append(remapped)
        counts[remapped] += 1
    return boxes, labels, counts


def build_candidates(
    dataset_root: Path,
    img_dir: Path,
    split: str,
    class_names: Dict[int, str],
    include_class_ids: Sequence[int],
) -> Tuple[List[Dict], Counter]:
    candidates: List[Dict] = []
    available_counts: Counter = Counter()
    for image_path in iter_images(img_dir):
        with Image.open(image_path) as image:
            img_w, img_h = image.size
        label_path = label_path_for_image(dataset_root, split, img_dir, image_path)
        boxes, labels, counts = read_label_file(label_path, img_w, img_h, class_names, include_class_ids)
        if not boxes:
            continue
        available_counts.update(counts)
        candidates.append(
            {
                "image_path": image_path,
                "boxes": boxes,
                "labels": labels,
                "counts": counts,
            }
        )
    return candidates, available_counts


def select_balanced_subset(candidates: List[Dict], target_images: int, seed: int, available_counts: Counter) -> List[Dict]:
    if target_images > len(candidates):
        raise ValueError(f"Requested {target_images} images, but only {len(candidates)} positive candidates are available")

    random.seed(seed)
    shuffled = candidates[:]
    random.shuffle(shuffled)

    selected: List[Dict] = []
    current_counts: Counter = Counter()
    class_names = sorted(available_counts.keys())
    max_available = max(available_counts.values()) if available_counts else 1
    scarcity = {name: max_available / max(1, available_counts[name]) for name in class_names}

    while len(selected) < target_images:
        mean_count = sum(current_counts[name] for name in class_names) / max(1, len(class_names))
        best_idx = None
        best_score = None

        for idx, candidate in enumerate(shuffled):
            score = 0.0
            projected = current_counts.copy()
            projected.update(candidate["counts"])
            for name in class_names:
                dynamic_weight = (mean_count + 1.0) / (current_counts[name] + 1.0)
                score += candidate["counts"].get(name, 0) * dynamic_weight * scarcity[name]
            spread_penalty = max(projected[name] for name in class_names) - min(projected[name] for name in class_names)
            score -= 0.03 * spread_penalty
            score += 0.001 * sum(candidate["counts"].values())

            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx

        chosen = shuffled.pop(best_idx)
        selected.append(chosen)
        current_counts.update(chosen["counts"])

    return selected


def package_subset(selected: List[Dict], output_jsonl: Path, output_image_dir: Path, image_prefix: str) -> Counter:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if output_image_dir.exists():
        shutil.rmtree(output_image_dir)
    output_image_dir.mkdir(parents=True, exist_ok=True)

    instance_counts: Counter = Counter()
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for item in selected:
            image_path = item["image_path"]
            target_path = output_image_dir / image_path.name
            shutil.copy2(image_path, target_path)
            instance_counts.update(item["labels"])
            record = {
                "image": f"{image_prefix}/{image_path.name}",
                "conversations": [
                    {"from": "human", "value": PROMPT},
                    {
                        "from": "gpt",
                        "value": json.dumps(
                            {
                                "bboxes_2d": item["boxes"],
                                "labels": item["labels"],
                                "scores": [1.0] * len(item["labels"]),
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return instance_counts


def main() -> None:
    args = parse_args()
    include_class_ids = [int(part) for part in args.include_class_ids.split(",") if part.strip()]
    spec = load_yaml(args.yaml)
    dataset_root = resolve_dataset_root(spec, args.yaml)
    class_names = names_map(spec)
    img_dir = select_split_dir(spec, dataset_root, args.split)

    candidates, available_counts = build_candidates(
        dataset_root=dataset_root,
        img_dir=img_dir,
        split=args.split,
        class_names=class_names,
        include_class_ids=include_class_ids,
    )
    selected = select_balanced_subset(
        candidates=candidates,
        target_images=args.target_images,
        seed=args.seed,
        available_counts=available_counts,
    )
    instance_counts = package_subset(
        selected=selected,
        output_jsonl=args.output_jsonl,
        output_image_dir=args.output_image_dir,
        image_prefix=args.image_prefix,
    )

    print(f"Selected images: {len(selected)}")
    print(f"Instance counts: {dict(instance_counts)}")
    print(f"Output jsonl: {args.output_jsonl}")
    print(f"Output image dir: {args.output_image_dir}")


if __name__ == "__main__":
    main()
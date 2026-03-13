#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List


def resolve_eval_device(device: str) -> str:
    if not device.startswith("cuda:"):
        return device
    try:
        requested = int(device.split(":", 1)[1])
    except Exception:
        return "cpu"

    visible = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
    visible_count = len(visible)
    if visible_count == 0:
        print(f"[COCO-MON] WARN: no visible CUDA devices, fallback from {device} to cpu", flush=True)
        return "cpu"
    if requested >= visible_count:
        print(
            f"[COCO-MON] WARN: eval_device={device} exceeds visible device count={visible_count}, fallback to cuda:0",
            flush=True,
        )
        return "cuda:0"
    return device


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def acquire_monitor_lock(lock_file: Path) -> bool:
    if lock_file.exists():
        try:
            old_pid = int(lock_file.read_text(encoding="utf-8").strip())
        except Exception:
            old_pid = -1
        if old_pid > 0 and _pid_alive(old_pid):
            print(f"[COCO-MON] Another monitor is already running (pid={old_pid}), exiting.", flush=True)
            return False
        lock_file.unlink(missing_ok=True)

    lock_file.write_text(str(os.getpid()), encoding="utf-8")
    return True


def release_monitor_lock(lock_file: Path) -> None:
    try:
        if lock_file.exists():
            content = lock_file.read_text(encoding="utf-8").strip()
            if content == str(os.getpid()):
                lock_file.unlink(missing_ok=True)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, type=Path)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--dataset_jsonl", required=True, type=Path)
    ap.add_argument("--dataset_root", type=Path, default=None)
    ap.add_argument("--eval_script", type=Path, default=None)
    ap.add_argument("--poll_seconds", type=int, default=30)
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--eval_device", type=str, default="cpu")
    ap.add_argument("--iou_thresholds", type=str, default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    ap.add_argument("--done_flag", type=Path, default=None)
    return ap.parse_args()


def parse_step(name: str) -> int:
    try:
        return int(name.split("-")[-1])
    except Exception:
        return -1


def checkpoint_dirs(output_dir: Path) -> List[Path]:
    dirs = [p for p in output_dir.glob("checkpoint-*") if p.is_dir()]
    dirs.sort(key=lambda p: parse_step(p.name))
    return dirs


def looks_ready(ckpt_dir: Path) -> bool:
    # For PEFT checkpoints we need adapter_config.json; skip half-written dirs.
    return (ckpt_dir / "adapter_config.json").exists()


def run_eval(
    python_exe: str,
    eval_script: Path,
    model_path: Path,
    ckpt_dir: Path,
    dataset_jsonl: Path,
    dataset_root: Path | None,
    iou_thresholds: str,
    eval_limit: int,
    eval_device: str,
    output_json: Path,
) -> bool:
    cmd = [
        python_exe,
        str(eval_script),
        "--model_path",
        str(model_path),
        "--adapter_path",
        str(ckpt_dir),
        "--dataset_jsonl",
        str(dataset_jsonl),
        "--iou_thresholds",
        iou_thresholds,
        "--device",
        eval_device,
        "--output_json",
        str(output_json),
    ]
    if dataset_root is not None:
        cmd.extend(["--dataset_root", str(dataset_root)])
    if eval_limit > 0:
        cmd.extend(["--limit", str(eval_limit)])

    print(f"[COCO-MON] Evaluating {ckpt_dir.name} ...", flush=True)
    result = subprocess.run(cmd, check=False)
    return result.returncode == 0


def read_report(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(rows: List[Dict], out_csv: Path) -> None:
    fields = [
        "checkpoint",
        "step",
        "AP50_like",
        "AP75_like",
        "mAP50_95_like",
        "AR50_like",
        "mAR50_95_like",
        "mF1_50_95_like",
        "precision",
        "recall",
        "f1",
        "parse_failures",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def write_md(rows: List[Dict], out_md: Path) -> None:
    headers = [
        "checkpoint",
        "step",
        "AP50_like",
        "AP75_like",
        "mAP50_95_like",
        "AR50_like",
        "mAR50_95_like",
        "mF1_50_95_like",
        "precision",
        "recall",
        "f1",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        vals = [str(row.get(h, "")) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_per_class_rows(report: Dict, checkpoint: str, step: int) -> List[Dict]:
    per_class_coco = report.get("per_class_coco_like", {})
    per_class = report.get("per_class", {})
    classes = sorted(set(per_class_coco) | set(per_class))
    rows: List[Dict] = []
    for cls in classes:
        coco = per_class_coco.get(cls, {})
        basic = per_class.get(cls, {})
        rows.append(
            OrderedDict(
                [
                    ("checkpoint", checkpoint),
                    ("step", step),
                    ("class_name", cls),
                    ("gt_instances", int(coco.get("gt_instances", basic.get("gt_instances", 0)))),
                    ("pred_instances", int(coco.get("pred_instances", basic.get("pred_instances", 0)))),
                    ("AP50_like", float(coco.get("AP50_like", 0.0))),
                    ("AP75_like", float(coco.get("AP75_like", 0.0))),
                    ("mAP50_95_like", float(coco.get("mAP50_95_like", 0.0))),
                    ("AR50_like", float(coco.get("AR50_like", 0.0))),
                    ("mAR50_95_like", float(coco.get("mAR50_95_like", 0.0))),
                    ("mF1_50_95_like", float(coco.get("mF1_50_95_like", 0.0))),
                    ("precision", float(basic.get("precision", 0.0))),
                    ("recall", float(basic.get("recall", 0.0))),
                    ("f1", float(basic.get("f1", 0.0))),
                    ("tp", int(basic.get("tp", 0))),
                    ("fp", int(basic.get("fp", 0))),
                    ("fn", int(basic.get("fn", 0))),
                ]
            )
        )
    rows.sort(key=lambda row: (-row["mAP50_95_like"], row["class_name"]))
    return rows


def write_per_class_csv(rows: List[Dict], out_csv: Path) -> None:
    fields = [
        "checkpoint",
        "step",
        "class_name",
        "gt_instances",
        "pred_instances",
        "AP50_like",
        "AP75_like",
        "mAP50_95_like",
        "AR50_like",
        "mAR50_95_like",
        "mF1_50_95_like",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def write_per_class_md(rows: List[Dict], out_md: Path) -> None:
    headers = [
        "class_name",
        "gt_instances",
        "pred_instances",
        "mAP50_95_like",
        "AP50_like",
        "AP75_like",
        "AR50_like",
        "mF1_50_95_like",
        "precision",
        "recall",
        "f1",
        "tp",
        "fp",
        "fn",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        vals = [str(row.get(h, "")) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_latest_table(rows: List[Dict]) -> None:
    print("[COCO-MON] Updated COCO-like table:", flush=True)
    print("checkpoint\tstep\tmAP50_95\tAP50\tAP75\tAR50\tmF1", flush=True)
    for row in rows:
        print(
            f"{row['checkpoint']}\t{row['step']}\t"
            f"{row['mAP50_95_like']:.4f}\t{row['AP50_like']:.4f}\t{row['AP75_like']:.4f}\t"
            f"{row['AR50_like']:.4f}\t{row['mF1_50_95_like']:.4f}",
            flush=True,
        )


def print_per_class_table(rows: List[Dict]) -> None:
    if not rows:
        return
    print("[COCO-MON] Per-class COCO-like metrics:", flush=True)
    print("class\tgt\tpred\tmAP50_95\tAP50\tAP75\tAR50\tmF1\ttp\tfp\tfn", flush=True)
    for row in rows:
        print(
            f"{row['class_name']}\t{row['gt_instances']}\t{row['pred_instances']}\t"
            f"{row['mAP50_95_like']:.4f}\t{row['AP50_like']:.4f}\t{row['AP75_like']:.4f}\t"
            f"{row['AR50_like']:.4f}\t{row['mF1_50_95_like']:.4f}\t"
            f"{row['tp']}\t{row['fp']}\t{row['fn']}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    args.eval_device = resolve_eval_device(args.eval_device)

    model_path = args.model_path.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_jsonl = args.dataset_jsonl.resolve()
    dataset_root = args.dataset_root.resolve() if args.dataset_root else None
    eval_script = (args.eval_script or (Path(__file__).resolve().parent / "eval_qwenvl_grounding.py")).resolve()
    done_flag = (args.done_flag or (output_dir / ".train_done")).resolve()

    reports_dir = output_dir / "coco_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    lock_file = output_dir / ".coco_monitor.lock"
    if not acquire_monitor_lock(lock_file):
        return
    table_csv = output_dir / "coco_like_table.csv"
    table_md = output_dir / "coco_like_table.md"
    per_class_dir = output_dir / "coco_reports" / "per_class_tables"

    evaluated = set()
    rows: List[Dict] = []
    python_exe = sys.executable

    print(f"[COCO-MON] Watching {output_dir}", flush=True)
    print(f"[COCO-MON] Eval dataset: {dataset_jsonl}", flush=True)
    print(f"[COCO-MON] Eval script: {eval_script}", flush=True)

    while True:
        had_new = False
        for ckpt in checkpoint_dirs(output_dir):
            if ckpt.name in evaluated:
                continue
            if not looks_ready(ckpt):
                continue

            report_path = reports_dir / f"eval_{ckpt.name}.json"
            ok = run_eval(
                python_exe=python_exe,
                eval_script=eval_script,
                model_path=model_path,
                ckpt_dir=ckpt,
                dataset_jsonl=dataset_jsonl,
                dataset_root=dataset_root,
                iou_thresholds=args.iou_thresholds,
                eval_limit=args.eval_limit,
                eval_device=args.eval_device,
                output_json=report_path,
            )
            if not ok:
                print(f"[COCO-MON] WARN: evaluation failed for {ckpt.name}, will retry later.", flush=True)
                continue

            report = read_report(report_path)
            coco = report.get("coco_like", {})
            overall = report.get("overall", {})
            row = {
                "checkpoint": ckpt.name,
                "step": parse_step(ckpt.name),
                "AP50_like": float(coco.get("AP50_like", 0.0)),
                "AP75_like": float(coco.get("AP75_like", 0.0)),
                "mAP50_95_like": float(coco.get("mAP50_95_like", 0.0)),
                "AR50_like": float(coco.get("AR50_like", 0.0)),
                "mAR50_95_like": float(coco.get("mAR50_95_like", 0.0)),
                "mF1_50_95_like": float(coco.get("mF1_50_95_like", 0.0)),
                "precision": float(overall.get("precision", 0.0)),
                "recall": float(overall.get("recall", 0.0)),
                "f1": float(overall.get("f1", 0.0)),
                "parse_failures": int(report.get("parse_failures", 0)),
            }
            rows.append(row)
            rows.sort(key=lambda r: int(r["step"]))
            write_csv(rows, table_csv)
            write_md(rows, table_md)
            print_latest_table(rows)

            per_class_rows = collect_per_class_rows(report, ckpt.name, parse_step(ckpt.name))
            per_class_csv = per_class_dir / f"per_class_{ckpt.name}.csv"
            per_class_md = per_class_dir / f"per_class_{ckpt.name}.md"
            latest_csv = output_dir / "coco_like_per_class_latest.csv"
            latest_md = output_dir / "coco_like_per_class_latest.md"
            write_per_class_csv(per_class_rows, per_class_csv)
            write_per_class_md(per_class_rows, per_class_md)
            write_per_class_csv(per_class_rows, latest_csv)
            write_per_class_md(per_class_rows, latest_md)
            print_per_class_table(per_class_rows)

            evaluated.add(ckpt.name)
            had_new = True

        if done_flag.exists() and not had_new:
            pending = [ck for ck in checkpoint_dirs(output_dir) if ck.name not in evaluated and looks_ready(ck)]
            if not pending:
                print("[COCO-MON] Training done and no pending checkpoints, exiting.", flush=True)
                break

        time.sleep(max(5, args.poll_seconds))

    release_monitor_lock(lock_file)


if __name__ == "__main__":
    main()

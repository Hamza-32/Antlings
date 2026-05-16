"""Evaluate a trained YOLO detector on the converted VisDrone dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from utils import DEFAULT_CONFIG_PATH, DEFAULT_OUTPUT_ROOT, ensure_dir, write_csv


DEFAULT_WEIGHTS = Path(r"D:\Antlings\runs\train\human_car_yolo\weights\best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO weights on the VisDrone human/car dataset.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to trained YOLO weights.")
    parser.add_argument("--data", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to dataset YAML.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "metrics", help="Metrics output dir.")
    parser.add_argument("--imgsz", type=int, default=640, help="Validation image size.")
    parser.add_argument("--batch", type=int, default=16, help="Validation batch size.")
    parser.add_argument("--conf", type=float, default=0.001, help="Validation confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"), help="Dataset split to validate.")
    parser.add_argument("--device", default=None, help="Device override, e.g. 0, cpu, cuda:0.")
    return parser.parse_args()


def load_model(weights: str):
    weights_path = Path(weights)
    if weights_path.is_absolute() and weights_path.suffix == ".pt" and not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Train first with src\\train.py, or pass a valid --weights path."
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Install dependencies first: pip install -r requirements.txt") from exc
    return YOLO(weights)


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_metrics(metrics: Any) -> dict[str, Any]:
    results: dict[str, Any] = {}
    results_dict = getattr(metrics, "results_dict", None)
    if isinstance(results_dict, dict):
        for key, value in results_dict.items():
            results[key] = as_float(value) if as_float(value) is not None else str(value)

    box = getattr(metrics, "box", None)
    if box is not None:
        results["precision"] = as_float(getattr(box, "mp", None))
        results["recall"] = as_float(getattr(box, "mr", None))
        results["mAP50"] = as_float(getattr(box, "map50", None))
        results["mAP50-95"] = as_float(getattr(box, "map", None))

    speed = getattr(metrics, "speed", None)
    if isinstance(speed, dict):
        for key, value in speed.items():
            results[f"speed_{key}_ms"] = as_float(value)
        inference_ms = as_float(speed.get("inference"))
        if inference_ms and inference_ms > 0:
            results["fps_from_inference_ms"] = 1000.0 / inference_ms

    save_dir = getattr(metrics, "save_dir", None)
    if save_dir is not None:
        results["ultralytics_save_dir"] = str(save_dir)
    return results


def write_evaluation_notes(output_dir: Path, summary: dict[str, Any]) -> None:
    precision = summary.get("precision", "N/A")
    recall = summary.get("recall", "N/A")
    map50 = summary.get("mAP50", "N/A")
    map5095 = summary.get("mAP50-95", "N/A")
    fps = summary.get("fps_from_inference_ms", "N/A")

    note = f"""# Evaluation Notes

After training, paste the final table into REPORT.md and README.md if needed.

- Precision: {precision}
- Recall: {recall}
- mAP50: {map50}
- mAP50-95: {map5095}
- Estimated FPS from model inference time: {fps}

Interpretation:
- Higher precision means fewer false positive human/car detections.
- Higher recall means fewer missed humans/cars.
- mAP50 is a useful headline metric for detection quality.
- mAP50-95 is stricter and better reflects box localization quality.

Typical VisDrone error cases include very small people, crowded scenes,
occlusion, scale changes, and low-resolution distant objects.
"""
    (output_dir / "evaluation_notes.md").write_text(note, encoding="utf-8", newline="\n")


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    output_dir = ensure_dir(args.output_dir.resolve())

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_path}\n"
            "Run src\\convert_visdrone_to_yolo.py first."
        )

    model = load_model(args.weights)
    val_kwargs: dict[str, Any] = {
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": args.conf,
        "iou": args.iou,
        "project": str(output_dir),
        "name": "yolo_val",
        "exist_ok": True,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)
    summary = extract_metrics(metrics)

    json_path = output_dir / "metrics_summary.json"
    csv_path = output_dir / "metrics_summary.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    write_csv(csv_path, [{"metric": key, "value": value} for key, value in summary.items()], ["metric", "value"])
    write_evaluation_notes(output_dir, summary)

    print(f"precision: {summary.get('precision', 'N/A')}")
    print(f"recall: {summary.get('recall', 'N/A')}")
    print(f"mAP50: {summary.get('mAP50', 'N/A')}")
    print(f"mAP50-95: {summary.get('mAP50-95', 'N/A')}")
    print(f"inference speed/FPS: {summary.get('fps_from_inference_ms', 'N/A')}")
    print(f"Metrics JSON: {json_path}")
    print(f"Metrics CSV: {csv_path}")
    print(f"Evaluation notes: {output_dir / 'evaluation_notes.md'}")


if __name__ == "__main__":
    main()

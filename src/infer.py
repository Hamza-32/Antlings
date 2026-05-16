"""Run YOLO inference, draw detections, and count humans/cars."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from utils import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    draw_boxes,
    draw_count_banner,
    ensure_dir,
    imread,
    imwrite,
    is_video_path,
    iter_image_paths,
    normalize_detection_name,
    write_csv,
)


DEFAULT_WEIGHTS = Path(r"D:\Antlings\runs\train\human_car_yolo\weights\best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference and count humans/cars.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to trained YOLO weights.")
    parser.add_argument("--source", type=Path, default=DEFAULT_DATA_ROOT / "images" / "val", help="Image, folder, or video.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "predictions", help="Output directory.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Device override, e.g. 0, cpu, cuda:0.")
    parser.add_argument("--save-csv", action="store_true", help="Save predictions.csv and counts.csv.")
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


def prediction_kwargs(conf: float, imgsz: int, device: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"conf": conf, "imgsz": imgsz, "verbose": False}
    if device is not None:
        kwargs["device"] = device
    return kwargs


def detections_from_result(result) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return detections

    model_names = getattr(result, "names", None)
    for box in boxes:
        class_id = int(box.cls.item())
        class_name = normalize_detection_name(class_id, model_names)
        if class_name is None:
            continue

        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "xyxy": (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            }
        )
    return detections


def count_classes(detections: list[dict[str, Any]]) -> tuple[int, int]:
    human_count = sum(1 for detection in detections if detection["class_name"] == "human")
    car_count = sum(1 for detection in detections if detection["class_name"] == "car")
    return human_count, car_count


def append_prediction_rows(
    prediction_rows: list[dict[str, Any]],
    image_name: str,
    detections: list[dict[str, Any]],
) -> None:
    for detection in detections:
        x1, y1, x2, y2 = detection["xyxy"]
        prediction_rows.append(
            {
                "image_name": image_name,
                "class_name": detection["class_name"],
                "confidence": round(float(detection["confidence"]), 6),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )


def process_image(model, image_path: Path, output_dir: Path, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    image = imread(image_path)
    if image is None:
        raise OSError(f"Could not read image: {image_path}")

    result = model.predict(image, **prediction_kwargs(args.conf, args.imgsz, args.device))[0]
    detections = detections_from_result(result)
    human_count, car_count = count_classes(detections)

    annotated = draw_boxes(image, detections)
    annotated = draw_count_banner(annotated, human_count, car_count)
    output_path = output_dir / image_path.name
    imwrite(output_path, annotated)

    prediction_rows: list[dict[str, Any]] = []
    append_prediction_rows(prediction_rows, image_path.name, detections)
    count_row = {"image_name": image_path.name, "human_count": human_count, "car_count": car_count}
    return prediction_rows, count_row


def process_images(model, source: Path, output_dir: Path, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    image_paths = iter_image_paths(source)
    if not image_paths:
        raise FileNotFoundError(f"No supported images found at: {source}")

    all_predictions: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    for image_path in tqdm(image_paths, desc="Infer images"):
        prediction_rows, count_row = process_image(model, image_path, output_dir, args)
        all_predictions.extend(prediction_rows)
        count_rows.append(count_row)
    return all_predictions, count_rows


def process_video(model, source: Path, output_dir: Path, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = output_dir / f"{source.stem}_pred.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    prediction_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            frame_name = f"{source.stem}_frame_{frame_index:06d}"
            result = model.predict(frame, **prediction_kwargs(args.conf, args.imgsz, args.device))[0]
            detections = detections_from_result(result)
            human_count, car_count = count_classes(detections)
            annotated = draw_boxes(frame, detections)
            annotated = draw_count_banner(annotated, human_count, car_count)
            writer.write(annotated)
            append_prediction_rows(prediction_rows, frame_name, detections)
            count_rows.append({"image_name": frame_name, "human_count": human_count, "car_count": car_count})
    finally:
        capture.release()
        writer.release()

    print(f"Saved processed video: {output_path}")
    return prediction_rows, count_rows


def save_csv_outputs(output_dir: Path, prediction_rows: list[dict[str, Any]], count_rows: list[dict[str, Any]]) -> None:
    write_csv(
        output_dir / "predictions.csv",
        prediction_rows,
        ["image_name", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    )
    write_csv(output_dir / "counts.csv", count_rows, ["image_name", "human_count", "car_count"])
    print(f"Saved predictions CSV: {output_dir / 'predictions.csv'}")
    print(f"Saved counts CSV: {output_dir / 'counts.csv'}")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output_dir = ensure_dir(args.output_dir.resolve())

    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    model = load_model(args.weights)
    if is_video_path(source):
        prediction_rows, count_rows = process_video(model, source, output_dir, args)
    else:
        prediction_rows, count_rows = process_images(model, source, output_dir, args)

    if args.save_csv:
        save_csv_outputs(output_dir, prediction_rows, count_rows)

    total_images = len(count_rows)
    total_humans = sum(int(row["human_count"]) for row in count_rows)
    total_cars = sum(int(row["car_count"]) for row in count_rows)
    print(f"Processed frames/images: {total_images}")
    print(f"Total humans counted: {total_humans}")
    print(f"Total cars counted: {total_cars}")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()

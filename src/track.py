"""Optional object tracking with Ultralytics ByteTrack or BoT-SORT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2

from utils import (
    DEFAULT_OUTPUT_ROOT,
    draw_boxes,
    draw_count_banner,
    ensure_dir,
    is_video_path,
    normalize_detection_name,
    write_csv,
)


DEFAULT_WEIGHTS = Path(r"D:\Antlings\runs\train\human_car_yolo\weights\best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track humans/cars in a video using Ultralytics tracking.")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to trained YOLO weights.")
    parser.add_argument("--source", type=Path, required=True, help="Video, image, or folder to track.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "tracking", help="Output directory.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config: bytetrack.yaml or botsort.yaml.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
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


def track_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "persist": True,
        "tracker": args.tracker,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "verbose": False,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    return kwargs


def detections_from_track_result(result) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return detections

    model_names = getattr(result, "names", None)
    track_ids = getattr(boxes, "id", None)
    for index, box in enumerate(boxes):
        class_id = int(box.cls.item())
        class_name = normalize_detection_name(class_id, model_names)
        if class_name is None:
            continue

        track_id = None
        if track_ids is not None:
            track_id = int(track_ids[index].item())

        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "track_id": track_id,
                "xyxy": (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
            }
        )
    return detections


def run_video_tracking(model, source: Path, output_dir: Path, args: argparse.Namespace) -> None:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = output_dir / f"{source.stem}_tracked.mp4"
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    count_rows: list[dict[str, Any]] = []
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            result = model.track(frame, **track_kwargs(args))[0]
            detections = detections_from_track_result(result)
            human_ids = sorted(
                {
                    detection["track_id"]
                    for detection in detections
                    if detection["class_name"] == "human" and detection.get("track_id") is not None
                }
            )
            car_ids = sorted(
                {
                    detection["track_id"]
                    for detection in detections
                    if detection["class_name"] == "car" and detection.get("track_id") is not None
                }
            )
            human_count = sum(1 for detection in detections if detection["class_name"] == "human")
            car_count = sum(1 for detection in detections if detection["class_name"] == "car")
            annotated = draw_boxes(detections=detections, image=frame, show_track_id=True)
            annotated = draw_count_banner(annotated, human_count, car_count)
            writer.write(annotated)
            count_rows.append(
                {
                    "frame": frame_index,
                    "human_count": human_count,
                    "car_count": car_count,
                    "human_track_ids": " ".join(str(track_id) for track_id in human_ids),
                    "car_track_ids": " ".join(str(track_id) for track_id in car_ids),
                }
            )
    finally:
        capture.release()
        writer.release()

    write_csv(
        output_dir / "tracking_counts.csv",
        count_rows,
        ["frame", "human_count", "car_count", "human_track_ids", "car_track_ids"],
    )
    print(f"Saved tracking video: {output_path}")
    print(f"Saved tracking counts: {output_dir / 'tracking_counts.csv'}")


def run_builtin_tracking(model, source: Path, output_dir: Path, args: argparse.Namespace) -> None:
    kwargs: dict[str, Any] = {
        "source": str(source),
        "tracker": args.tracker,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "save": True,
        "project": str(output_dir),
        "name": "track",
        "exist_ok": True,
        "verbose": False,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    model.track(**kwargs)
    print(f"Saved Ultralytics tracking outputs under: {output_dir / 'track'}")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output_dir = ensure_dir(args.output_dir.resolve())

    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    model = load_model(args.weights)
    try:
        if is_video_path(source):
            run_video_tracking(model, source, output_dir, args)
        else:
            run_builtin_tracking(model, source, output_dir, args)
            print("Per-frame human counts are generated by this script for video sources.")
    except Exception as exc:
        print("Tracking failed gracefully.")
        print(f"Reason: {exc}")
        print("To enable tracking, install ultralytics requirements and use tracker='bytetrack.yaml' or 'botsort.yaml'.")


if __name__ == "__main__":
    main()

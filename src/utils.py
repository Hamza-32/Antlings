"""Shared helpers for the VisDrone human/car detection pipeline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(r"D:\Antlings")
DEFAULT_ARCHIVE_ROOT = PROJECT_ROOT / "archive" / "VisDrone_Dataset"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "visdrone_human_car"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "dataset.yaml"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"

CLASS_NAMES = {0: "human", 1: "car"}
CLASS_COLORS = {
    "human": (39, 174, 96),
    "car": (52, 152, 219),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


def ensure_dir(path: Path) -> Path:
    """Create a directory and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file."""
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    """Write a YAML file with stable formatting."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=False)


def iter_image_paths(source: Path) -> list[Path]:
    """Return image files from a single image path or a directory."""
    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    return []


def is_video_path(path: Path) -> bool:
    """Return True when the path looks like a supported video file."""
    return path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES


def imread(path: Path) -> np.ndarray | None:
    """Read an image with Windows-friendly path handling."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def imwrite(path: Path, image: np.ndarray) -> bool:
    """Write an image with Windows-friendly path handling."""
    ensure_dir(path.parent)
    suffix = path.suffix.lower() or ".jpg"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        return False
    encoded.tofile(str(path))
    return True


def yolo_to_xyxy(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Convert normalized YOLO coordinates to clipped pixel xyxy coordinates."""
    x1 = (x_center - width / 2.0) * image_width
    y1 = (y_center - height / 2.0) * image_height
    x2 = (x_center + width / 2.0) * image_width
    y2 = (y_center + height / 2.0) * image_height
    return clip_xyxy(x1, y1, x2, y2, image_width, image_height)


def xyxy_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    """Convert clipped pixel xyxy coordinates to normalized YOLO coordinates."""
    x1_i = max(0.0, min(float(x1), float(image_width)))
    y1_i = max(0.0, min(float(y1), float(image_height)))
    x2_i = max(0.0, min(float(x2), float(image_width)))
    y2_i = max(0.0, min(float(y2), float(image_height)))
    box_width = x2_i - x1_i
    box_height = y2_i - y1_i
    if box_width <= 0 or box_height <= 0:
        return None
    x_center = (x1_i + box_width / 2.0) / image_width
    y_center = (y1_i + box_height / 2.0) / image_height
    width = box_width / image_width
    height = box_height / image_height
    return x_center, y_center, width, height


def clip_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Clip pixel coordinates to image bounds."""
    left = int(round(max(0, min(x1, image_width - 1))))
    top = int(round(max(0, min(y1, image_height - 1))))
    right = int(round(max(0, min(x2, image_width))))
    bottom = int(round(max(0, min(y2, image_height))))
    return left, top, right, bottom


def read_yolo_label_file(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read a YOLO label file as class and normalized xywh rows."""
    if not label_path.exists():
        return []

    labels: list[tuple[int, float, float, float, float]] = []
    with label_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) < 5:
                raise ValueError(f"Invalid YOLO label row at {label_path}:{line_number}")
            class_id = int(float(parts[0]))
            x_center, y_center, width, height = (float(value) for value in parts[1:5])
            labels.append((class_id, x_center, y_center, width, height))
    return labels


def draw_boxes(
    image: np.ndarray,
    detections: Iterable[dict[str, Any]],
    show_confidence: bool = True,
    show_track_id: bool = False,
) -> np.ndarray:
    """Draw human/car detections on an image."""
    output = image.copy()
    for detection in detections:
        class_name = str(detection["class_name"])
        color = CLASS_COLORS.get(class_name, (255, 255, 255))
        x1, y1, x2, y2 = (int(v) for v in detection["xyxy"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = class_name
        if show_track_id and detection.get("track_id") is not None:
            label = f"{label} #{detection['track_id']}"
        if show_confidence and detection.get("confidence") is not None:
            label = f"{label} {float(detection['confidence']):.2f}"

        draw_label(output, label, x1, y1, color)
    return output


def draw_label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Draw a filled label above a bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    label_y = max(y, text_height + baseline + 6)
    cv2.rectangle(
        image,
        (x, label_y - text_height - baseline - 6),
        (x + text_width + 8, label_y),
        color,
        -1,
    )
    cv2.putText(
        image,
        text,
        (x + 4, label_y - baseline - 3),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_count_banner(image: np.ndarray, human_count: int, car_count: int | None = None) -> np.ndarray:
    """Draw a readable count banner in the upper-left corner."""
    output = image.copy()
    text = f"Humans: {human_count}"
    if car_count is not None:
        text = f"{text}  Cars: {car_count}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    padding = 12
    cv2.rectangle(
        output,
        (12, 12),
        (12 + text_width + padding * 2, 12 + text_height + baseline + padding * 2),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        output,
        text,
        (12 + padding, 12 + padding + text_height),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return output


def normalize_detection_name(class_id: int, model_names: dict[int, str] | list[str] | None) -> str | None:
    """Map model class names to the assessment classes.

    This supports the fine-tuned 2-class model and also makes quick smoke tests
    with a COCO-pretrained YOLO model useful by mapping person -> human.
    """
    raw_name = ""
    if isinstance(model_names, dict):
        raw_name = str(model_names.get(class_id, class_id))
    elif isinstance(model_names, list) and 0 <= class_id < len(model_names):
        raw_name = str(model_names[class_id])
    else:
        raw_name = str(class_id)

    name = raw_name.lower().strip()
    if name in {"human", "person", "pedestrian", "people"}:
        return "human"
    if name == "car":
        return "car"
    if raw_name == "0":
        return "human"
    if raw_name == "1":
        return "car"
    return None


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write a list of dictionaries to CSV."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

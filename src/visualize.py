"""Visualize converted YOLO labels for quick inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from utils import (
    CLASS_NAMES,
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    draw_boxes,
    draw_count_banner,
    ensure_dir,
    imread,
    imwrite,
    iter_image_paths,
    read_yolo_label_file,
    yolo_to_xyxy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw converted YOLO labels on images.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA_ROOT, help="Converted YOLO dataset root.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"), help="Split to visualize.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "samples", help="Output directory.")
    parser.add_argument("--max-images", type=int, default=25, help="Maximum images to visualize.")
    return parser.parse_args()


def build_detections(image_path: Path, label_path: Path) -> tuple[list[dict[str, object]], int, int]:
    image = imread(image_path)
    if image is None:
        raise OSError(f"Could not read image: {image_path}")
    height, width = image.shape[:2]

    detections: list[dict[str, object]] = []
    human_count = 0
    car_count = 0
    for class_id, x_center, y_center, box_width, box_height in read_yolo_label_file(label_path):
        class_name = CLASS_NAMES.get(class_id)
        if class_name is None:
            continue
        if class_name == "human":
            human_count += 1
        elif class_name == "car":
            car_count += 1
        detections.append(
            {
                "class_name": class_name,
                "confidence": None,
                "xyxy": yolo_to_xyxy(x_center, y_center, box_width, box_height, width, height),
            }
        )
    return detections, human_count, car_count


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = ensure_dir(args.output_dir.resolve())
    image_dir = dataset_root / "images" / args.split
    label_dir = dataset_root / "labels" / args.split

    if not image_dir.exists():
        raise FileNotFoundError(f"Image split not found: {image_dir}")

    image_paths = iter_image_paths(image_dir)[: args.max_images]
    saved = 0
    for image_path in tqdm(image_paths, desc="Visualize labels"):
        image = imread(image_path)
        if image is None:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        detections, human_count, car_count = build_detections(image_path, label_path)
        annotated = draw_boxes(image, detections, show_confidence=False)
        annotated = draw_count_banner(annotated, human_count, car_count)
        output_path = output_dir / f"labels_{args.split}_{image_path.name}"
        if imwrite(output_path, annotated):
            saved += 1

    print(f"Saved {saved} visualizations to: {output_dir}")


if __name__ == "__main__":
    main()

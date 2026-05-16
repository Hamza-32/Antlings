"""Explore the converted 2-class VisDrone YOLO dataset."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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
    parser = argparse.ArgumentParser(description="Explore the converted VisDrone human/car YOLO dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATA_ROOT, help="Converted YOLO dataset root.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "samples", help="Sample output dir.")
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "metrics",
        help="Where dataset_summary.csv is written.",
    )
    parser.add_argument("--sample-count", type=int, default=10, help="Number of annotated sample images to save.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    return parser.parse_args()


def collect_dataset_stats(dataset_root: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    global_counts: Counter[str] = Counter()
    object_counts: list[int] = []
    box_areas: list[float] = []
    image_sizes: list[tuple[int, int]] = []

    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        image_paths = iter_image_paths(image_dir)
        split_class_counts: Counter[str] = Counter()
        split_object_counts: list[int] = []
        images_with_objects = 0
        label_files = 0

        for image_path in image_paths:
            label_path = label_dir / f"{image_path.stem}.txt"
            labels = read_yolo_label_file(label_path)
            if label_path.exists():
                label_files += 1

            count_for_image = 0
            for class_id, _, _, width, height in labels:
                class_name = CLASS_NAMES.get(class_id)
                if class_name is None:
                    continue
                split_class_counts[class_name] += 1
                global_counts[class_name] += 1
                box_areas.append(width * height)
                count_for_image += 1

            if count_for_image > 0:
                images_with_objects += 1
            split_object_counts.append(count_for_image)
            object_counts.append(count_for_image)

            image = imread(image_path)
            if image is not None:
                height, width = image.shape[:2]
                image_sizes.append((width, height))

        rows.append(
            {
                "split": split,
                "images": len(image_paths),
                "label_files": label_files,
                "human_count": split_class_counts["human"],
                "car_count": split_class_counts["car"],
                "total_objects": sum(split_object_counts),
                "images_with_objects": images_with_objects,
                "avg_objects_per_image": round(
                    sum(split_object_counts) / max(1, len(split_object_counts)),
                    3,
                ),
                "max_objects_per_image": max(split_object_counts) if split_object_counts else 0,
            }
        )

    global_stats = {
        "class_counts": global_counts,
        "object_counts": object_counts,
        "box_areas": box_areas,
        "image_sizes": image_sizes,
    }
    return rows, global_stats


def save_plots(global_stats: dict[str, object], output_dir: Path) -> None:
    ensure_dir(output_dir)
    class_counts: Counter[str] = global_stats["class_counts"]  # type: ignore[assignment]
    object_counts: list[int] = global_stats["object_counts"]  # type: ignore[assignment]

    plt.figure(figsize=(7, 5))
    labels = ["human", "car"]
    values = [class_counts[label] for label in labels]
    plt.bar(labels, values, color=["#27ae60", "#3498db"])
    plt.title("Class Distribution")
    plt.ylabel("Objects")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    if object_counts:
        plt.hist(object_counts, bins=30, color="#34495e", edgecolor="white")
    plt.title("Objects per Image")
    plt.xlabel("Object count")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(output_dir / "objects_per_image_histogram.png", dpi=160)
    plt.close()


def save_sample_images(dataset_root: Path, output_dir: Path, sample_count: int, seed: int) -> int:
    ensure_dir(output_dir)
    candidates: list[Path] = []
    for split in ("train", "val", "test"):
        candidates.extend(iter_image_paths(dataset_root / "images" / split))

    random.Random(seed).shuffle(candidates)
    saved = 0
    for image_path in candidates:
        if saved >= sample_count:
            break

        split = image_path.parent.name
        label_path = dataset_root / "labels" / split / f"{image_path.stem}.txt"
        labels = read_yolo_label_file(label_path)
        if not labels:
            continue

        image = imread(image_path)
        if image is None:
            continue

        height, width = image.shape[:2]
        detections = []
        human_count = 0
        car_count = 0
        for class_id, x_center, y_center, box_width, box_height in labels:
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

        annotated = draw_boxes(image, detections, show_confidence=False)
        annotated = draw_count_banner(annotated, human_count, car_count)
        output_path = output_dir / f"sample_{saved + 1:02d}_{split}_{image_path.name}"
        if imwrite(output_path, annotated):
            saved += 1

    return saved


def print_challenge_summary(rows: list[dict[str, object]], global_stats: dict[str, object]) -> None:
    object_counts: list[int] = global_stats["object_counts"]  # type: ignore[assignment]
    box_areas: list[float] = global_stats["box_areas"]  # type: ignore[assignment]
    image_sizes: list[tuple[int, int]] = global_stats["image_sizes"]  # type: ignore[assignment]

    total_objects = sum(int(row["total_objects"]) for row in rows)
    dense_images = sum(1 for value in object_counts if value >= 20)
    small_boxes = sum(1 for area in box_areas if area <= 0.0025)
    avg_width = sum(width for width, _ in image_sizes) / max(1, len(image_sizes))
    avg_height = sum(height for _, height in image_sizes) / max(1, len(image_sizes))

    print("\nDataset challenge summary:")
    print(f"  Total target objects: {total_objects}")
    print(f"  Small objects: {small_boxes}/{max(1, len(box_areas))} boxes cover <= 0.25% of the image.")
    print(f"  Dense scenes: {dense_images}/{max(1, len(object_counts))} images contain 20 or more target objects.")
    print("  Occlusion: common in VisDrone crowds and traffic; inspect generated sample images for overlap.")
    print("  Scale variation: aerial images mix tiny distant objects with larger near-camera objects.")
    print(f"  Image resolution: average converted image size is about {avg_width:.0f}x{avg_height:.0f}.")
    print("  Motion blur / low resolution: check the samples folder for visibly blurred or compressed frames.")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    metrics_dir = args.metrics_dir.resolve()

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Converted dataset not found: {dataset_root}\n"
            "Run src\\convert_visdrone_to_yolo.py first."
        )

    rows, global_stats = collect_dataset_stats(dataset_root)
    ensure_dir(metrics_dir)
    pd.DataFrame(rows).to_csv(metrics_dir / "dataset_summary.csv", index=False)
    save_plots(global_stats, output_dir)
    saved_samples = save_sample_images(dataset_root, output_dir, args.sample_count, args.seed)

    print(f"Dataset summary CSV: {metrics_dir / 'dataset_summary.csv'}")
    print(f"Class distribution plot: {output_dir / 'class_distribution.png'}")
    print(f"Objects-per-image histogram: {output_dir / 'objects_per_image_histogram.png'}")
    print(f"Saved annotated sample images: {saved_samples}")
    print_challenge_summary(rows, global_stats)


if __name__ == "__main__":
    main()

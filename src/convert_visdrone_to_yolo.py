"""Convert VisDrone annotations into a 2-class YOLO dataset.

The assessment asks for raw VisDrone annotation conversion, but many Kaggle
archives ship VisDrone with YOLO-style ``labels`` folders. This converter
handles both layouts:

Raw VisDrone row:
    bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion

YOLO VisDrone row:
    class_id x_center y_center width height
"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from utils import (
    CLASS_NAMES,
    DEFAULT_ARCHIVE_ROOT,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_ROOT,
    IMAGE_SUFFIXES,
    ensure_dir,
    write_yaml,
    xyxy_to_yolo,
)


RAW_HUMAN_CATEGORIES = {1, 2}
RAW_CAR_CATEGORIES = {4}
YOLO_VISDRONE_HUMAN_CLASSES = {0, 1}
YOLO_VISDRONE_CAR_CLASSES = {3}


@dataclass
class SplitSource:
    """A discovered VisDrone split."""

    name: str
    root: Path
    images_dir: Path
    labels_dir: Path | None
    expects_labels: bool = True
    selected_images: set[str] | None = None


@dataclass
class ConversionStats:
    """Summary counters printed after conversion."""

    images: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})
    labels: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})
    humans: int = 0
    cars: int = 0
    skipped_invalid_annotations: int = 0
    ignored_other_annotations: int = 0
    missing_annotation_files: int = 0
    unreadable_images: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert VisDrone to 2-class YOLO human/car dataset.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ARCHIVE_ROOT, help="Path to VisDrone dataset root.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_DATA_ROOT, help="Output YOLO dataset root.")
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to place images in the converted dataset.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output images and labels.")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Fallback train/val split ratio when no validation-like split exists.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path where configs/dataset.yaml will be written.",
    )
    return parser.parse_args()


def find_split_directories(dataset_root: Path) -> list[Path]:
    """Find directories that look like VisDrone detection splits."""
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    candidates: list[Path] = []
    if (dataset_root / "images").is_dir():
        candidates.append(dataset_root)

    for child in sorted(dataset_root.iterdir()):
        if child.is_dir() and (child / "images").is_dir():
            candidates.append(child)

    if not candidates:
        raise FileNotFoundError(
            f"No VisDrone split folders with an images directory were found under {dataset_root}"
        )
    return candidates


def find_label_dir(split_root: Path) -> Path | None:
    """Return annotations or labels directory for a split if one exists."""
    for dirname in ("annotations", "labels"):
        candidate = split_root / dirname
        if candidate.is_dir():
            return candidate
    return None


def discover_splits(dataset_root: Path, val_ratio: float) -> dict[str, SplitSource]:
    """Discover train/val/test splits and handle archives without explicit val folders."""
    split_dirs = find_split_directories(dataset_root)
    by_role: dict[str, list[Path]] = {"train": [], "val": [], "test_dev": [], "test_challenge": [], "test": []}

    for split_dir in split_dirs:
        name = split_dir.name.lower().replace("-", "_")
        if "train" in name:
            by_role["train"].append(split_dir)
        elif "val" in name:
            by_role["val"].append(split_dir)
        elif "test" in name and "dev" in name:
            by_role["test_dev"].append(split_dir)
        elif "test" in name and "challenge" in name:
            by_role["test_challenge"].append(split_dir)
        elif "test" in name:
            by_role["test"].append(split_dir)

    sources: dict[str, SplitSource] = {}
    if by_role["train"]:
        sources["train"] = make_split_source("train", by_role["train"][0])
    else:
        raise FileNotFoundError("Could not find a VisDrone train split.")

    if by_role["val"]:
        sources["val"] = make_split_source("val", by_role["val"][0])
    elif by_role["test_dev"] and find_label_dir(by_role["test_dev"][0]) is not None:
        # Many public archives omit VisDrone2019-DET-val but include labeled test-dev.
        sources["val"] = make_split_source("val", by_role["test_dev"][0])
    else:
        train_images = sorted(image.name for image in list_images(sources["train"].images_dir))
        if len(train_images) < 2:
            raise ValueError("At least two train images are required to create a fallback validation split.")
        val_count = min(len(train_images) - 1, max(1, int(len(train_images) * val_ratio)))
        val_names = set(train_images[-val_count:])
        train_names = set(train_images[:-val_count])
        sources["train"].selected_images = train_names
        sources["val"] = SplitSource(
            name="val",
            root=sources["train"].root,
            images_dir=sources["train"].images_dir,
            labels_dir=sources["train"].labels_dir,
            expects_labels=True,
            selected_images=val_names,
        )

    if by_role["test_challenge"]:
        sources["test"] = make_split_source("test", by_role["test_challenge"][0], expects_labels=False)
    elif by_role["test"]:
        sources["test"] = make_split_source("test", by_role["test"][0], expects_labels=False)
    elif by_role["test_dev"]:
        sources["test"] = make_split_source("test", by_role["test_dev"][0])
    else:
        sources["test"] = sources["val"]

    return sources


def make_split_source(name: str, split_root: Path, expects_labels: bool = True) -> SplitSource:
    return SplitSource(
        name=name,
        root=split_root,
        images_dir=split_root / "images",
        labels_dir=find_label_dir(split_root),
        expects_labels=expects_labels,
    )


def list_images(images_dir: Path) -> list[Path]:
    return sorted(path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def prepare_output_dirs(output_root: Path) -> None:
    for split in ("train", "val", "test"):
        ensure_dir(output_root / "images" / split)
        ensure_dir(output_root / "labels" / split)


def copy_image(src: Path, dst: Path, mode: str, overwrite: bool) -> None:
    ensure_dir(dst.parent)
    if dst.exists():
        if overwrite:
            dst.unlink()
        else:
            return

    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
            return
    if mode == "symlink":
        try:
            dst.symlink_to(src)
            return
        except OSError:
            shutil.copy2(src, dst)
            return
    shutil.copy2(src, dst)


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as image:
            return image.size
    except OSError:
        return None


def convert_raw_annotation_line(
    line: str,
    image_width: int,
    image_height: int,
) -> tuple[int, float, float, float, float] | str | None:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 6:
        return "invalid"

    try:
        left, top, width, height = (float(value) for value in parts[:4])
        score = float(parts[4])
        category = int(float(parts[5]))
    except ValueError:
        return "invalid"

    if category == 0 or score <= 0:
        return "invalid"
    if width <= 0 or height <= 0:
        return "invalid"

    if category in RAW_HUMAN_CATEGORIES:
        class_id = 0
    elif category in RAW_CAR_CATEGORIES:
        class_id = 1
    else:
        return None

    yolo_box = xyxy_to_yolo(left, top, left + width, top + height, image_width, image_height)
    if yolo_box is None:
        return "invalid"
    return (class_id, *yolo_box)


def convert_yolo_visdrone_line(
    line: str,
    image_width: int,
    image_height: int,
) -> tuple[int, float, float, float, float] | str | None:
    parts = line.split()
    if len(parts) < 5:
        return "invalid"

    try:
        source_class = int(float(parts[0]))
        x_center, y_center, width, height = (float(value) for value in parts[1:5])
    except ValueError:
        return "invalid"

    if width <= 0 or height <= 0:
        return "invalid"

    if source_class in YOLO_VISDRONE_HUMAN_CLASSES:
        class_id = 0
    elif source_class in YOLO_VISDRONE_CAR_CLASSES:
        class_id = 1
    else:
        return None

    x1 = (x_center - width / 2.0) * image_width
    y1 = (y_center - height / 2.0) * image_height
    x2 = (x_center + width / 2.0) * image_width
    y2 = (y_center + height / 2.0) * image_height
    yolo_box = xyxy_to_yolo(x1, y1, x2, y2, image_width, image_height)
    if yolo_box is None:
        return "invalid"
    return (class_id, *yolo_box)


def convert_annotation_file(
    annotation_path: Path,
    image_width: int,
    image_height: int,
    stats: ConversionStats,
) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    with annotation_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            if "," in line:
                converted = convert_raw_annotation_line(line, image_width, image_height)
            else:
                converted = convert_yolo_visdrone_line(line, image_width, image_height)

            if converted == "invalid":
                stats.skipped_invalid_annotations += 1
            elif converted is None:
                stats.ignored_other_annotations += 1
            else:
                rows.append(converted)
    return rows


def write_label_file(label_path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    ensure_dir(label_path.parent)
    with label_path.open("w", encoding="utf-8", newline="\n") as file:
        for class_id, x_center, y_center, width, height in rows:
            file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def process_split(
    split_name: str,
    source: SplitSource,
    output_root: Path,
    copy_mode: str,
    overwrite: bool,
    stats: ConversionStats,
) -> None:
    images = list_images(source.images_dir)
    if source.selected_images is not None:
        images = [image for image in images if image.name in source.selected_images]

    for image_path in images:
        size = image_size(image_path)
        if size is None:
            stats.unreadable_images += 1
            continue
        image_width, image_height = size

        target_image = output_root / "images" / split_name / image_path.name
        target_label = output_root / "labels" / split_name / f"{image_path.stem}.txt"
        copy_image(image_path, target_image, copy_mode, overwrite)

        rows: list[tuple[int, float, float, float, float]] = []
        annotation_path = source.labels_dir / f"{image_path.stem}.txt" if source.labels_dir else None
        if annotation_path and annotation_path.exists():
            rows = convert_annotation_file(annotation_path, image_width, image_height, stats)
        elif source.expects_labels:
            stats.missing_annotation_files += 1

        write_label_file(target_label, rows)
        stats.images[split_name] += 1
        stats.labels[split_name] += 1
        stats.humans += sum(1 for row in rows if row[0] == 0)
        stats.cars += sum(1 for row in rows if row[0] == 1)


def write_dataset_config(output_root: Path, config_path: Path) -> None:
    data = {
        "path": str(output_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    write_yaml(config_path, data)
    write_yaml(output_root / "dataset.yaml", data)


def print_summary(sources: dict[str, SplitSource], output_root: Path, config_path: Path, stats: ConversionStats) -> None:
    print("\nConversion complete")
    print(f"Output dataset: {output_root}")
    print(f"Dataset config: {config_path}")
    print("\nSource splits:")
    for split, source in sources.items():
        labels = source.labels_dir if source.labels_dir else "none"
        print(f"  {split}: images={source.images_dir} labels={labels}")

    print("\nSummary:")
    print(f"  number of images: {sum(stats.images.values())} ({stats.images})")
    print(f"  number of labels: {sum(stats.labels.values())} ({stats.labels})")
    print(f"  number of humans: {stats.humans}")
    print(f"  number of cars: {stats.cars}")
    print(f"  skipped invalid annotations: {stats.skipped_invalid_annotations}")
    print(f"  ignored other-class annotations: {stats.ignored_other_annotations}")
    print(f"  missing annotation files: {stats.missing_annotation_files}")
    print(f"  unreadable images: {stats.unreadable_images}")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    config_path = args.config_path.resolve()

    if not 0.0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be greater than 0 and less than 0.5")

    sources = discover_splits(dataset_root, args.val_ratio)
    prepare_output_dirs(output_root)

    stats = ConversionStats()
    for split_name in ("train", "val", "test"):
        process_split(split_name, sources[split_name], output_root, args.copy_mode, args.overwrite, stats)

    write_dataset_config(output_root, config_path)
    print_summary(sources, output_root, config_path, stats)


if __name__ == "__main__":
    main()

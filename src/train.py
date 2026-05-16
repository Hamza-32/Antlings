"""Train a lightweight YOLO detector for VisDrone human/car detection."""

from __future__ import annotations

import argparse
from pathlib import Path

from utils import DEFAULT_CONFIG_PATH, PROJECT_ROOT, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO on the converted VisDrone dataset.")
    parser.add_argument("--data", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to YOLO dataset YAML.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO checkpoint, e.g. yolov8n.pt, yolov8s.pt, yolo11n.pt.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "train", help="Ultralytics project dir.")
    parser.add_argument("--name", default="human_car_yolo", help="Run name.")
    parser.add_argument("--device", default=None, help="Device override, e.g. 0, cpu, cuda:0.")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted Ultralytics run.")
    return parser.parse_args()


def warn_if_cpu(device: str | None) -> None:
    """Print a helpful warning when CUDA is unavailable."""
    if device and device.lower() != "cpu":
        return

    try:
        import torch

        if torch.cuda.is_available():
            return
    except Exception:
        pass

    print(
        "Warning: CUDA was not detected or device=cpu was selected. "
        "Training will run on CPU and may be slow; consider Colab/GPU for the full 50 epochs."
    )


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    project_dir = args.project.resolve()

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_path}\n"
            "Run src\\convert_visdrone_to_yolo.py before training."
        )

    ensure_dir(project_dir)
    warn_if_cpu(args.device)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Install dependencies first: pip install -r requirements.txt") from exc

    # YOLO is a practical fit for drone imagery because it is fast enough for
    # demo-time inference, supports transfer learning, and has mature training,
    # validation, visualization, and tracking utilities in one framework.
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(project_dir),
        "name": args.name,
        "workers": args.workers,
        "patience": args.patience,
        "seed": args.seed,
        "resume": args.resume,
        "cos_lr": True,
        "close_mosaic": 10,
        "hsv_h": 0.015,
        "hsv_s": 0.70,
        "hsv_v": 0.40,
        "degrees": 5.0,
        "translate": 0.10,
        "scale": 0.50,
        "fliplr": 0.50,
        "mosaic": 1.0,
        "mixup": 0.05,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", project_dir / args.name))
    best_weights = save_dir / "weights" / "best.pt"
    print(f"Training results saved to: {save_dir}")
    print(f"Best weights expected at: {best_weights}")


if __name__ == "__main__":
    main()

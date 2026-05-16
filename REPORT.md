# Drone Human Detection & Counting Report

## Dataset Understanding

The project uses the VisDrone detection dataset from `D:\Antlings\archive\VisDrone_Dataset`. VisDrone contains drone/aerial images with objects captured at varied altitude, angle, density, and lighting. The original dataset has multiple object classes, but this assessment converts it into a focused 2-class detection task:

- `0: human` from pedestrian and people/person categories.
- `1: car` from the car category only.

Other categories are ignored during conversion.

## Dataset Structure

Expected source structure:

```text
VisDrone2019-DET-train\images
VisDrone2019-DET-train\annotations or labels
VisDrone2019-DET-val\images
VisDrone2019-DET-val\annotations or labels
VisDrone2019-DET-test-dev\images
VisDrone2019-DET-test-dev\annotations or labels
```

Converted YOLO structure:

```text
D:\Antlings\data\visdrone_human_car\images\train
D:\Antlings\data\visdrone_human_car\images\val
D:\Antlings\data\visdrone_human_car\images\test
D:\Antlings\data\visdrone_human_car\labels\train
D:\Antlings\data\visdrone_human_car\labels\val
D:\Antlings\data\visdrone_human_car\labels\test
```

The converter is tolerant of archives that use `labels` instead of raw `annotations`.

## Preprocessing and Augmentation

Preprocessing converts VisDrone boxes into normalized YOLO format:

```text
class_id x_center y_center width height
```

Invalid boxes, ignored regions, non-human/car classes, zero-area boxes, and fully out-of-frame boxes are excluded. Partially out-of-frame boxes are clipped to image boundaries before normalization.

Training uses YOLO augmentations suitable for aerial images:

- HSV color jitter for lighting variation.
- Small rotations and translations.
- Scale augmentation for altitude/size variation.
- Horizontal flips.
- Mosaic and light mixup to improve robustness in dense scenes.

## Challenges in Drone/Aerial Images

Drone imagery is difficult because target objects are often small, crowded, partially occluded, and captured from unusual viewpoints. Humans may occupy only a tiny fraction of the image. Cars are usually easier than humans because they are larger and more rigid, but dense traffic can still cause overlapping boxes and missed detections.

## Model Choice

Ultralytics YOLO is used because it provides a practical end-to-end detection workflow: transfer learning, augmentation, validation, inference visualization, and optional tracking. The default model is `yolov8n.pt` because it is lightweight enough for Colab or modest GPUs. Larger models such as `yolov8s.pt` or `yolo11n.pt` can be used if hardware allows.

## Training Approach

The training script fine-tunes YOLO on the converted 2-class dataset using:

```powershell
python src\train.py --data "D:\Antlings\configs\dataset.yaml" --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --project "D:\Antlings\runs\train" --name human_car_yolo
```

The best checkpoint is saved at:

```text
D:\Antlings\runs\train\human_car_yolo\weights\best.pt
```

If training on CPU, the script warns that training may be slow and recommends GPU/Colab.

## Inference and Counting Logic

The inference script runs YOLO on a single image, folder, or video. It filters detections to human and car classes, draws bounding boxes, and counts detections by class.

Human count logic:

```text
human_count = number of detections where class_name == "human"
```

Each output image/video displays:

```text
Humans: N  Cars: M
```

The script saves:

- Annotated images/videos in `outputs\predictions`.
- `predictions.csv` with class, confidence, and box coordinates.
- `counts.csv` with per-image or per-frame human and car counts.

## Evaluation Results

Run evaluation with:

```powershell
python src\evaluate.py --weights "D:\Antlings\runs\train\human_car_yolo\weights\best.pt" --data "D:\Antlings\configs\dataset.yaml" --output-dir "D:\Antlings\outputs\metrics"
```

After training, paste precision/recall/mAP/FPS here:

| Metric | Value |
|---|---:|
| Precision | After training, paste here |
| Recall | After training, paste here |
| mAP50 | After training, paste here |
| mAP50-95 | After training, paste here |
| FPS | After training, paste here |

## Strengths

- Complete pipeline from dataset conversion to evaluation.
- Uses a simple 2-class mapping aligned with the assessment goal.
- Supports both raw VisDrone annotations and YOLO-style VisDrone archives.
- Produces visual outputs and CSV files suitable for demo and analysis.
- Uses pathlib, argparse, type hints, and readable functions.

## Limitations

- Small humans in aerial scenes may be missed.
- Human count is detection-based, so false positives and false negatives directly affect counts.
- Occlusion and dense crowds can reduce recall.
- Test challenge images may not include labels, so quantitative evaluation should use the validation split.
- Training time and final accuracy depend heavily on GPU availability and chosen YOLO model size.

## Future Improvements

- Train a larger YOLO model and compare against `yolov8n.pt`.
- Tune confidence and IoU thresholds for counting accuracy.
- Add small-object-focused augmentations or higher image size training.
- Evaluate per-class confusion and inspect failure cases.
- Add a lightweight web or notebook demo for side-by-side comparisons.

## Optional Tracking Notes

`src\track.py` uses Ultralytics tracking with ByteTrack or BoT-SORT. Tracking is useful for video demos because it adds object IDs and enables per-frame counts. It is not a substitute for detection quality: if the detector misses a human, the tracker usually cannot recover it reliably.

Example:

```powershell
python src\track.py --weights "D:\Antlings\runs\train\human_car_yolo\weights\best.pt" --source "D:\Antlings\demo_video.mp4" --output-dir "D:\Antlings\outputs\tracking" --tracker bytetrack.yaml
```

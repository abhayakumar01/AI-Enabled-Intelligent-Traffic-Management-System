"""Build a vehicle dataset that includes auto-rickshaws and small trucks (SCV/LCV).

Workflow
--------
1. extract : cut frames out of your traffic videos
       python prepare_vehicle_dataset.py extract --videos videos --every 15
2. prelabel: let the COCO yolov8s model draw boxes for car/bike/bus/truck/bicycle
       python prepare_vehicle_dataset.py prelabel
3. (manual) open datasets/vehicle/raw in CVAT / Roboflow / LabelImg, then
       - add boxes for every auto_rickshaw
       (COCO calls autos car/motorcycle/truck, so those pre-labels are WRONG until you fix them)
       - delete wrong boxes
4. split   : split by video (no frame leakage) into train/val
       python prepare_vehicle_dataset.py split
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets" / "vehicle" / "raw"
OUT = ROOT / "datasets" / "vehicle"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}

# Must match vehicle_dataset.yaml
VEHICLE_CLASSES = ["car", "motorcycle", "auto_rickshaw", "truck", "bus", "bicycle"]
# COCO id -> our id.  COCO has NO auto-rickshaw class.
COCO_TO_OURS = {2: 0, 3: 1, 7: 3, 5: 4, 1: 5}


def extract(videos: Path, every: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    files = [v for v in sorted(videos.iterdir()) if v.suffix.lower() in VIDEO_EXT]
    if not files:
        raise FileNotFoundError(f"No videos found in {videos}")
    total = 0
    for video in files:
        cap = cv2.VideoCapture(str(video))
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                name = f"{video.stem.replace(' ', '_')}_f{index:06d}.jpg"
                cv2.imwrite(str(RAW / name), frame)
                total += 1
            index += 1
        cap.release()
    print(f"Saved {total} frames to {RAW}")


def prelabel(model_path: str, conf: float) -> None:
    from ultralytics import YOLO

    model = YOLO(model_path)
    images = [p for p in sorted(RAW.iterdir()) if p.suffix.lower() in IMAGE_EXT]
    if not images:
        raise FileNotFoundError(f"No images in {RAW}. Run the extract step first.")
    for image in images:
        label_path = image.with_suffix(".txt")
        if label_path.exists():  # never overwrite hand-corrected labels
            continue
        result = model.predict(str(image), conf=conf, classes=list(COCO_TO_OURS), verbose=False)[0]
        lines = []
        for cls, box in zip(result.boxes.cls.int().tolist(), result.boxes.xywhn.tolist()):
            x, y, w, h = box
            lines.append(f"{COCO_TO_OURS[cls]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Pre-labelled {len(images)} images. Now review them and add auto_rickshaw boxes.")
    print("Class ids: " + ", ".join(f"{i}={n}" for i, n in enumerate(VEHICLE_CLASSES)))


def split(val_fraction: float, seed: int) -> None:
    images = [p for p in sorted(RAW.iterdir()) if p.suffix.lower() in IMAGE_EXT]
    if not images:
        raise FileNotFoundError(f"No images in {RAW}")

    groups: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        groups[image.stem.rsplit("_f", 1)[0]].append(image)

    train, val = [], []
    if len(groups) >= 2:
        names = sorted(groups)
        random.Random(seed).shuffle(names)
        n_val = max(1, round(len(names) * val_fraction))
        val_names = set(names[:n_val])
        for name, items in groups.items():
            (val if name in val_names else train).extend(items)
    else:  # one video only: last block of frames is validation, so neighbours do not leak
        only = next(iter(groups.values()))
        cut = int(len(only) * (1 - val_fraction))
        train, val = only[:cut], only[cut:]

    for split_name, items in (("train", train), ("val", val)):
        image_dir = OUT / "images" / split_name
        label_dir = OUT / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image in items:
            shutil.copy2(image, image_dir / image.name)
            label = image.with_suffix(".txt")
            target = label_dir / label.name
            if label.exists():
                shutil.copy2(label, target)
            else:
                target.write_text("", encoding="utf-8")
    print(f"train: {len(train)} images, val: {len(val)} images")
    counts = defaultdict(int)
    for label in (OUT / "labels").rglob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
    for index, name in enumerate(VEHICLE_CLASSES):
        print(f"  {name:14s} boxes: {counts.get(index, 0)}")
    print("Aim for 500+ boxes for auto_rickshaw before training.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--videos", default="videos")
    p.add_argument("--every", type=int, default=15, help="keep every Nth frame")
    p = sub.add_parser("prelabel")
    p.add_argument("--model", default=str(ROOT / "yolov8s.pt"))
    p.add_argument("--conf", type=float, default=0.30)
    p = sub.add_parser("split")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.command == "extract":
        extract(Path(args.videos), args.every)
    elif args.command == "prelabel":
        prelabel(args.model, args.conf)
    else:
        split(args.val_fraction, args.seed)


if __name__ == "__main__":
    main()
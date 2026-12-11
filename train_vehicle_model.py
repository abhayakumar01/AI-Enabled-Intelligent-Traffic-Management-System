"""Fine-tune YOLOv8s on the vehicle dataset (car, motorcycle, auto_rickshaw, truck, bus, bicycle).

    python train_vehicle_model.py --epochs 100 --imgsz 960 --batch 8 --device 0

Copies the best checkpoint to vehicle_best.pt.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def validate_dataset(dataset_root: Path) -> None:
    problems = []
    for split in ("train", "val"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        images = [p for p in image_dir.glob("*") if p.is_file()] if image_dir.exists() else []
        labels = [p for p in label_dir.glob("*.txt") if p.is_file()] if label_dir.exists() else []
        if not images:
            problems.append(f"no images in {image_dir}")
        if not labels:
            problems.append(f"no label files in {label_dir}")
        print(f"{split}: {len(images)} images, {len(labels)} label files")
    if problems:
        raise FileNotFoundError(
            "Dataset problems (run prepare_vehicle_dataset.py / merge_rickshaw_dataset.py first):\n" + "\n".join(problems)
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "vehicle_dataset.yaml"))
    parser.add_argument("--dataset-root", default=str(ROOT / "datasets" / "vehicle"))
    parser.add_argument("--model", default="yolov8s.pt", help="start from COCO weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960, help="960+ helps small/far vehicles")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    parser.add_argument("--workers", type=int, default=2, help="data-loader workers; use 0-2 on Windows/low RAM")
    parser.add_argument("--freeze", type=int, default=0, help="freeze first N layers (10 = backbone) for faster, lighter training")
    parser.add_argument("--cache", default="False", help="False, ram or disk")
    parser.add_argument("--fraction", type=float, default=1.0, help="use only this fraction of the training set (e.g. 0.5)")
    args = parser.parse_args()

    validate_dataset(Path(args.dataset_root))

    model = YOLO(args.model)
    kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(ROOT / "runs" / "vehicle"),
        name="yolov8s_vehicle",
        workers=args.workers,
        freeze=args.freeze if args.freeze > 0 else None,
        cache=False if args.cache == "False" else args.cache,
        fraction=args.fraction,
        patience=25,
        pretrained=True,
        plots=True,
        # Traffic-camera friendly augmentation
        mosaic=1.0,
        scale=0.5,
        degrees=0.0,
        fliplr=0.5,
        hsv_v=0.4,
    )
    if args.device:
        kwargs["device"] = args.device
    model.train(**kwargs)

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    shutil.copy2(best, ROOT / "vehicle_best.pt")
    print(f"Copied {best} -> {ROOT / 'vehicle_best.pt'}")

    metrics = YOLO(str(best)).val(data=args.data, imgsz=args.imgsz, plots=True)
    print("\nPer-class results (watch auto_rickshaw):")
    for position, class_id in enumerate(metrics.box.ap_class_index):
        print(f"  {metrics.names[int(class_id)]:14s} AP50={metrics.box.ap50[position]:.3f}  AP50-95={metrics.box.ap[position]:.3f}")
    print(f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
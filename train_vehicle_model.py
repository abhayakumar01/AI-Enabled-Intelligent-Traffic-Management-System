# from __future__ import annotations

# import argparse
# import shutil
# import tempfile
# from pathlib import Path

# import yaml
# from ultralytics import YOLO


# PROJECT_ROOT = Path(__file__).resolve().parent
# ROOT_MODEL_PATH = PROJECT_ROOT / "vehicle_best.pt"
# PROJECT_RUNS_ROOT = PROJECT_ROOT / "runs" / "vehicles"
# IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# def validate_dataset(dataset_root: Path) -> None:
#     required = [
#         dataset_root / "images" / "train",
#         dataset_root / "images" / "val",
#         dataset_root / "labels" / "train",
#         dataset_root / "labels" / "val",
#     ]
#     missing = [str(path) for path in required if not path.is_dir()]
#     if missing:
#         raise FileNotFoundError(
#             "Dataset is missing required YOLO folders:\n" + "\n".join(missing)
#         )

#     for split in ("train", "val"):
#         image_dir = dataset_root / "images" / split
#         label_dir = dataset_root / "labels" / split
#         images = [
#             path for path in image_dir.iterdir()
#             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
#         ]
#         labels = list(label_dir.glob("*.txt"))
#         if not images:
#             raise FileNotFoundError(f"No images found in {image_dir}")
#         if not labels:
#             raise FileNotFoundError(f"No YOLO label files found in {label_dir}")


# def copy_best_model(best_model: Path) -> Path:
#     if not best_model.is_file():
#         raise FileNotFoundError(f"Training did not produce a model at {best_model}")
#     shutil.copy2(best_model, ROOT_MODEL_PATH)
#     print(f"Copied trained model to {ROOT_MODEL_PATH}")
#     return ROOT_MODEL_PATH


# def main() -> None:
#     parser = argparse.ArgumentParser(description="Train the Indian-traffic vehicle detector.")
#     parser.add_argument("--data", default=str(PROJECT_ROOT / "vehicle_dataset.yaml"))
#     parser.add_argument(
#         "--dataset-root",
#         default=str(PROJECT_ROOT / "datasets" / "vehicles"),
#         help="Dataset folder containing images/train, images/val, labels/train, and labels/val.",
#     )
#     parser.add_argument("--model", default="yolov8s.pt")
#     parser.add_argument("--epochs", type=int, default=100)
#     parser.add_argument("--imgsz", type=int, default=960)
#     parser.add_argument("--batch", type=int, default=8)
#     parser.add_argument("--device", default=None, help="Use 0 for CUDA or cpu.")
#     args = parser.parse_args()

#     data_path = Path(args.data).resolve()
#     if not data_path.is_file():
#         raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
#     dataset_root = Path(args.dataset_root).resolve()
#     validate_dataset(dataset_root)

#     model = YOLO(args.model)
#     dataset_config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
#     dataset_config["path"] = str(dataset_root)
#     dataset_config["train"] = "images/train"
#     dataset_config["val"] = "images/val"
#     if dataset_config.get("test"):
#         dataset_config["test"] = "images/test"
# #
#     train_kwargs = {
#         "epochs": args.epochs,
#         "imgsz": args.imgsz,
#         "batch": args.batch,
#         "project": str(PROJECT_RUNS_ROOT),
#         "name": "yolov8s_vehicles",
#         "patience": 25,
#         "pretrained": True,
#         "plots": True,
#     }
#     if args.device:
#         train_kwargs["device"] = args.device
#     with tempfile.TemporaryDirectory(prefix="vehicle-yolo-") as temp_dir:
#         runtime_data_path = Path(temp_dir) / "vehicle_dataset.yaml"
#         runtime_data_path.write_text(
#             yaml.safe_dump(dataset_config, sort_keys=False),
#             encoding="utf-8",
#         )
#         model.train(data=str(runtime_data_path), **train_kwargs)
#         copy_best_model(Path(model.trainer.best))
#     print("Training complete. The dashboard will use vehicle_best.pt automatically.")


# if __name__ == "__main__":
#     main()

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
    for split in ("train", "val"):
        images = list((dataset_root / "images" / split).glob("*"))
        labels = list((dataset_root / "labels" / split).glob("*.txt"))
        if not images or not labels:
            raise FileNotFoundError(
                f"Missing images/labels in {dataset_root}/{split}. Run prepare_vehicle_dataset.py first."
            )
        print(f"{split}: {len(images)} images, {len(labels)} label files")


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
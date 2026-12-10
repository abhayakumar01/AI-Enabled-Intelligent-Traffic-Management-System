# """Merge the Roboflow 'rickshaw' dataset (single class) into datasets/vehicle.

# Why pseudo-labels?
#     The Roboflow set only labels rickshaws. If you train on it as-is, every car,
#     bus and bike in those images is an UNLABELLED object, so the model learns
#     "cars are background" and your car/bus/truck accuracy drops.
#     This script adds car/motorcycle/truck/bus/bicycle boxes from the COCO yolov8s
#     model and removes any COCO box that overlaps a rickshaw (COCO often calls an
#     auto a car, motorcycle or truck).

# Usage
#     1. On Roboflow: Download Dataset -> format "YOLOv8" -> unzip, e.g. to rickshaw_roboflow/
#     2. python merge_rickshaw_dataset.py --source rickshaw_roboflow
#     3. Open a sample of datasets/vehicle/images/train/rk_* with the labels and check them.
#     4. python train_vehicle_model.py

# Class ids must match vehicle_dataset.yaml (auto_rickshaw = 2).
# """
# from __future__ import annotations

# import argparse
# import shutil
# from pathlib import Path

# import yaml

# ROOT = Path(__file__).resolve().parent
# OUT = ROOT / "datasets" / "vehicle"
# IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# AUTO_ID = 2
# # COCO id -> our id (see vehicle_dataset.yaml)
# COCO_TO_OURS = {2: 0, 3: 1, 7: 4, 5: 5, 1: 6}
# SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


# def iou(a, b) -> float:
#     ax1, ay1, ax2, ay2 = a
#     bx1, by1, bx2, by2 = b
#     iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
#     ih = max(0.0, min(ay2, by2) - max(ay1, by1))
#     inter = iw * ih
#     union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
#     return inter / union if union > 0 else 0.0


# def xywh_to_xyxy(x, y, w, h):
#     return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


# def read_rickshaw_boxes(label_path: Path, rickshaw_ids: set[int]) -> list[tuple[float, float, float, float]]:
#     """Return normalised (x, y, w, h) for rickshaw lines. Polygons are converted to boxes."""
#     boxes = []
#     if not label_path.exists():
#         return boxes
#     for line in label_path.read_text(encoding="utf-8").splitlines():
#         parts = line.split()
#         if len(parts) < 5 or int(float(parts[0])) not in rickshaw_ids:
#             continue
#         values = [float(v) for v in parts[1:]]
#         if len(values) == 4:
#             x, y, w, h = values
#         else:  # segmentation polygon: x1 y1 x2 y2 ...
#             xs, ys = values[0::2], values[1::2]
#             x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
#             x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
#         boxes.append((x, y, w, h))
#     return boxes


# def find_rickshaw_ids(source: Path) -> set[int]:
#     data_yaml = next(iter(source.glob("data.yaml")), None)
#     if data_yaml is None:
#         print("No data.yaml found; assuming every class id in the labels is a rickshaw.")
#         return set(range(100))
#     names = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("names", [])
#     items = names.items() if isinstance(names, dict) else enumerate(names)
#     print("Source classes:", dict(items))
#     ids = {int(i) for i, n in (names.items() if isinstance(names, dict) else enumerate(names))
#            if any(key in str(n).lower() for key in ("rickshaw", "auto", "cng", "tuk"))}
#     if not ids:
#         raise SystemExit("No class with 'rickshaw'/'auto'/'cng'/'tuk' in its name. Edit find_rickshaw_ids().")
#     print("Using source class ids as auto_rickshaw:", sorted(ids))
#     return ids


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--source", required=True, help="Unzipped Roboflow YOLOv8 export folder")
#     parser.add_argument("--coco-model", default=str(ROOT / "yolov8s.pt"))
#     parser.add_argument("--conf", type=float, default=0.35, help="COCO pseudo-label confidence")
#     parser.add_argument("--overlap", type=float, default=0.30, help="drop COCO boxes overlapping a rickshaw by this IoU")
#     parser.add_argument("--no-pseudo", action="store_true", help="skip COCO pseudo-labelling (not recommended)")
#     args = parser.parse_args()

#     source = Path(args.source)
#     rickshaw_ids = find_rickshaw_ids(source)

#     model = None
#     if not args.no_pseudo:
#         from ultralytics import YOLO
#         model = YOLO(args.coco_model)

#     totals = {"images": 0, "rickshaw": 0, "pseudo": 0, "dropped": 0}
#     for source_split, target_split in SPLITS.items():
#         image_dir = source / source_split / "images"
#         label_dir = source / source_split / "labels"
#         if not image_dir.exists():
#             continue
#         out_images = OUT / "images" / target_split
#         out_labels = OUT / "labels" / target_split
#         out_images.mkdir(parents=True, exist_ok=True)
#         out_labels.mkdir(parents=True, exist_ok=True)

#         for image in sorted(image_dir.iterdir()):
#             if image.suffix.lower() not in IMAGE_EXT:
#                 continue
#             rickshaws = read_rickshaw_boxes(label_dir / f"{image.stem}.txt", rickshaw_ids)
#             lines = [f"{AUTO_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in rickshaws]
#             totals["rickshaw"] += len(rickshaws)

#             if model is not None:
#                 result = model.predict(str(image), conf=args.conf, classes=list(COCO_TO_OURS), verbose=False)[0]
#                 for cls, (x, y, w, h) in zip(result.boxes.cls.int().tolist(), result.boxes.xywhn.tolist()):
#                     box = xywh_to_xyxy(x, y, w, h)
#                     if any(iou(box, xywh_to_xyxy(*r)) >= args.overlap for r in rickshaws):
#                         totals["dropped"] += 1
#                         continue
#                     lines.append(f"{COCO_TO_OURS[cls]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
#                     totals["pseudo"] += 1

#             name = f"rk_{image.name}"
#             shutil.copy2(image, out_images / name)
#             (out_labels / f"rk_{image.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
#             totals["images"] += 1

#     print(f"Merged {totals['images']} images | rickshaw boxes: {totals['rickshaw']} | "
#           f"pseudo-labelled other vehicles: {totals['pseudo']} | COCO boxes dropped (overlapped a rickshaw): {totals['dropped']}")
#     print("Spot-check some rk_* images before training. Note: Ultralytics 'test' images are in images/test (held out).")


# if __name__ == "__main__":
#     main()

"""Merge the Roboflow 'rickshaw' dataset (single class) into datasets/vehicle.

Why pseudo-labels?
    The Roboflow set only labels rickshaws. If you train on it as-is, every car,
    bus and bike in those images is an UNLABELLED object, so the model learns
    "cars are background" and your car/bus/truck accuracy drops.
    This script adds car/motorcycle/truck/bus/bicycle boxes from the COCO yolov8s
    model and removes any COCO box that overlaps a rickshaw (COCO often calls an
    auto a car, motorcycle or truck).

Usage
    1. On Roboflow: Download Dataset -> format "YOLOv8" -> unzip, e.g. to rickshaw_roboflow/
    2. python merge_rickshaw_dataset.py --source rickshaw_roboflow
    3. Open a sample of datasets/vehicle/images/train/rk_* with the labels and check them.
    4. python train_vehicle_model.py

Class ids must match vehicle_dataset.yaml (auto_rickshaw = 2).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "datasets" / "vehicle"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUTO_ID = 2
# COCO id -> our id (see vehicle_dataset.yaml)
COCO_TO_OURS = {2: 0, 3: 1, 7: 3, 5: 4, 1: 5}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(x, y, w, h):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def read_rickshaw_boxes(label_path: Path, rickshaw_ids: set[int]) -> list[tuple[float, float, float, float]]:
    """Return normalised (x, y, w, h) for rickshaw lines. Polygons are converted to boxes."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) not in rickshaw_ids:
            continue
        values = [float(v) for v in parts[1:]]
        if len(values) == 4:
            x, y, w, h = values
        else:  # segmentation polygon: x1 y1 x2 y2 ...
            xs, ys = values[0::2], values[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        boxes.append((x, y, w, h))
    return boxes


def find_rickshaw_ids(source: Path) -> set[int]:
    data_yaml = next(iter(source.glob("data.yaml")), None)
    if data_yaml is None:
        print("No data.yaml found; assuming every class id in the labels is a rickshaw.")
        return set(range(100))
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("names", [])
    items = names.items() if isinstance(names, dict) else enumerate(names)
    print("Source classes:", dict(items))
    ids = {int(i) for i, n in (names.items() if isinstance(names, dict) else enumerate(names))
           if any(key in str(n).lower() for key in ("rickshaw", "auto", "cng", "tuk"))}
    if not ids:
        raise SystemExit("No class with 'rickshaw'/'auto'/'cng'/'tuk' in its name. Edit find_rickshaw_ids().")
    print("Using source class ids as auto_rickshaw:", sorted(ids))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Unzipped Roboflow YOLOv8 export folder")
    parser.add_argument("--coco-model", default=str(ROOT / "yolov8s.pt"))
    parser.add_argument("--conf", type=float, default=0.35, help="COCO pseudo-label confidence")
    parser.add_argument("--overlap", type=float, default=0.30, help="drop COCO boxes overlapping a rickshaw by this IoU")
    parser.add_argument("--no-pseudo", action="store_true", help="skip COCO pseudo-labelling (not recommended)")
    args = parser.parse_args()

    source = Path(args.source)
    rickshaw_ids = find_rickshaw_ids(source)

    model = None
    if not args.no_pseudo:
        from ultralytics import YOLO
        model = YOLO(args.coco_model)

    totals = {"images": 0, "rickshaw": 0, "pseudo": 0, "dropped": 0}
    for source_split, target_split in SPLITS.items():
        image_dir = source / source_split / "images"
        label_dir = source / source_split / "labels"
        if not image_dir.exists():
            continue
        out_images = OUT / "images" / target_split
        out_labels = OUT / "labels" / target_split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXT:
                continue
            rickshaws = read_rickshaw_boxes(label_dir / f"{image.stem}.txt", rickshaw_ids)
            lines = [f"{AUTO_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in rickshaws]
            totals["rickshaw"] += len(rickshaws)

            if model is not None:
                result = model.predict(str(image), conf=args.conf, classes=list(COCO_TO_OURS), verbose=False)[0]
                for cls, (x, y, w, h) in zip(result.boxes.cls.int().tolist(), result.boxes.xywhn.tolist()):
                    box = xywh_to_xyxy(x, y, w, h)
                    if any(iou(box, xywh_to_xyxy(*r)) >= args.overlap for r in rickshaws):
                        totals["dropped"] += 1
                        continue
                    lines.append(f"{COCO_TO_OURS[cls]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
                    totals["pseudo"] += 1

            name = f"rk_{image.name}"
            shutil.copy2(image, out_images / name)
            (out_labels / f"rk_{image.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            totals["images"] += 1

    print(f"Merged {totals['images']} images | rickshaw boxes: {totals['rickshaw']} | "
          f"pseudo-labelled other vehicles: {totals['pseudo']} | COCO boxes dropped (overlapped a rickshaw): {totals['dropped']}")
    print("Spot-check some rk_* images before training. Note: Ultralytics 'test' images are in images/test (held out).")


if __name__ == "__main__":
    main()
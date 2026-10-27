from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
DATASET_ROOT = ROOT / "datasets" / "accident"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def copy_images(split: str) -> None:
    src_dir = DATA_ROOT / split
    images_dir = DATASET_ROOT / "images" / split
    labels_dir = DATASET_ROOT / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        raise FileNotFoundError(f"Source split not found: {src_dir}")

    for class_dir in ["Accident", "Non Accident"]:
        class_path = src_dir / class_dir
        if not class_path.exists():
            continue
        for image_path in sorted(class_path.iterdir()):
            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            target_image = images_dir / image_path.name
            shutil.copy2(image_path, target_image)

            if class_dir == "Accident":
                label_path = labels_dir / (image_path.stem + ".txt")
                label_path.write_text("1 0.5 0.5 1.0 1.0\n", encoding="utf-8")


def main() -> None:
    for split in ["train", "val"]:
        copy_images(split)
    print(f"Prepared YOLO detection dataset at {DATASET_ROOT}")
    print("Accident images were labeled as full-frame detections.")
    print("Non-accident images were copied without labels so they act as negatives.")


if __name__ == "__main__":
    main()

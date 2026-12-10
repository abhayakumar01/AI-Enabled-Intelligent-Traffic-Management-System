"""Draw YOLO labels on random images so you can check them by eye.

    python preview_labels.py --split train --prefix rk_ --count 20

Output goes to datasets/vehicle/preview/ - open the images and look for
missing autos, wrong class names and boxes on the wrong object.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "vehicle"
COLORS = [(0, 200, 0), (255, 160, 0), (0, 0, 255), (200, 0, 200), (0, 200, 200), (120, 120, 120)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--prefix", default="", help="only images starting with this, e.g. rk_")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--yaml", default=str(ROOT / "vehicle_dataset.yaml"))
    args = parser.parse_args()

    names = yaml.safe_load(Path(args.yaml).read_text(encoding="utf-8"))["names"]
    images = [p for p in (DATA / "images" / args.split).iterdir() if p.name.startswith(args.prefix)]
    random.shuffle(images)
    out = DATA / "preview"
    out.mkdir(exist_ok=True)

    for image_path in images[: args.count]:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        label_path = DATA / "labels" / args.split / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:])
                x1, y1 = int((x - w / 2) * width), int((y - h / 2) * height)
                x2, y2 = int((x + w / 2) * width), int((y + h / 2) * height)
                color = COLORS[cls % len(COLORS)]
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(image, names[cls], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(str(out / image_path.name), image)
    print(f"Saved previews to {out}")


if __name__ == "__main__":
    main()
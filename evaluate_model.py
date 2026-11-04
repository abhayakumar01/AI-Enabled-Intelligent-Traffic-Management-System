from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "accident_dataset.yaml"
MODEL_FALLBACK = ROOT / "yolov8s.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the YOLO accident detector and save a confusion-matrix report.")
    parser.add_argument("--model", default=str(ROOT / "accident_best.pt"), help="Path to custom model. Falls back to yolov8s.pt when the file is missing.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset YAML path, usually accident_dataset.yaml.")
    parser.add_argument("--dataset-root", default=None, help="Optional dataset root containing images/train, images/val, labels/train, labels/val.")
    parser.add_argument("--project", default="runs/evaluation", help="YOLO project folder for evaluation artifacts.")
    parser.add_argument("--name", default="accident_eval", help="Run name for YOLO evaluation artifacts.")
    parser.add_argument("--imgsz", type=int, default=960, help="Validation image size passed to YOLO.")
    parser.add_argument("--batch", type=int, default=8, help="Validation batch size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for validation predictions.")
    parser.add_argument("--device", default=None, help="Use 0 for CUDA or cpu.")
    parser.add_argument("--verbose", action="store_true", help="Print verbose YOLO validation output.")
    return parser.parse_args()


def choose_model(model_arg: str) -> Path:
    candidate = Path(model_arg).resolve()
    if candidate.exists():
        return candidate
    if (ROOT / "accident_best.pt").exists():
        return ROOT / "accident_best.pt"
    fallback = MODEL_FALLBACK
    if fallback.exists():
        return fallback
    raise FileNotFoundError("No accident model found. Add accident_best.pt or keep yolov8s.pt in the project root.")


def class_names_from_yaml(data_path: Path) -> list[str]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    with data_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    names = data.get("names", [])
    if isinstance(names, dict):
        ordered = [names[str(idx)] for idx in sorted(int(k) for k in names.keys())]
        return ordered
    if isinstance(names, list):
        return [str(name) for name in names]
    return [f"class_{i}" for i in range(6)]


def validate_dataset(dataset_root: Path | None, data_path: Path) -> None:
    if dataset_root is None:
        dataset_root = data_path.parent / "datasets" / "accident"
    required = [
        dataset_root / "images" / "train",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Dataset is missing required YOLO folders:\n" + "\n".join(missing)
        )


def print_confusion_matrix_summary(confusion_matrix: object, class_names: list[str], output_dir: Path) -> None:
    print("\nConfusion matrix summary")
    print("=" * 80)
    print("Confusion matrix image: ", output_dir / "confusion_matrix.png")
    if hasattr(confusion_matrix, "matrix"):
        matrix = confusion_matrix.matrix
    elif hasattr(confusion_matrix, "np"):
        matrix = confusion_matrix.np()
    elif isinstance(confusion_matrix, (list, tuple)):
        matrix = confusion_matrix
    else:
        matrix = None

    if isinstance(matrix, object) and hasattr(matrix, "tolist"):
        matrix = matrix.tolist()

    if matrix is not None:
        print("Class confusion matrix (rows=true, columns=predicted):")
        try:
            import numpy as np
            print(np.array(matrix).astype(int))
        except Exception:
            print(matrix)

    print("Class order:", ", ".join(class_names))
    print("Interpretation guide:")
    print("  - Diagonal values are correct detections.")
    print("  - Off-diagonal values are errors where the model confused one object class for another.")
    print("  - Strong diagonal dominance suggests the model is usable in a controlled field dataset.")
    print("  - High off-diagonal values between accident and vehicle classes indicate a need for more labeled road scenarios.")


def print_model_quality_detail(metrics: object, class_names: list[str]) -> None:
    print("\nModel quality detail")
    print("=" * 80)

    def metric_value(name: str):
        for attr in (name, f"{name}50", f"{name}_50"):
            if hasattr(metrics, attr):
                return getattr(metrics, attr)
        return None

    print("YOLO metrics object:", type(metrics).__name__)
    print("Per-class guidance:")
    print("  Good class = high precision and high recall with a strong diagonal in the confusion matrix.")
    print("  Bad class = weak recall, low precision, and many false positives/false negatives.")

    for idx, cls in enumerate(class_names):
        print(f"  - {cls}: review class-specific precision/recall and off-diagonal entries for that row/column.")

    # print every commonly supported metric if present
    metrics_map = {
        "Precision": getattr(metrics, "precision", None),
        "Recall": getattr(metrics, "recall", None),
        "mAP50": getattr(metrics, "map50", None),
        "mAP50-95": getattr(metrics, "map", None),
        "F1": getattr(metrics, "f1", None),
    }
    for name, value in metrics_map.items():
        if value is not None:
            print(f"{name}: {value}")


def main() -> None:
    args = parse_args()
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    dataset_root = Path(args.dataset_root).resolve() if args.dataset_root else None
    validate_dataset(dataset_root, data_path)

    model_path = choose_model(args.model)
    class_names = class_names_from_yaml(data_path)

    output_dir = ROOT / args.project
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    print(f"Evaluating model: {model_path}")
    print(f"Dataset: {data_path}")
    print(f"Classes: {', '.join(class_names)}")

    # Use YOLO validation to create the confusion matrix image and JSON summaries.
    val_kwargs = {
        "data": str(data_path),
        "project": str(output_dir.parent),
        "name": args.name,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": args.conf,
        "save_json": True,
        "plots": True,
        "verbose": args.verbose,
    }
    if args.device:
        val_kwargs["device"] = args.device

    metrics = model.val(**val_kwargs)

    # Persist common metric details in a JSON-friendly summary.
    summary_path = output_dir / "evaluation_summary.json"
    report = {
        "model": str(model_path),
        "dataset": str(data_path),
        "classes": class_names,
        "model_type": "YOLOv8",
        "summary": {}
    }

    # Build a best-effort metrics extraction for readability in the CLI.
    for key in ("precision", "recall", "map50", "map"):
        if hasattr(metrics, key):
            report["summary"][key] = str(getattr(metrics, key))

    if hasattr(metrics, "confusion_matrix"):
        cm = metrics.confusion_matrix
        if hasattr(cm, "matrix"):
            matrix = cm.matrix
        else:
            matrix = cm
        report["summary"]["confusion_matrix"] = matrix.tolist() if hasattr(matrix, "tolist") else matrix

    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_model_quality_detail(metrics, class_names)
    if hasattr(metrics, "confusion_matrix"):
        print_confusion_matrix_summary(metrics.confusion_matrix, class_names, output_dir)
    else:
        print("No confusion matrix object found in metrics. Check the saved confusion matrix image in the run folder.")
        print("Confusion image path is expected at:", output_dir / args.name / "confusion_matrix.png")

    print("\nSaved evaluation summary:", summary_path)


if __name__ == "__main__":
    main()

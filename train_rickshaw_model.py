from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datasets" / "rickshaw"
PROJECT_RUNS_ROOT = PROJECT_ROOT / "runs" / "rickshaw"
ROOT_MODEL_PATH = PROJECT_ROOT / "rickshaw_best.pt"


def download_dataset(version: int) -> Path:
    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set ROBOFLOW_API_KEY or pass --dataset-root with a downloaded YOLOv8 export."
        )

    try:
        from roboflow import Roboflow
    except ImportError as error:
        raise RuntimeError(
            "Roboflow download support is missing. Install requirements.txt first."
        ) from error

    dataset = (
        Roboflow(api_key=api_key)
        .workspace("quidsml")
        .project("rickshaw")
        .version(version)
        .download("yolov8")
    )
    return Path(dataset.location).resolve()


def validate_dataset(data_yaml: Path) -> None:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = config.get("names") if isinstance(config, dict) else None
    class_names = list(names.values()) if isinstance(names, dict) else names
    if not isinstance(class_names, list) or len(class_names) != 1:
        raise ValueError("The Rickshaw dataset must contain exactly one class: rickshaw.")
    if str(class_names[0]).strip().lower() not in {"rickshaw", "auto-rickshaw"}:
        raise ValueError("The dataset's only class must be named rickshaw.")


def copy_best_model(best_model: Path) -> Path:
    if not best_model.is_file():
        raise FileNotFoundError(f"Training did not produce a model at {best_model}")
    shutil.copy2(best_model, ROOT_MODEL_PATH)
    print(f"Copied trained model to {ROOT_MODEL_PATH}")
    return ROOT_MODEL_PATH


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a supplemental rickshaw detector from Roboflow."
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Downloaded YOLOv8 dataset folder containing data.yaml.",
    )
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Use 0 for CUDA or cpu.")
    args = parser.parse_args()

    dataset_root = (
        Path(args.dataset_root).resolve()
        if args.dataset_root
        else DEFAULT_DATASET_ROOT
    )
    if not (dataset_root / "data.yaml").is_file() and not args.dataset_root:
        dataset_root = download_dataset(args.version)
    data_yaml = dataset_root / "data.yaml"
    validate_dataset(data_yaml)

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(PROJECT_RUNS_ROOT),
        "name": "yolov8s_rickshaw",
        "patience": 25,
        "pretrained": True,
        "plots": True,
    }
    if args.device:
        train_kwargs["device"] = args.device
    model.train(**train_kwargs)
    copy_best_model(Path(model.trainer.best))
    print("Training complete. The dashboard will use rickshaw_best.pt alongside its vehicle detector.")


if __name__ == "__main__":
    main()

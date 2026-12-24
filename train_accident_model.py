from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


CLASS_NAMES = ["truck", "accident", "van", "car", "bike", "bus"]
PROJECT_ROOT = Path(__file__).resolve().parent
ROOT_MODEL_PATH = PROJECT_ROOT / "accident_best.pt"
PROJECT_RUNS_ROOT = PROJECT_ROOT / "runs" / "accident"
LEGACY_PROJECT_RUNS_ROOT = PROJECT_ROOT / "runs" / "detect" / "runs" / "accident"


def validate_dataset(dataset_root: Path) -> None:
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

    train_images = list((dataset_root / "images" / "train").glob("*"))
    val_images = list((dataset_root / "images" / "val").glob("*"))
    train_labels = list((dataset_root / "labels" / "train").glob("*"))
    val_labels = list((dataset_root / "labels" / "val").glob("*"))
    if not train_images or not val_images:
        raise FileNotFoundError(
            "Dataset has no image files. Add annotated training and validation images under "
            f"{dataset_root / 'images' / 'train'} and {dataset_root / 'images' / 'val'}"
        )
    if not train_labels or not val_labels:
        raise FileNotFoundError(
            "Dataset has no label files. Add YOLO txt annotation files under "
            f"{dataset_root / 'labels' / 'train'} and {dataset_root / 'labels' / 'val'}"
        )


def find_best_model_path(project_root: Path, run_name: str) -> Path:
    candidate_roots = [
        project_root / "runs" / "accident",
        project_root / "runs" / "detect" / "runs" / "accident",
    ]

    for run_root in candidate_roots:
        exact_path = run_root / run_name / "weights" / "best.pt"
        if exact_path.exists():
            return exact_path

        matching_runs = sorted(
            run_root.glob(f"{run_name}*"),
            key=lambda path: path.stat().st_mtime if path.exists() else 0,
            reverse=True,
        )
        for candidate_dir in matching_runs:
            candidate_path = candidate_dir / "weights" / "best.pt"
            if candidate_path.exists():
                return candidate_path

    return PROJECT_RUNS_ROOT / run_name / "weights" / "best.pt"


def copy_best_model(run_name: str) -> Path:
    best_model = find_best_model_path(PROJECT_ROOT, run_name)
    if not best_model.exists():
        searched_paths = "\n".join(
            str(path / run_name / "weights" / "best.pt")
            for path in [PROJECT_RUNS_ROOT.parent, LEGACY_PROJECT_RUNS_ROOT]
        )
        raise FileNotFoundError(
            f"Training did not produce a model. Checked:\n{searched_paths}\n"
            f"Final expected path: {best_model}"
        )
    shutil.copy2(best_model, ROOT_MODEL_PATH)
    print(f"Copied trained model to {ROOT_MODEL_PATH}")
    return ROOT_MODEL_PATH


def build_train_kwargs(args: argparse.Namespace, run_name: str) -> dict:
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(PROJECT_RUNS_ROOT),
        "name": run_name,
        "patience": 40,
        "pretrained": True,
        "plots": True,
        "cos_lr": True,
        "close_mosaic": 10,
        "mosaic": 1.0,
        "mixup": 0.15,
        "scale": 0.90,
        "translate": 0.10,
        "fliplr": 0.50,
        "multi_scale": 0.20,
        "workers": args.workers,
    }
    if args.device:
        train_kwargs["device"] = args.device
    return train_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the accident detector.")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "accident_dataset.yaml"))
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Dataset folder containing images/train, images/val, labels/train, and labels/val.",
    )
    parser.add_argument(
        "--model",
        default="yolov8m.pt",
        help="Base YOLO detector. YOLOv8m is used by default for higher capacity.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Use 0 for CUDA or cpu.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    dataset_root = (
        Path(args.dataset_root).resolve()
        if args.dataset_root
        else data_path.parent / "datasets" / "accident"
    )
    validate_dataset(dataset_root)

    model = YOLO(args.model)
    run_name = f"{Path(args.model).stem}_accident"
    train_kwargs = build_train_kwargs(args, run_name)
    train_kwargs["data"] = str(data_path)
    model.train(**train_kwargs)
    copy_best_model(run_name)
    print("Training complete. The dashboard will now use accident_best.pt automatically.")


if __name__ == "__main__":
    main()

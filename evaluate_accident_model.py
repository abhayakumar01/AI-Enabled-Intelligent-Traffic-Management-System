from __future__ import annotations

import argparse
import csv
import hashlib
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "accident_best.pt"
DEFAULT_DATA = PROJECT_ROOT / "accident_dataset.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "accident_model_evaluation"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
ROC_SCORE_CONFIDENCE = 0.001


def resolve_validation_images(data_path: Path) -> Path:
    with data_path.open(encoding="utf-8") as data_file:
        data_config: dict[str, Any] = yaml.safe_load(data_file) or {}

    dataset_root = Path(data_config.get("path") or data_path.parent)
    if not dataset_root.is_absolute():
        dataset_root = data_path.parent / dataset_root

    validation_split = data_config.get("val")
    if not isinstance(validation_split, str):
        raise ValueError(f"Expected a single validation directory in {data_path}")

    validation_path = Path(validation_split)
    if not validation_path.is_absolute():
        validation_path = dataset_root / validation_path
    if not validation_path.is_dir():
        raise FileNotFoundError(f"Validation image directory not found: {validation_path}")
    return validation_path


def find_accident_class_id(names: dict[int, str]) -> int:
    accident_ids = [
        int(class_id)
        for class_id, name in names.items()
        if str(name).strip().casefold() == "accident"
    ]
    if len(accident_ids) != 1:
        raise ValueError(
            "The model must contain exactly one class named 'accident'; "
            f"found {accident_ids} in {names}"
        )
    return accident_ids[0]


def load_image_labels(
    validation_images: Path,
    accident_class_id: int,
    class_count: int,
) -> dict[Path, bool]:
    images = sorted(
        path.resolve()
        for path in validation_images.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"No validation images found under {validation_images}")

    image_labels: dict[Path, bool] = {}
    for image_path in images:
        relative_path = image_path.relative_to(validation_images.resolve())
        label_path = (
            validation_images.parent.parent / "labels" / "val" / relative_path.with_suffix(".txt")
        )
        has_accident = False
        if label_path.is_file():
            for line_number, line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                fields = line.split()
                if not fields:
                    continue
                try:
                    class_id = int(fields[0])
                except ValueError as error:
                    raise ValueError(
                        f"Invalid class ID in {label_path}:{line_number}: {fields[0]}"
                    ) from error
                if class_id < 0 or class_id >= class_count:
                    raise ValueError(
                        f"Class ID {class_id} in {label_path}:{line_number} "
                        f"is outside the model's class range 0..{class_count - 1}"
                    )
                has_accident = has_accident or class_id == accident_class_id
        image_labels[image_path] = has_accident

    return image_labels


def calculate_binary_metrics(
    actual: list[bool],
    predicted: list[bool],
) -> dict[str, int | float | None]:
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Actual and predicted labels must be non-empty and have equal length")

    true_positive = sum(true and prediction for true, prediction in zip(actual, predicted))
    true_negative = sum(not true and not prediction for true, prediction in zip(actual, predicted))
    false_positive = sum(not true and prediction for true, prediction in zip(actual, predicted))
    false_negative = sum(true and not prediction for true, prediction in zip(actual, predicted))

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "accuracy": ratio(true_positive + true_negative, len(actual)),
        "precision": ratio(true_positive, true_positive + false_positive),
        "recall": ratio(true_positive, true_positive + false_negative),
        "specificity": ratio(true_negative, true_negative + false_positive),
        "f1": ratio(
            2 * true_positive,
            2 * true_positive + false_positive + false_negative,
        ),
    }


def calculate_roc_curve(
    actual: list[bool],
    scores: list[float],
) -> tuple[list[tuple[float, float, float]], float]:
    if len(actual) != len(scores) or not actual:
        raise ValueError("Actual labels and scores must be non-empty and have equal length")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("ROC scores must be finite values in [0, 1]")

    positive_count = sum(actual)
    negative_count = len(actual) - positive_count
    if not positive_count or not negative_count:
        raise ValueError("ROC/AUC requires both positive and negative validation examples")

    ranked = sorted(zip(scores, actual), reverse=True)
    true_positives = 0
    false_positives = 0
    points = [(0.0, 0.0, math.inf)]
    index = 0
    while index < len(ranked):
        threshold = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == threshold:
            _, is_positive = ranked[index]
            true_positives += int(is_positive)
            false_positives += int(not is_positive)
            index += 1
        points.append(
            (
                false_positives / negative_count,
                true_positives / positive_count,
                threshold,
            )
        )

    auc = sum(
        (current_fpr - previous_fpr) * (current_tpr + previous_tpr) / 2
        for (previous_fpr, previous_tpr, _), (current_fpr, current_tpr, _) in zip(
            points, points[1:]
        )
    )
    return points, auc


def write_roc_csv(
    points: list[tuple[float, float, float]],
    output_path: Path,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["false_positive_rate", "true_positive_rate", "score_threshold"])
        for false_positive_rate, true_positive_rate, threshold in points:
            writer.writerow(
                [
                    false_positive_rate,
                    true_positive_rate,
                    "inf" if math.isinf(threshold) else threshold,
                ]
            )


def write_roc_plot(
    points: list[tuple[float, float, float]],
    auc: float,
    output_path: Path,
) -> None:
    false_positive_rates = [point[0] for point in points]
    true_positive_rates = [point[1] for point in points]
    figure, axis = plt.subplots()
    axis.plot(false_positive_rates, true_positive_rates, label=f"ROC (AUC = {auc:.4f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Image-level accident detection ROC",
    )
    axis.grid(True, alpha=0.3)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def format_percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f} ({value:.1%})"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_confusion_csv(metrics: dict[str, int | float | None], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["actual \\ predicted", "accident", "no accident"])
        writer.writerow(
            ["accident", metrics["true_positive"], metrics["false_negative"]]
        )
        writer.writerow(
            ["no accident", metrics["false_positive"], metrics["true_negative"]]
        )


def write_report(
    report_path: Path,
    model_path: Path,
    data_path: Path,
    validation_images: Path,
    image_labels: dict[Path, bool],
    model_names: dict[int, str],
    detection_metrics: Any,
    binary_metrics: dict[str, int | float | None],
    roc_auc: float,
    roc_score_confidence: float,
    confidence: float,
    iou: float,
) -> None:
    box_metrics = detection_metrics.box
    class_precisions = box_metrics.p
    class_recalls = box_metrics.r
    class_aps = box_metrics.all_ap
    evaluated_class_ids = box_metrics.ap_class_index
    per_class_metrics = {
        int(class_id): (float(class_precisions[index]), float(class_recalls[index]), class_aps[index])
        for index, class_id in enumerate(evaluated_class_ids)
    }

    total = len(image_labels)
    positive_images = sum(image_labels.values())
    negative_images = total - positive_images
    f1 = (
        2 * box_metrics.mp * box_metrics.mr / (box_metrics.mp + box_metrics.mr)
        if box_metrics.mp + box_metrics.mr
        else 0.0
    )

    lines = [
        "# Accident Detection Model Performance",
        "",
        f"- **Evaluated at (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- **Checkpoint:** `{model_path}`",
        f"- **Checkpoint SHA-256:** `{sha256_file(model_path)}`",
        f"- **Dataset config:** `{data_path}`",
        f"- **Validation images:** `{validation_images}` ({total} total: {positive_images} accident, {negative_images} no accident)",
        "- **Split:** `val` only; these results are validation metrics, not a separate held-out test result.",
        "",
        "## Object-detection metrics",
        "",
        "These are Ultralytics detection metrics. Precision and recall use the validator's "
        "F1-optimal confidence operating point. AP summarizes precision-recall over confidence "
        "thresholds; mAP@0.50:0.95 also averages over IoU thresholds.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Precision | {format_percent(float(box_metrics.mp))} |",
        f"| Recall | {format_percent(float(box_metrics.mr))} |",
        f"| F1 (from reported precision and recall) | {format_percent(float(f1))} |",
        f"| mAP@0.50 | {format_percent(float(box_metrics.map50))} |",
        f"| mAP@0.50:0.95 | {format_percent(float(box_metrics.map))} |",
        "",
        "### Per-class detection results",
        "",
        "| Class | Precision | Recall | AP@0.50 | AP@0.50:0.95 |",
        "|---|---:|---:|---:|---:|",
    ]

    for class_id, class_name in sorted(model_names.items()):
        if class_id in per_class_metrics:
            precision, recall, average_precisions = per_class_metrics[class_id]
            ap50 = float(average_precisions[0])
            ap5095 = float(average_precisions.mean())
            lines.append(
                f"| {class_name} | {format_percent(precision)} | {format_percent(recall)} "
                f"| {format_percent(ap50)} | {format_percent(ap5095)} |"
            )
        else:
            lines.append(f"| {class_name} | N/A | N/A | N/A | N/A |")

    annotated_classes = [
        model_names[class_id]
        for class_id in sorted(per_class_metrics)
        if class_id in model_names
    ]
    annotated_class_summary = (
        f"The validation labels contain annotations for: {', '.join(annotated_classes)}."
        if annotated_classes
        else "The validation labels contain no annotated classes."
    )

    lines.extend(
        [
            "",
            "Classes absent from the validation annotations have no per-class score. "
            + annotated_class_summary,
            "",
            "## Image-level accident classification",
            "",
            f"Each validation image is counted as accident-positive if it has at least one "
            f"ground-truth accident box. A prediction is positive if the model predicts at "
            f"least one `accident` box at confidence >= {confidence:.2f} (NMS IoU={iou:.2f}). "
            "This makes accuracy meaningful for the binary image-level task; it is not an "
            "object-detection accuracy score.",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| Accuracy | {format_percent(binary_metrics['accuracy'])} |",
            f"| Precision | {format_percent(binary_metrics['precision'])} |",
            f"| Recall / sensitivity | {format_percent(binary_metrics['recall'])} |",
            f"| Specificity | {format_percent(binary_metrics['specificity'])} |",
            f"| F1 | {format_percent(binary_metrics['f1'])} |",
            f"| ROC AUC (image-level) | {roc_auc:.4f} |",
            "",
            "### Image-level confusion matrix",
            "",
            "| Actual \\ Predicted | Accident | No accident |",
            "|---|---:|---:|",
            f"| Accident | {binary_metrics['true_positive']} (TP) | {binary_metrics['false_negative']} (FN) |",
            f"| No accident | {binary_metrics['false_positive']} (FP) | {binary_metrics['true_negative']} (TN) |",
            "",
            "[Download the image-level confusion matrix CSV](binary_confusion_matrix.csv).",
            "",
            "### Image-level ROC/AUC analysis",
            "",
            "For each image, the ROC score is the highest confidence among predicted "
            "`accident` boxes; images without an accident prediction receive a score of "
            f"0. Predictions for this analysis use a confidence floor of "
            f"{roc_score_confidence:.3f}. The ROC curve sweeps score thresholds across "
            "these image-level scores. This AUC measures accident-presence ranking, "
            "not bounding-box localization; object-detection AP is reported separately.",
            "",
            f"**ROC AUC:** {roc_auc:.4f}",
            "",
            "![Image-level accident ROC curve](image_level_roc_curve.png)",
            "",
            "[Download image-level ROC points and thresholds](image_level_roc_curve.csv).",
            "",
            "## Detection confusion matrix",
            "",
            "The following plot is generated by Ultralytics validation and includes the "
            "detector's classes and background (missed/extra detections).",
            "",
            "![Ultralytics detection confusion matrix](validation/confusion_matrix.png)",
            "",
            "## Interpretation and limitations",
            "",
            "- Object detection has no single well-defined true-negative count, so detection "
            "quality is reported with precision, recall, F1, and mAP rather than an overall "
            "detection accuracy.",
            "- The binary accuracy above measures accident presence per image at the specified "
            "confidence threshold; it does not measure bounding-box localization quality.",
            "- This report uses the configured validation split. Use a separate, representative "
            "test set for a final unbiased assessment.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the accident detector and write a Markdown performance report."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default=None, help="Use 0 for CUDA or cpu.")
    args = parser.parse_args()

    model_path = args.model.resolve()
    data_path = args.data.resolve()
    output_dir = args.output_dir.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if args.imgsz <= 0 or not 0 <= args.conf <= 1 or not 0 < args.iou <= 1:
        raise ValueError("imgsz must be positive, conf must be in [0, 1], and iou in (0, 1]")
    roc_score_confidence = min(ROC_SCORE_CONFIDENCE, args.conf)

    validation_images = resolve_validation_images(data_path)
    model = YOLO(str(model_path))
    model_names = {int(class_id): str(name) for class_id, name in model.names.items()}
    accident_class_id = find_accident_class_id(model_names)
    image_labels = load_image_labels(
        validation_images,
        accident_class_id,
        class_count=len(model_names),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_metrics = model.val(
        data=str(data_path),
        split="val",
        imgsz=args.imgsz,
        project=str(output_dir),
        name="validation",
        exist_ok=True,
        plots=True,
        verbose=False,
        **({"device": args.device} if args.device else {}),
    )

    predictions: dict[Path, bool] = {}
    accident_scores: dict[Path, float] = {}
    for result in model.predict(
        source=str(validation_images),
        imgsz=args.imgsz,
        conf=roc_score_confidence,
        iou=args.iou,
        stream=True,
        save=False,
        verbose=False,
        **({"device": args.device} if args.device else {}),
    ):
        image_path = Path(result.path).resolve()
        if image_path not in image_labels:
            raise ValueError(f"Prediction returned an image outside the validation set: {image_path}")
        if result.boxes is None:
            accident_score = 0.0
        else:
            predicted_classes = result.boxes.cls.detach().cpu().tolist()
            predicted_confidences = result.boxes.conf.detach().cpu().tolist()
            accident_score = max(
                (
                    float(score)
                    for class_id, score in zip(predicted_classes, predicted_confidences)
                    if int(class_id) == accident_class_id
                ),
                default=0.0,
            )
        accident_scores[image_path] = accident_score
        predictions[image_path] = accident_score >= args.conf

    if predictions.keys() != image_labels.keys() or accident_scores.keys() != image_labels.keys():
        missing = sorted(path.name for path in image_labels.keys() - predictions.keys())
        raise RuntimeError(f"Model predictions are missing validation images: {missing}")

    actual_labels = [image_labels[path] for path in image_labels]
    binary_metrics = calculate_binary_metrics(
        actual_labels,
        [predictions[path] for path in image_labels],
    )
    roc_points, roc_auc = calculate_roc_curve(
        actual_labels,
        [accident_scores[path] for path in image_labels],
    )
    confusion_matrix_path = output_dir / "validation" / "confusion_matrix.png"
    if not confusion_matrix_path.is_file():
        raise FileNotFoundError(
            f"Ultralytics did not produce the detection confusion matrix: {confusion_matrix_path}"
        )
    write_confusion_csv(binary_metrics, output_dir / "binary_confusion_matrix.csv")
    roc_curve_path = output_dir / "image_level_roc_curve.png"
    write_roc_plot(roc_points, roc_auc, roc_curve_path)
    write_roc_csv(roc_points, output_dir / "image_level_roc_curve.csv")

    report_path = output_dir / "model_performance_report.md"
    write_report(
        report_path,
        model_path,
        data_path,
        validation_images,
        image_labels,
        model_names,
        validation_metrics,
        binary_metrics,
        roc_auc,
        roc_score_confidence,
        args.conf,
        args.iou,
    )
    print(f"Performance report: {report_path}")
    print(f"Detection confusion matrix: {confusion_matrix_path}")
    print(f"Image-level ROC curve (AUC={roc_auc:.4f}): {roc_curve_path}")


if __name__ == "__main__":
    main()

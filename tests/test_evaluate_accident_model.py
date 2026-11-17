from pathlib import Path

import pytest

from evaluate_accident_model import (
    calculate_binary_metrics,
    calculate_roc_curve,
    find_accident_class_id,
    load_image_labels,
    resolve_validation_images,
)


def test_calculate_binary_metrics_includes_accuracy_recall_and_confusion_counts() -> None:
    metrics = calculate_binary_metrics(
        actual=[True, True, False, False],
        predicted=[True, False, True, False],
    )

    assert metrics == {
        "true_positive": 1,
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "specificity": 0.5,
        "f1": 0.5,
    }


def test_calculate_binary_metrics_marks_undefined_rates_as_none() -> None:
    metrics = calculate_binary_metrics(actual=[False], predicted=[False])

    assert metrics["accuracy"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["precision"] is None
    assert metrics["recall"] is None
    assert metrics["f1"] is None


def test_find_accident_class_id_uses_model_class_names() -> None:
    assert find_accident_class_id({0: "truck", 1: "accident", 2: "car"}) == 1


def test_find_accident_class_id_rejects_missing_or_duplicate_class() -> None:
    with pytest.raises(ValueError, match="exactly one class named 'accident'"):
        find_accident_class_id({0: "vehicle"})
    with pytest.raises(ValueError, match="exactly one class named 'accident'"):
        find_accident_class_id({0: "accident", 1: "Accident"})


def test_resolve_validation_images_uses_project_relative_dataset_path(tmp_path: Path) -> None:
    project = tmp_path / "project"
    validation = project / "datasets" / "accident" / "images" / "val"
    validation.mkdir(parents=True)
    data_file = project / "accident_dataset.yaml"
    data_file.write_text(
        "train: datasets/accident/images/train\nval: datasets/accident/images/val\n",
        encoding="utf-8",
    )

    assert resolve_validation_images(data_file) == validation


def test_load_image_labels_maps_missing_label_file_to_no_accident(tmp_path: Path) -> None:
    images = tmp_path / "datasets" / "accident" / "images" / "val"
    labels = tmp_path / "datasets" / "accident" / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    positive = images / "positive.jpg"
    negative = images / "negative.jpg"
    positive.touch()
    negative.touch()
    (labels / "positive.txt").write_text("1 0.5 0.5 1.0 1.0\n", encoding="utf-8")

    result = load_image_labels(images, accident_class_id=1, class_count=6)

    assert result == {positive.resolve(): True, negative.resolve(): False}


def test_calculate_binary_metrics_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty and have equal length"):
        calculate_binary_metrics(actual=[True], predicted=[])


def test_calculate_roc_curve_computes_auc_and_includes_endpoints() -> None:
    points, auc = calculate_roc_curve(
        actual=[True, False, True, False],
        scores=[0.9, 0.8, 0.7, 0.1],
    )

    assert auc == pytest.approx(0.75)
    assert points[0][:2] == (0.0, 0.0)
    assert points[-1][:2] == (1.0, 1.0)


def test_calculate_roc_curve_groups_tied_scores() -> None:
    points, auc = calculate_roc_curve(
        actual=[True, False],
        scores=[0.5, 0.5],
    )

    assert points == [(0.0, 0.0, float("inf")), (1.0, 1.0, 0.5)]
    assert auc == pytest.approx(0.5)


def test_calculate_roc_curve_requires_both_classes_and_valid_scores() -> None:
    with pytest.raises(ValueError, match="both positive and negative"):
        calculate_roc_curve(actual=[True, True], scores=[0.9, 0.8])
    with pytest.raises(ValueError, match=r"scores must be finite values in \[0, 1\]"):
        calculate_roc_curve(actual=[True, False], scores=[1.1, 0.2])

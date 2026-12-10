from pathlib import Path

import pytest

import train_vehicle_model


def test_validate_dataset_requires_images_and_labels_for_both_splits(tmp_path: Path) -> None:
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        (tmp_path / "images" / split / "traffic.jpg").write_bytes(b"image")
        (tmp_path / "labels" / split / "traffic.txt").write_text(
            "0 0.5 0.5 0.2 0.3\n",
            encoding="utf-8",
        )

    train_vehicle_model.validate_dataset(tmp_path)


def test_validate_dataset_reports_missing_validation_labels(tmp_path: Path) -> None:
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        (tmp_path / "images" / split / "traffic.jpg").write_bytes(b"image")
    (tmp_path / "labels" / "train" / "traffic.txt").write_text("", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="labels.val"):
        train_vehicle_model.validate_dataset(tmp_path)

import argparse

from pathlib import Path

import train_accident_model


def test_build_train_kwargs_enables_capacity_and_augmentation(tmp_path: Path) -> None:
    args = argparse.Namespace(
        data=str(tmp_path / "accident_dataset.yaml"),
        epochs=150,
        imgsz=960,
        batch=8,
        device=None,
        workers=8,
    )

    kwargs = train_accident_model.build_train_kwargs(args, "yolov8m_accident")

    assert kwargs["name"] == "yolov8m_accident"
    assert kwargs["epochs"] == 150
    assert kwargs["cos_lr"] is True
    assert kwargs["mosaic"] == 1.0
    assert kwargs["mixup"] == 0.15
    assert kwargs["multi_scale"] == 0.20


def test_find_best_model_path_from_nested_ultralytics_run(tmp_path: Path) -> None:
    best_model = (
        tmp_path
        / "runs"
        / "detect"
        / "runs"
        / "accident"
        / "yolov8s_accident-3"
        / "weights"
        / "best.pt"
    )
    best_model.parent.mkdir(parents=True)
    best_model.write_bytes(b"test-model")

    assert train_accident_model.find_best_model_path(tmp_path, "yolov8s_accident") == best_model

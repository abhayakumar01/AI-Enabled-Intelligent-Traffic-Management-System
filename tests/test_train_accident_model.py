from pathlib import Path

import train_accident_model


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

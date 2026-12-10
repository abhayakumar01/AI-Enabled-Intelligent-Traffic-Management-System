from pathlib import Path

import pytest
import yaml

from train_rickshaw_model import validate_dataset


def test_validate_dataset_accepts_roboflow_rickshaw_export(tmp_path: Path) -> None:
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"names": {0: "rickshaw"}, "nc": 1}),
        encoding="utf-8",
    )

    validate_dataset(data_yaml)


def test_validate_dataset_rejects_non_rickshaw_classes(tmp_path: Path) -> None:
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"names": {0: "car"}, "nc": 1}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="only class must be named rickshaw"):
        validate_dataset(data_yaml)

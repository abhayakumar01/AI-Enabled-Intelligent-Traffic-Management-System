from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_processor import process_video, save_snapshot


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def int(self):
        return self

    def tolist(self):
        return self.value


class _FakeBoxes:
    def __init__(self):
        self.cls = _FakeTensor([0])
        self.id = _FakeTensor([7])
        self.xyxy = _FakeTensor([[0, 0, 10, 10]])


class _FakeResult:
    def __init__(self):
        self.boxes = _FakeBoxes()

    def plot(self):
        return np.zeros((32, 32, 3), dtype=np.uint8)


def test_save_snapshot_creates_missing_parent_directory(tmp_path: Path) -> None:
    image_path = tmp_path / "nested" / "run" / "confirmed_accident.jpg"
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    assert save_snapshot(image, image_path) is True
    assert image_path.exists()
    assert image_path.stat().st_size > 0


def test_process_video_saves_snapshot_for_detected_accident_without_tracking_ids(tmp_path: Path) -> None:
    class FakeCapture:
        def __init__(self):
            self.frames = [np.zeros((64, 64, 3), dtype=np.uint8)] * 8
            self.index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.index < len(self.frames):
                frame = self.frames[self.index]
                self.index += 1
                return True, frame
            return False, None

        def get(self, prop):
            if prop == 5:
                return 30.0
            if prop == 7:
                return 8
            return 0

        def release(self):
            pass

    class FakeModel:
        names = {0: "accident"}

        def track(self, *args, **kwargs):
            return [_FakeResult()]

    with patch("video_processor.cv2.VideoCapture", return_value=FakeCapture()):
        updates = list(process_video("dummy.mp4", FakeModel(), tmp_path / "accident_runs", confirmation_frames=15, alert_frames=5))

    assert any(update["confirmed_accident"] for update in updates)
    saved_files = list((tmp_path / "accident_runs").glob("confirmed_accident_*.jpg"))
    assert saved_files


def test_process_video_uses_vehicle_model_for_vehicle_counts(tmp_path: Path) -> None:
    class FakeCapture:
        def __init__(self):
            self.frames = [np.zeros((64, 64, 3), dtype=np.uint8)] * 2
            self.index = 0

        def isOpened(self):
            return True

        def read(self):
            if self.index < len(self.frames):
                frame = self.frames[self.index]
                self.index += 1
                return True, frame
            return False, None

        def get(self, prop):
            if prop == 5:
                return 30.0
            if prop == 7:
                return 2
            return 0

        def release(self):
            pass

    class FakeVehicleModel:
        names = {1: "car", 2: "motorcycle", 5: "bus", 7: "bicycle"}

        def track(self, *args, **kwargs):
            class VehicleBoxes:
                cls = _FakeTensor([1, 2])
                id = _FakeTensor([10, 11])
                xyxy = _FakeTensor([[0, 0, 10, 10], [10, 10, 20, 20]])

            class VehicleResult:
                boxes = VehicleBoxes()

                def plot(self):
                    return np.zeros((64, 64, 3), dtype=np.uint8)

            return [VehicleResult()]

    class FakeAccidentModel:
        names = {0: "accident"}

        def track(self, *args, **kwargs):
            return [_FakeResult()]

    with patch("video_processor.cv2.VideoCapture", return_value=FakeCapture()):
        updates = list(
            process_video(
                "dummy.mp4",
                FakeAccidentModel(),
                tmp_path / "vehicle_runs",
                confirmation_frames=15,
                alert_frames=5,
                vehicle_model=FakeVehicleModel(),
            )
        )

    first = updates[0]
    assert first["vehicles"] == 2
    assert first["counts"]["car"] == 1
    assert first["counts"]["motorcycle"] == 1

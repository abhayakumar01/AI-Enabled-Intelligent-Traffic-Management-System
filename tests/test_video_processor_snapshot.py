from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_processor import draw_accident_boxes, process_video, save_snapshot


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def int(self):
        return self

    def float(self):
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


def test_draw_accident_boxes_draws_red_accident_box() -> None:
    class AccidentBoxes:
        cls = _FakeTensor([0])
        xyxy = _FakeTensor([[5, 6, 25, 26]])
        conf = _FakeTensor([0.91])

    class AccidentResult:
        boxes = AccidentBoxes()

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    assert draw_accident_boxes(frame, AccidentResult(), {0: "accident"}) is True
    assert frame[10, 5, 2] > 0
    assert frame[10, 5, 0] == 0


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

        def predict(self, *args, **kwargs):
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
        names = {
            0: "auto-rickshaw",
            1: "car",
            2: "motorcycle",
            5: "bus",
            7: "bicycle",
        }
        tracking_options = None

        def track(self, *args, **kwargs):
            self.tracking_options = kwargs

            class VehicleBoxes:
                cls = _FakeTensor([0, 1, 2])
                id = _FakeTensor([9, 10, 11])
                xyxy = _FakeTensor([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]])

            class VehicleResult:
                boxes = VehicleBoxes()

                def plot(self):
                    return np.zeros((64, 64, 3), dtype=np.uint8)

            return [VehicleResult()]

    class FakeAccidentModel:
        names = {0: "accident"}
        was_predicted = False

        def track(self, *args, **kwargs):
            raise AssertionError("Accident detections should not be tracked.")

        def predict(self, *args, **kwargs):
            self.was_predicted = True
            return [_FakeResult()]

    vehicle_model = FakeVehicleModel()
    accident_model = FakeAccidentModel()
    with patch("video_processor.cv2.VideoCapture", return_value=FakeCapture()):
        updates = list(
            process_video(
                "dummy.mp4",
                accident_model,
                tmp_path / "vehicle_runs",
                confirmation_frames=15,
                alert_frames=5,
                vehicle_model=vehicle_model,
            )
        )

    first = updates[0]
    assert first["vehicles"] == 3
    assert first["counts"]["auto-rickshaw"] == 1
    assert first["counts"]["car"] == 1
    assert first["counts"]["motorcycle"] == 1
    assert vehicle_model.tracking_options["tracker"] == "bytetrack.yaml"
    assert vehicle_model.tracking_options["classes"] == [0, 1, 2, 5, 7]
    assert accident_model.was_predicted


def test_process_video_adds_rickshaw_detector_without_double_counting(tmp_path: Path) -> None:
    class FakeCapture:
        def __init__(self):
            self.frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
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
            return 30.0 if prop == 5 else 1 if prop == 7 else 0

        def release(self):
            pass

    class VehicleModel:
        names = {0: "car"}

        def track(self, *args, **kwargs):
            class VehicleBoxes:
                cls = _FakeTensor([0])
                id = _FakeTensor([7])
                xyxy = _FakeTensor([[5, 5, 30, 30]])

            class VehicleResult:
                boxes = VehicleBoxes()

                def plot(self):
                    return np.zeros((64, 64, 3), dtype=np.uint8)

            return [VehicleResult()]

    class RickshawModel:
        names = {0: "rickshaw"}

        def predict(self, *args, **kwargs):
            class RickshawBoxes:
                cls = _FakeTensor([0])
                xyxy = _FakeTensor([[6, 6, 29, 29]])
                conf = _FakeTensor([0.91])

            class RickshawResult:
                boxes = RickshawBoxes()

            return [RickshawResult()]

    class AccidentModel:
        names = {0: "accident"}

        def predict(self, *args, **kwargs):
            return [_FakeResult()]

    with patch("video_processor.cv2.VideoCapture", return_value=FakeCapture()):
        updates = list(
            process_video(
                "dummy.mp4",
                AccidentModel(),
                tmp_path / "rickshaw_runs",
                vehicle_model=VehicleModel(),
                rickshaw_model=RickshawModel(),
            )
        )

    assert updates[0]["counts"]["auto-rickshaw"] == 1
    assert updates[0]["counts"]["car"] == 0
    assert updates[0]["vehicles"] == 1

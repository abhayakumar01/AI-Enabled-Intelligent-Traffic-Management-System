from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
from ultralytics import YOLO

VEHICLE_LABELS = ("bicycle", "car", "motorcycle", "bus", "truck", "bike", "van")


@dataclass
class Incident:
    frame: int
    timestamp: float
    image_path: str
    track_id: int


def save_snapshot(image, image_path: Path) -> bool:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    encoded, buffer = cv2.imencode(".jpg", image)
    if not encoded:
        return False
    temporary_path = image_path.with_suffix(f"{image_path.suffix}.tmp")
    temporary_path.write_bytes(buffer.tobytes())
    temporary_path.replace(image_path)
    return image_path.is_file() and image_path.stat().st_size > 0


def create_incident_snapshot(output_dir: Path, annotated, frame_number: int, timestamp: float, track_id: int | None = None, label: str = "detector") -> Incident | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_name = f"confirmed_accident_{frame_number}_{track_id or label}.jpg" if track_id is not None else f"confirmed_accident_{frame_number}_{label}.jpg"
    image_path = output_dir / snapshot_name
    if save_snapshot(annotated, image_path):
        return Incident(frame_number, timestamp, str(image_path), track_id if track_id is not None else -1)
    return None


def process_video(video_path: str | Path, model: YOLO, output_dir: str | Path, confidence: float = 0.2, image_size: int = 640, alert_frames: int = 15, confirmation_frames: int = 45, accident_classifier: YOLO | None = None, classifier_confidence: float = 0.45, vehicle_model: YOLO | None = None, accident_model: YOLO | None = None) -> Iterator[dict]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    fps_source = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    previous_centers: dict[int, tuple[int, int]] = {}
    stopped: dict[int, int] = {}
    moving: dict[int, int] = {}
    confirmed: set[int] = set()
    incidents: list[Incident] = []
    previous_time = time.perf_counter()
    frame_number = 0
    accident_streak = 0
    custom_accident_saved = False
    last_classifier_probability = 0.0

    detection_model = vehicle_model or model
    accident_detector = accident_model or model
    model_names = set(detection_model.names.values()) if isinstance(detection_model.names, dict) else set(detection_model.names)
    class_filter = None if "accident" in model_names else [1, 2, 3, 5, 7]

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1
            started = time.perf_counter()

            detection_result = detection_model.track(frame, persist=True, conf=confidence, imgsz=image_size, classes=class_filter, verbose=False)[0]
            annotated = detection_result.plot()
            counts = {label: 0 for label in VEHICLE_LABELS}
            detection_names = detection_model.names
            for class_id in detection_result.boxes.cls.int().cpu().tolist():
                label = detection_names[int(class_id)]
                if label in counts:
                    counts[label] += 1

            accident_conf = max(0.08, min(confidence, 0.25))
            accident_result = accident_detector.track(frame, persist=True, conf=accident_conf, imgsz=image_size, verbose=False)[0]
            detected_accident = False
            for class_id in accident_result.boxes.cls.int().cpu().tolist():
                label = accident_detector.names[int(class_id)]
                if label == "accident":
                    detected_accident = True

            classifier_accident = False
            accident_probability = last_classifier_probability
            if accident_classifier is not None and (frame_number % 3 == 0 or detected_accident):
                classification = accident_classifier(frame, imgsz=224, verbose=False)[0]
                if classification.probs is not None:
                    names = accident_classifier.names
                    accident_class_id = next(
                        (class_id for class_id, name in names.items() if "accident" in str(name).lower()),
                        None,
                    )
                    if accident_class_id is not None:
                        accident_probability = float(classification.probs.data[accident_class_id])
                        last_classifier_probability = accident_probability
                        classifier_accident = accident_probability >= max(0.80, classifier_confidence)
            elif accident_classifier is not None:
                classifier_accident = accident_probability >= max(0.80, classifier_confidence)

            accident_evidence = detected_accident or classifier_accident
            accident_streak = accident_streak + 1 if accident_evidence else 0
            if not accident_evidence:
                custom_accident_saved = False

            if accident_probability > 0 and accident_probability < 0.80:
                accident_evidence = False
                accident_streak = 0

            current_centers: dict[int, tuple[int, int]] = {}
            alert_ids: set[int] = set()
            confirmed_ids: set[int] = set()
            if detection_result.boxes.id is not None:
                ids = detection_result.boxes.id.int().cpu().tolist()
                boxes = detection_result.boxes.xyxy.int().cpu().tolist()
                labels = detection_result.boxes.cls.int().cpu().tolist()
                for track_id, box, class_id in zip(ids, boxes, labels):
                    label = detection_names[int(class_id)]
                    if label not in counts:
                        continue
                    left, top, right, bottom = box
                    center = ((left + right) // 2, (top + bottom) // 2)
                    current_centers[track_id] = center
                    previous = previous_centers.get(track_id)
                    if previous is None:
                        continue
                    movement = abs(center[0] - previous[0]) + abs(center[1] - previous[1])
                    if movement > 8:
                        moving[track_id] = moving.get(track_id, 0) + 1
                        stopped[track_id] = 0
                    elif moving.get(track_id, 0) >= 10:
                        stopped[track_id] = stopped.get(track_id, 0) + 1
                    else:
                        stopped[track_id] = 0
                    if stopped[track_id] >= alert_frames:
                        alert_ids.add(track_id)
                    if stopped[track_id] >= confirmation_frames:
                        confirmed_ids.add(track_id)

            low_speed_streak = 0
            for tracked_id, previous in previous_centers.items():
                current = current_centers.get(tracked_id)
                if current is None:
                    continue
                movement = abs(current[0] - previous[0]) + abs(current[1] - previous[1])
                if movement <= 8:
                    low_speed_streak += 1

            strong_accident = accident_probability >= 0.90 and low_speed_streak >= 3
            accident_alert = bool(alert_ids) or (strong_accident and accident_streak >= max(2, alert_frames // 3))
            detector_snapshot_threshold = max(4, confirmation_frames // 4)
            detector_snapshot_ready = (strong_accident or accident_evidence) and accident_streak >= detector_snapshot_threshold
            confirmed_accident = bool(confirmed_ids) or (strong_accident and accident_streak >= max(5, confirmation_frames // 2)) or detector_snapshot_ready

            timestamp = frame_number / fps_source
            new_incidents: list[Incident] = []
            for track_id in confirmed_ids - confirmed:
                confirmed.add(track_id)
                cv2.putText(annotated, "CONFIRMED ACCIDENT - SNAPSHOT SAVED", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                incident = create_incident_snapshot(output, annotated, frame_number, timestamp, track_id=track_id)
                if incident is None:
                    continue
                incidents.append(incident)
                new_incidents.append(incident)

            if detector_snapshot_ready and not custom_accident_saved:
                custom_accident_saved = True
                cv2.putText(annotated, "CONFIRMED ACCIDENT - SNAPSHOT SAVED", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                incident = create_incident_snapshot(output, annotated, frame_number, timestamp, label="detector")
                if incident is not None:
                    incidents.append(incident)
                    new_incidents.append(incident)

            previous_centers = current_centers
            now = time.perf_counter()
            elapsed = now - previous_time
            previous_time = now
            yield {
                "frame": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                "frame_number": frame_number,
                "total_frames": total_frames,
                "vehicles": sum(counts.values()),
                "counts": counts,
                "fps": round(1 / elapsed, 2) if elapsed else 0,
                "latency": round((time.perf_counter() - started) * 1000, 2),
                "accident_alert": accident_alert,
                "confirmed_accident": confirmed_accident,
                "incidents": new_incidents,
            }
    finally:
        capture.release()
        (output / "incidents.json").write_text(json.dumps([asdict(item) for item in incidents], indent=2), encoding="utf-8")

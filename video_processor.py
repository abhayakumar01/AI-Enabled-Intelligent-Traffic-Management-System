from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
from ultralytics import YOLO

from accident_decision import AccidentDecision, DecisionConfig

VEHICLE_LABELS = ("bicycle", "car", "motorcycle", "bus", "truck", "auto_rickshaw")


def normalize_label(name) -> str:
    """'Auto-Rickshaw', 'auto rickshaw' and 'auto_rickshaw' all become 'auto_rickshaw'."""
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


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


def draw_accident_boxes(frame, result, model_names) -> bool:
    """Draw filtered accident detections onto a frame and return whether one was found."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return False

    class_ids = boxes.cls.int().cpu().tolist()
    coordinates = boxes.xyxy.int().cpu().tolist()
    if not coordinates:
        return False
    confidence_tensor = getattr(boxes, "conf", None)
    confidences = (
        confidence_tensor.float().cpu().tolist()
        if confidence_tensor is not None
        else [1.0] * len(coordinates)
    )

    detections: list[tuple[float, tuple[int, int, int, int]]] = []
    for class_id, box, confidence in zip(class_ids, coordinates, confidences):
        label = model_names[int(class_id)]
        if str(label).strip().lower() != "accident":
            continue
        left, top, right, bottom = (int(value) for value in box)
        height, width = frame.shape[:2]
        left, right = max(0, min(left, width - 1)), max(0, min(right, width - 1))
        top, bottom = max(0, min(top, height - 1)), max(0, min(bottom, height - 1))
        if right > left and bottom > top:
            detections.append((float(confidence), (left, top, right, bottom)))

    detections.sort(reverse=True)
    kept: list[tuple[float, tuple[int, int, int, int]]] = []
    for confidence, box in detections:
        left, top, right, bottom = box
        duplicate = False
        for _, kept_box in kept:
            kept_left, kept_top, kept_right, kept_bottom = kept_box
            intersection_left = max(left, kept_left)
            intersection_top = max(top, kept_top)
            intersection_right = min(right, kept_right)
            intersection_bottom = min(bottom, kept_bottom)
            intersection_width = max(0, intersection_right - intersection_left)
            intersection_height = max(0, intersection_bottom - intersection_top)
            intersection = intersection_width * intersection_height
            area = max(0, right - left) * max(0, bottom - top)
            kept_area = max(0, kept_right - kept_left) * max(0, kept_bottom - kept_top)
            union = area + kept_area - intersection
            if union > 0 and intersection / union > 0.55:
                duplicate = True
                break
        if not duplicate:
            kept.append((confidence, box))
        if len(kept) >= 8:
            break

    height, width = frame.shape[:2]
    for confidence, (left, top, right, bottom) in kept:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 3)
        label = f"ACCIDENT {confidence:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_top = max(0, top - label_height - baseline - 6)
        cv2.rectangle(
            frame,
            (left, label_top),
            (min(width - 1, left + label_width + 8), label_top + label_height + baseline + 6),
            (0, 0, 255),
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (left + 4, label_top + label_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return bool(kept)


def best_accident_confidence(result, model_names) -> float | None:
    """Highest confidence among boxes labelled 'accident', or None when there is none.

    Works with real Ultralytics results and with simple test doubles that have no `conf`.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "cls", None) is None:
        return None
    class_ids = boxes.cls.int().cpu().tolist()
    confidence_tensor = getattr(boxes, "conf", None)
    confidences = (
        confidence_tensor.float().cpu().tolist()
        if confidence_tensor is not None
        else [1.0] * len(class_ids)
    )
    return max(
        (
            float(confidence)
            for class_id, confidence in zip(class_ids, confidences)
            if str(model_names[int(class_id)]).strip().lower() == "accident"
        ),
        default=None,
    )


def draw_rickshaw_boxes(frame, result, model_names) -> list[tuple[int, int, int, int]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return []

    class_ids = boxes.cls.int().cpu().tolist()
    coordinates = boxes.xyxy.int().cpu().tolist()
    confidence_tensor = getattr(boxes, "conf", None)
    confidences = (
        confidence_tensor.float().cpu().tolist()
        if confidence_tensor is not None
        else [1.0] * len(coordinates)
    )
    names = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
    rickshaw_ids = {
        int(class_id)
        for class_id, label in names
        if normalize_label(label) in {"rickshaw", "auto_rickshaw"}
    }

    height, width = frame.shape[:2]
    detections = []
    for class_id, coordinates_box, confidence in zip(class_ids, coordinates, confidences):
        if int(class_id) not in rickshaw_ids:
            continue
        left, top, right, bottom = (int(value) for value in coordinates_box)
        left, right = max(0, min(left, width - 1)), max(0, min(right, width - 1))
        top, bottom = max(0, min(top, height - 1)), max(0, min(bottom, height - 1))
        if right <= left or bottom <= top:
            continue

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 200, 0), 2)
        label = f"Auto-rickshaw {float(confidence):.2f}"
        cv2.putText(
            frame,
            label,
            (left, max(14, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )
        detections.append((left, top, right, bottom))
    return detections


def boxes_overlap(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> bool:
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return union > 0 and intersection / union >= 0.3


def process_video(
    video_path: str | Path,
    model: YOLO,
    output_dir: str | Path,
    confidence: float = 0.2,
    image_size: int = 640,
    alert_frames: int = 15,
    confirmation_frames: int = 45,
    accident_classifier: YOLO | None = None,
    classifier_confidence: float = 0.45,
    vehicle_model: YOLO | None = None,
    accident_model: YOLO | None = None,
    rickshaw_model: YOLO | None = None,
    decision_config: DecisionConfig | None = None,
) -> Iterator[dict]:
    """Process a video frame by frame and yield one status dict per frame.

    alert_frames, confirmation_frames and classifier_confidence are kept so existing callers
    still work. The accident decision itself now comes from AccidentDecision, whose timing is
    set in seconds through `decision_config` (see accident_decision.py).
    """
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
    incidents: list[Incident] = []
    previous_time = time.perf_counter()
    frame_number = 0
    last_classifier_probability = 0.0
    decision = AccidentDecision(
        fps_source,
        decision_config or DecisionConfig(),
        has_classifier=accident_classifier is not None,
    )

    detection_model = vehicle_model or model
    accident_detector = accident_model or model
    model_names = detection_model.names
    named_classes = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
    class_filter = [
        int(class_id)
        for class_id, label in named_classes
        if normalize_label(label) in VEHICLE_LABELS
    ] or None

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1
            started = time.perf_counter()

            detection_result = detection_model.track(frame, persist=True, conf=confidence, imgsz=image_size, classes=class_filter, tracker="bytetrack.yaml", verbose=False)[0]
            annotated = detection_result.plot()
            rickshaw_boxes = []
            if rickshaw_model is not None:
                rickshaw_result = rickshaw_model.predict(
                    frame, conf=confidence, imgsz=image_size, verbose=False
                )[0]
                rickshaw_boxes = draw_rickshaw_boxes(
                    annotated, rickshaw_result, rickshaw_model.names
                )
            counts = {label: 0 for label in VEHICLE_LABELS}
            detection_names = detection_model.names
            detection_class_ids = detection_result.boxes.cls.int().cpu().tolist()
            detection_coordinates = detection_result.boxes.xyxy.int().cpu().tolist()
            for class_id, coordinates in zip(detection_class_ids, detection_coordinates):
                label = normalize_label(detection_names[int(class_id)])
                detection_box = tuple(int(value) for value in coordinates)
                if label in counts and not any(
                    boxes_overlap(detection_box, rickshaw_box)
                    for rickshaw_box in rickshaw_boxes
                ):
                    counts[label] += 1
            counts["auto_rickshaw"] += len(rickshaw_boxes)

            # --- Accident detector: supporting evidence (and the red boxes for the operator) ---
            accident_conf = max(0.08, min(confidence, 0.25))
            accident_result = accident_detector.predict(frame, conf=accident_conf, imgsz=image_size, verbose=False)[0]
            detected_accident = draw_accident_boxes(
                annotated,
                accident_result,
                accident_detector.names,
            )
            detector_conf = (
                best_accident_confidence(accident_result, accident_detector.names)
                if detected_accident
                else None
            )

            # --- Accident classifier: the gate. classifier_reading is None on frames where it did not run ---
            classifier_reading = None
            if accident_classifier is not None and (frame_number % 3 == 0 or detected_accident):
                classification = accident_classifier(frame, imgsz=224, verbose=False)[0]
                if classification.probs is not None:
                    names = accident_classifier.names
                    accident_class_id = next(
                        (class_id for class_id, name in names.items() if "accident" in str(name).lower()),
                        None,
                    )
                    if accident_class_id is not None:
                        last_classifier_probability = float(classification.probs.data[accident_class_id])
                        classifier_reading = last_classifier_probability

            # --- Vehicle tracking: motion evidence ---
            current_centers: dict[int, tuple[int, int]] = {}
            if detection_result.boxes.id is not None:
                ids = detection_result.boxes.id.int().cpu().tolist()
                boxes = detection_result.boxes.xyxy.int().cpu().tolist()
                labels = detection_result.boxes.cls.int().cpu().tolist()
                for track_id, box, class_id in zip(ids, boxes, labels):
                    label = normalize_label(detection_names[int(class_id)])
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

            # --- Decision: classifier gates, detector and motion support ---
            stopped_count = sum(1 for track_id in current_centers if stopped.get(track_id, 0) >= 5)
            result = decision.update(classifier_reading, detector_conf, stopped_count)
            accident_alert = result.alert
            confirmed_accident = result.confirmed_active

            timestamp = frame_number / fps_source
            new_incidents: list[Incident] = []
            if result.confirmed:  # True on exactly one frame per accident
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
                "decision_state": result.state,
                "gate_score": round(result.gate_score, 3),
                "incidents": new_incidents,
            }
    finally:
        capture.release()
        (output / "incidents.json").write_text(json.dumps([asdict(item) for item in incidents], indent=2), encoding="utf-8")
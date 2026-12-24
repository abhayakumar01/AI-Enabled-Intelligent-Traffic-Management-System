from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st
import torch
from ultralytics import YOLO

from brevo_alerts import (
    BrevoConfigurationError,
    BrevoSendError,
    send_confirmed_accident_email,
)
from video_processor import process_video

ROOT = Path(__file__).parent
OUTPUT_ROOT = ROOT / "event_snapshots"

ACCIDENT_CANDIDATES = [
    ROOT / "accident_best.pt",
    ROOT / "runs" / "accident" / "yolov8m_accident" / "weights" / "best.pt",
    ROOT / "runs" / "accident" / "yolov8s_accident" / "weights" / "best.pt",
    ROOT / "runs" / "detect" / "runs" / "accident" / "yolov8s_accident" / "weights" / "best.pt",
    ROOT / "runs" / "detect" / "runs" / "accident" / "yolov8s_accident-3" / "weights" / "best.pt",
    ROOT / "runs" / "detect" / "runs" / "accident" / "yolov8s_accident-2" / "weights" / "best.pt",
    ROOT / "yolov8s.pt",
]
ACCIDENT_MODEL_PATH = next((path for path in ACCIDENT_CANDIDATES if path.exists()), ROOT / "yolov8s.pt")
VEHICLE_MODEL_CANDIDATES = [
    ROOT / "yolov8n.pt",
    ROOT / "yolov8s.pt",
]
VEHICLE_MODEL_PATH = next(
    (path for path in VEHICLE_MODEL_CANDIDATES if path.exists()),
    ROOT / "yolov8s.pt",
)
RICKSHAW_MODEL_PATH = ROOT / "rickshaw_best.pt"

CLASSIFIER_CANDIDATES = [
    ROOT / "runs" / "classify" / "runs" / "classify" / "accident_cls" / "weights" / "best.pt",
    ROOT / "runs" / "classify" / "runs" / "accident" / "weights" / "best.pt",
    ROOT / "runs" / "classify" / "runs" / "classify" / "accident" / "weights" / "best.pt",
    ROOT / "accident_classifier.pt",
]
CLASSIFIER_PATH = next((path for path in CLASSIFIER_CANDIDATES if path.exists()), ROOT / "runs" / "classify" / "runs" / "classify" / "accident_cls" / "weights" / "best.pt")

DEFAULT_SENDER_EMAIL = "abhayajb999@gmail.com"

# The project targets CPU-only laptops by default. This also avoids torch spending
# extra threads than the hybrid-core i5-1334U can keep effectively busy.
torch.set_num_threads(min(8, os.cpu_count() or 1))


def parse_email_list(value: str) -> str:
    emails = []
    for item in value.replace(";", ",").split(","):
        cleaned = item.strip()
        if cleaned:
            emails.append(cleaned)
    return ", ".join(emails)


@st.cache_resource
def load_model() -> YOLO:
    return YOLO(str(ACCIDENT_MODEL_PATH))


@st.cache_resource
def load_vehicle_model() -> YOLO:
    return YOLO(str(VEHICLE_MODEL_PATH))


@st.cache_resource
def load_rickshaw_model() -> YOLO | None:
    if not RICKSHAW_MODEL_PATH.exists():
        return None
    return YOLO(str(RICKSHAW_MODEL_PATH))


@st.cache_resource
def load_accident_classifier() -> YOLO | None:
    if not CLASSIFIER_PATH.exists():
        return None
    return YOLO(str(CLASSIFIER_PATH))


st.set_page_config(page_title="AI Traffic Management System", layout="wide")
st.markdown("""
<style>
.stApp { background:#080305; color:white; }
.big-header { background:linear-gradient(135deg,#aa0022,#220005); color:white; text-align:center; padding:25px; border-radius:15px; font-size:36px; font-weight:bold; border:1px solid #ff3355; }
.creator { background:#12070b; color:#ff3355; text-align:center; padding:8px; border-radius:8px; margin-top:10px; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="big-header">AI-ENABLED INTELLIGENT TRAFFIC MANAGEMENT SYSTEM</div>', unsafe_allow_html=True)
st.markdown('<div class="creator">OPERATIONAL CONTROL DASHBOARD // DEVELOPED BY: <b>POSSPOLE</b></div>', unsafe_allow_html=True)

st.subheader("Upload Video for Live Analysis")
st.caption("Upload traffic.mp4.mp4 or another supported video. Alerts appear first; snapshots are saved only after accident confirmation.")
video = st.file_uploader("Traffic video", type=["mp4", "avi", "mov", "mkv"])
st.subheader("Processing settings")
settings_col, timing_col = st.columns(2)
with settings_col:
    confidence = st.slider(
        "Detection confidence (0.08-0.60)",
        min_value=0.08,
        max_value=0.60,
        value=0.15,
        step=0.05,
        format="%.2f",
        help="Use a moderate threshold for real accident clips; this is realistic for short, noisy traffic videos.",
    )
    processing_resolution = st.select_slider(
        "Processing resolution",
        options=[416, 640, 960],
        value=416,
        help="416 px is recommended for CPU-only laptops; higher resolutions improve detail but run slower.",
    )
with timing_col:
    alert_frames = st.number_input(
        "Accident alert delay (frames)",
        min_value=5,
        max_value=300,
        value=10,
        step=5,
        format="%d",
        help="A shorter alert window fits real accident clips without waiting too long.",
    )
    confirmation_frames = st.number_input(
        "Accident confirmation delay (frames)",
        min_value=int(alert_frames) + 1,
        max_value=600,
        value=max(25, int(alert_frames) + 5),
        step=5,
        format="%d",
        help="Set the confirmation time high enough to avoid false positives on brief slowdowns.",
    )
st.caption("The confirmation delay must always be longer than the alert delay.")

st.subheader("Brevo alert contacts")
api_key_col, email_col_1, email_col_2 = st.columns(3)
with api_key_col:
    brevo_api_key = st.text_input(
        "Brevo API key",
        value=os.getenv("BREVO_API_KEY", ""),
        type="password",
        help="Paste your Brevo API key here before running the video analysis.",
    )
with email_col_1:
    sender_email = st.text_input(
        "Sender email",
        value=os.getenv("BREVO_SENDER_EMAIL", DEFAULT_SENDER_EMAIL),
        help="This is your verified Brevo sender address.",
    )
with email_col_2:
    recipient_emails = st.text_input(
        "Recipient email(s)",
        value=os.getenv("BREVO_RECIPIENT_EMAIL", ""),
        placeholder="name@example.com, second@example.com",
        help="Separate multiple recipients with commas.",
    )
st.caption("When an accident is confirmed, the alert is sent through your Brevo API key to the target email addresses above.")

def test_brevo_connection() -> str:
    if not brevo_api_key.strip():
        return "Enter a Brevo API key first."
    if brevo_api_key.strip().startswith("xsmtpsib-"):
        return "This looks like a Brevo SMTP key, not the API key needed for the HTTP v3 endpoint. Generate a Brevo API key under SMTP & API > API Keys."
    if not sender_email.strip():
        return "Enter a verified sender email first."
    try:
        from brevo_alerts import send_confirmed_accident_email
        import tempfile
        from pathlib import Path

        dummy_path = Path(tempfile.gettempdir()) / "brevo_test_check.txt"
        dummy_path.write_text("Brevo connectivity check", encoding="utf-8")
        try:
            send_confirmed_accident_email(
                image_path=dummy_path,
                timestamp_seconds=0,
                frame_number=0,
                sender_email=sender_email,
                recipient_emails=parse_email_list(recipient_emails),
            )
            return "Brevo connection successful."
        finally:
            if dummy_path.exists():
                dummy_path.unlink()
    except Exception as exc:  # pragma: no cover
        return f"Brevo test failed: {exc}"

brevo_test = st.button("Test Brevo connection")
if brevo_test:
    os.environ["BREVO_API_KEY"] = brevo_api_key.strip()
    os.environ["BREVO_SENDER_EMAIL"] = sender_email.strip() or DEFAULT_SENDER_EMAIL
    os.environ["BREVO_RECIPIENT_EMAIL"] = parse_email_list(recipient_emails)
    st.info(test_brevo_connection())

start = st.button("Start video processing", type="primary", disabled=video is None)

if start and video is not None:
    safe_video_name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video.name).stem).strip("_")[:48]
    run_dir = OUTPUT_ROOT / f"{safe_video_name or 'video'}_{int(time.time())}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as temp_file:
        temp_file.write(video.getbuffer())
        video_path = Path(temp_file.name)

    frame_view = st.empty()
    status_view = st.empty()
    classifier_status = " with accident classifier" if CLASSIFIER_PATH.exists() else ""
    progress = st.progress(0, text=f"Loading {ACCIDENT_MODEL_PATH.name}{classifier_status}...")
    metrics = st.columns(9)
    metric_slots = [column.empty() for column in metrics]
    incident_view = st.container()
    updates = None
    try:
        os.environ["BREVO_API_KEY"] = brevo_api_key.strip()
        os.environ["BREVO_SENDER_EMAIL"] = sender_email.strip() or DEFAULT_SENDER_EMAIL
        os.environ["BREVO_RECIPIENT_EMAIL"] = parse_email_list(recipient_emails)

        updates = process_video(
            video_path,
            load_model(),
            run_dir,
            confidence=float(confidence),
            alert_frames=int(alert_frames),
            confirmation_frames=int(confirmation_frames),
            accident_classifier=load_accident_classifier(),
            vehicle_model=load_vehicle_model(),
            rickshaw_model=load_rickshaw_model(),
            image_size=int(processing_resolution),
        )
        last_update = None
        saved = 0
        for update in updates:
            last_update = update
            frame_view.image(update["frame"], channels="RGB", width="stretch")
            total = update["total_frames"]
            progress.progress(min(update["frame_number"] / total, 1.0) if total else 0, text=f"Processing frame {update['frame_number']} of {total or '?'}")
            if update["confirmed_accident"]:
                status_view.error("CONFIRMED ACCIDENT - SNAPSHOT SAVED")
            elif update["accident_alert"]:
                status_view.warning("ACCIDENT ALERT - waiting for confirmation")
            else:
                status_view.info("Monitoring traffic...")
            if update["frame_number"] == 1 or update["frame_number"] % 5 == 0 or not total:
                metric_slots[0].metric("Total", update["vehicles"])
                metric_slots[1].metric("Auto-rickshaw", update["counts"].get("auto_rickshaw", 0))
                metric_slots[2].metric("Bicycle", update["counts"]["bicycle"])
                metric_slots[3].metric("Car", update["counts"]["car"])
                metric_slots[4].metric("Motorcycle", update["counts"]["motorcycle"])
                metric_slots[5].metric("Bus", update["counts"]["bus"])
                metric_slots[6].metric("Truck", update["counts"]["truck"])
                metric_slots[7].metric("FPS", update["fps"])
                metric_slots[8].metric("Latency", f"{update['latency']} ms")
            for incident in update["incidents"]:
                saved += 1
                with incident_view:
                    st.error(f"Confirmed accident at {incident.timestamp:.1f}s")
                    try:
                        snapshot_bytes = Path(incident.image_path).read_bytes()
                        st.image(snapshot_bytes, caption=incident.image_path, width="stretch")
                    except (OSError, ValueError) as error:
                        st.warning(f"Incident snapshot could not be displayed: {error}")
                    try:
                        send_confirmed_accident_email(
                            incident.image_path,
                            incident.timestamp,
                            incident.frame,
                            sender_email=sender_email,
                            recipient_emails=parse_email_list(recipient_emails),
                        )
                        st.success("Incident snapshot emailed through Brevo.")
                    except BrevoConfigurationError:
                        st.info(
                            "Brevo email skipped. Set BREVO_API_KEY, "
                            "BREVO_SENDER_EMAIL, and BREVO_RECIPIENT_EMAIL."
                        )
                    except BrevoSendError as error:
                        st.warning(f"Brevo email failed: {error}")
        if last_update is not None:
            counts = last_update["counts"]
            metric_slots[0].metric("Total", last_update["vehicles"])
            metric_slots[1].metric("Auto-rickshaw", counts.get("auto_rickshaw", 0))
            metric_slots[2].metric("Bicycle", counts["bicycle"])
            metric_slots[3].metric("Car", counts["car"])
            metric_slots[4].metric("Motorcycle", counts["motorcycle"])
            metric_slots[5].metric("Bus", counts["bus"])
            metric_slots[6].metric("Truck", counts["truck"])
            metric_slots[7].metric("FPS", last_update["fps"])
            metric_slots[8].metric("Latency", f"{last_update['latency']} ms")
        progress.progress(1.0, text="Video processing complete")
        st.success(f"Saved {saved} confirmed incident image(s) in {run_dir}" if saved else "Complete: no confirmed accident snapshot was created.")
    except Exception as error:
        st.error(f"Video processing failed: {error}")
    finally:
        if updates is not None:
            updates.close()
        try:
            video_path.unlink(missing_ok=True)
        except PermissionError:
            st.warning("The uploaded video is still locked by OpenCV and could not be removed yet.")

st.divider()
st.subheader("Latest Camera Data")
try:
    data = json.loads((ROOT / "traffic_data.json").read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    data = {}
for column, label, key in zip(st.columns(6), ("Auto-rickshaws", "Cars", "Bicycles", "Motorcycles", "Buses", "Trucks"), ("auto_rickshaws", "cars", "bicycles", "motorcycles", "buses", "trucks")):
    column.metric(label, data.get(key, 0))

# AI-Enabled Intelligent Traffic Management System

This project is the finalized version of the accident-aware traffic monitoring dashboard. It combines vehicle detection, accident confidence evaluation, multi-frame validation, and snapshot saving for confirmed incidents.

## What is active in this project

The working pipeline is:

- Streamlit dashboard in `dashboard.py`
- Video processing and detection logic in `video_processor.py`
- Accident model training in `train_accident_model.py`
- YOLO dataset config in `accident_dataset.yaml`
- Brevo alert integration in `brevo_alerts.py`

The dashboard uses the trained custom accident model when available, then falls back to the general YOLO weights if required.

## Project flow diagram

See [Project Flow](docs/project-flow.md) for diagrams of the uploaded-video
monitoring workflow and the dataset/training/evaluation workflow.

---

## Final project structure

```text
AI-Enabled-Intelligent-Traffic-Management-System/
├── README.md
├── requirements.txt
├── dashboard.py
├── video_processor.py
├── train_accident_model.py
├── prepare_yolo_accident_dataset.py
├── brevo_alerts.py
├── accident_dataset.yaml
├── accident_best.pt
├── yolov8n.pt
├── yolov8s.pt
├── yolov8s-cls.pt
├── traffic.mp4.mp4
├── datasets/
│   └── accident/
├── runs/
├── event_snapshots/
├── tests/
│   ├── test_video_processor_snapshot.py
│   └── test_train_accident_model.py
├── .venv/
└── .git/
```

The unused prototype scripts and temporary artifacts were removed to keep the project focused on the active runtime flow.

---

## Requirements

- Python 3.10+
- pip
- Git
- YOLOv8 dependencies from `requirements.txt`
- Optional: GPU for faster inference

---

## Setup

### 1. Create and activate a virtual environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Run the dashboard

From the project root:

```bash
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501
```

You can open the app at:

```text
http://localhost:8501
```

If port 8501 is occupied, start the app on another free port, for example:

```bash
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8507
```

---

## Dashboard tuning parameters

These values should be adjusted directly in the dashboard before starting the video processing:

### 1. Detection confidence

Controls the detection threshold for the object detector.

Recommended starting value:

```text
0.15
```

Higher values reduce false alarms but may miss weak detections. Lower values increase sensitivity and can cause false positives.

### 2. Accident alert delay (frames)

This is the early warning threshold before a full accident confirmation.

Recommended starting value:

```text
10
```

### 3. Accident confirmation delay (frames)

This is the threshold required before the system saves a confirmed snapshot.

Recommended starting value:

```text
25 to 30
```

It must remain greater than the alert delay. In the current logic, the system is designed to trigger only when the accident score is high and the vehicle movement stays low over several frames, which reduces false positives.

---

## Trained model behavior

The dashboard prefers the custom accident model first:

```text
accident_best.pt
```

If that model is missing, it falls back to YOLO base weights.

The custom accident model is trained using:

```bash
python train_accident_model.py --epochs 100 --imgsz 960 --batch 8
```

If your dataset is elsewhere:

```bash
python train_accident_model.py --dataset-root "C:\path\to\datasets\accident" --epochs 100 --imgsz 960 --batch 8
```

The dataset must contain:

```text
datasets/accident/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── accident_dataset.yaml
```

## Model performance report

Evaluate the current custom model on the validation split and generate a Markdown
report, a binary image-level confusion matrix CSV, and Ultralytics detection
plots:

```powershell
python evaluate_accident_model.py
```

The report is written to
`reports/accident_model_evaluation/model_performance_report.md`. It includes
detection precision, recall, F1, mAP@0.50, mAP@0.50:0.95, per-class results,
and image-level accident/no-accident accuracy, precision, recall, specificity,
and confusion counts. Image-level metrics use a 0.25 confidence threshold by
default; detection validation uses the configured `val` split. Override the
checkpoint, dataset, image size, or prediction threshold with `--model`,
`--data`, `--imgsz`, or `--conf`.

The report labels its image-level accuracy separately because a single
true-negative count is not defined for object detection. It also records that
validation results are not a substitute for an independent held-out test set.
It additionally reports an image-level ROC curve and AUC, using each image's
highest accident-box confidence as its score. The curve and its underlying
threshold data are saved as `image_level_roc_curve.png` and
`image_level_roc_curve.csv` in the evaluation output directory. This is a
presence/absence ranking analysis; the separate Ultralytics detection metrics
and confusion matrix evaluate box-level detections.

---

## Snapshot and incident saving

Confirmed incidents are saved inside:

```text
event_snapshots/
```

Each incident snapshot is stored as a JPG file with the frame number and event information in the name.

### Confusion matrix and validation report

A reusable evaluator is included in the repository as:

```text
evaluate_model.py
```

Run it from the project root when you have the labeled dataset folders available:

```bash
python evaluate_model.py --model accident_best.pt --data accident_dataset.yaml --name accident_eval --project runs/evaluation
```

This will generate a YOLO validation run, save the confusion matrix artifacts, and write a JSON summary report. The stored repository currently lacks the required `datasets/accident/images/train`, `images/val`, `labels/train`, and `labels/val` folders, so a real confusion matrix cannot be produced from this workspace until the dataset is restored or populated.

---

## Brevo alerts

If you want accident notifications by email, set the required environment variables before running the dashboard.

Windows PowerShell:

```powershell
$env:BREVO_API_KEY = "your-api-key"
$env:BREVO_SENDER_EMAIL = "verified-sender@example.com"
$env:BREVO_RECIPIENT_EMAIL = "recipient@example.com"
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501
```

Linux/macOS:

```bash
export BREVO_API_KEY="your-api-key"
export BREVO_SENDER_EMAIL="verified-sender@example.com"
export BREVO_RECIPIENT_EMAIL="recipient@example.com"
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501
```

---

## Validation

The project includes regression tests for the main runtime behavior and
performance-report calculations:

```bash
pytest -q tests/test_video_processor_snapshot.py tests/test_train_accident_model.py tests/test_evaluate_accident_model.py
```

This ensures the snapshot generation and model-selection logic still work after cleanup.

---

## Troubleshooting

### Streamlit launch fails

- Activate the virtual environment.
- Reinstall dependencies.
- Try another free port.

### No snapshots are saved

- Check that the upload is a valid video file.
- Confirm the detection logic triggered a confirmed accident state.
- Validate the model path is present.

### Too many false accident alerts

- Increase detection confidence.
- Increase the accident confirmation delay.
- Use the stricter high-confidence + low-motion trigger logic already built into the app.

---

## Status

This repo is now in a clean, working configuration focused on the live accident-detection dashboard and custom model pipeline. The inactive prototype files, stale outputs, and duplicate scripts have been removed.

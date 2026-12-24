# AI-Enabled Intelligent Traffic Management System

This project provides a Streamlit dashboard for analyzing uploaded traffic videos. It detects and tracks vehicles, looks for possible accidents, waits for repeated evidence, creates confirmed-accident snapshots, and optionally sends Brevo email alerts.

## Current Working Components

The active runtime files are:

- `dashboard.py` - Streamlit upload interface, model loading, controls, metrics, snapshots, and Brevo alerts
- `video_processor.py` - frame processing, vehicle tracking, accident checks, alerts, confirmation, and incident snapshots
- `accident_best.pt` - custom accident object-detection checkpoint
- `yolov8s.pt` - vehicle detection and general fallback model
- `runs/classify/runs/classify/accident_cls/weights/best.pt` - accident frame classifier
- `accident_dataset.yaml` - YOLO accident-detection dataset configuration
- `train_accident_model.py` - custom accident-detector training
- `evaluate_accident_model.py` - accident-detector and image-level evaluation
- `brevo_alerts.py` - Brevo HTTP email integration

The project-flow diagrams are available in [docs/project-flow.md](docs/project-flow.md).

## Runtime Models

The dashboard loads models in this order:

### Accident detector

The preferred model is `accident_best.pt`. If it is absent, the dashboard checks existing run directories and finally falls back to `yolov8s.pt`.

The detector:

- Scans each frame for vehicle and accident objects
- Filters the result to detections labeled `accident`
- Draws the accepted accident regions with red boxes
- Removes strongly overlapping duplicate accident boxes

### Vehicle detector

The dashboard prefers `yolov8s.pt`. It falls back to `yolov8n.pt` if the YOLOv8s weights are missing.

The tracker uses ByteTrack to count and track bicycles, cars, motorcycles, buses, and trucks in fixed-camera footage. It also measures the position of each tracked vehicle between frames. Accident detections use prediction only because their track IDs are not needed.

### Accident classifier

The dashboard automatically uses the classifier if `accident_cls/weights/best.pt` or another supported classifier path exists. It is run:

- Every third frame
- Immediately when the accident detector finds accident evidence

The classifier reads the complete frame at `224 x 224` and uses the probability assigned to the class containing `accident`.

If no classifier is available, the dashboard can continue using the accident detector and vehicle-motion evidence.

## How Uploaded-Video Processing Works

1. The user uploads an MP4, AVI, MOV, or MKV file.
2. The dashboard saves the upload to a temporary file.
3. A new run folder is created under `event_snapshots/`.
4. Each frame is:
   - Resized for YOLO processing
   - Analyzed by the vehicle detector
   - Analyzed by the accident detector
   - Optionally analyzed by the accident classifier
   - Compared with previous vehicle positions
5. The dashboard shows vehicle counts, FPS, latency, alert status, and the annotated frame.
6. Confirmed incidents are saved as JPG snapshots.
7. An incident email is sent through Brevo when valid email settings are supplied.
8. `incidents.json` is written in the run folder at the end of processing.

## Alert and Confirmation Logic

### Dashboard settings

The dashboard provides these controls:

| Setting | Default | Purpose |
|---|---:|---|
| Detection confidence | `0.15` | Minimum object-detection sensitivity |
| Accident alert delay | `10` frames | Frames required for the stopped-vehicle alert |
| Accident confirmation delay | `25` frames | Frames required for tracked-vehicle confirmation |

The accident-detector confidence is always limited to `0.08`-`0.25`, even if the dashboard slider is set higher.

### Vehicle movement

The vehicle center is compared with its position in the previous frame:

- Movement over 8 pixels is treated as moving.
- Movement of 8 pixels or less is treated as almost stopped.
- A vehicle only starts counting stopped frames after it has moved at least 10 previous frames.

### Accident evidence

The system creates accident evidence when at least one of these is true:

- The accident detector finds one or more valid `accident` boxes.
- The accident classifier gives the accident class at least 80% probability.

The evidence counter increases for an accident frame and resets to zero when evidence disappears.

If the latest classifier probability is lower than 80%, it also cancels the current accident-evidence streak.

### Strong accident condition

A strong accident currently requires:

- Accident-classifier probability of at least 90%
- At least 3 low-movement vehicle-center measurements

A non-strong detector/classifier evidence streak can also lead to snapshot preparation after its configured duration.

### Alert and confirmation

The dashboard shows an alert when:

- A tracked vehicle reaches the alert delay, or
- Strong accident evidence is held for the required accident streak.

Confirmation can occur when:

- A tracked vehicle reaches the confirmation delay
- Strong accident evidence reaches the strong-confirmation threshold
- Detector/classifier evidence reaches the detector snapshot threshold

Every confirmed incident snapshot is stored under `event_snapshots/<video-name>_<timestamp>/`.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- `pip`
- YOLOv8/Ultralytics dependencies
- Optional CUDA GPU for faster processing

## Setup

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Dashboard

From the project root:

```bash
python -m streamlit run dashboard.py
```

Open:

```text
http://localhost:8501
```

To choose another address or port:

```bash
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8507
```

For CPU-only laptops, the dashboard defaults to 416 px processing and YOLOv8n for vehicle detection. The benchmark machine (Intel i5-1334U, 16 GB RAM, Intel Iris Xe, CPU-only PyTorch) ran YOLOv8n around 28 FPS at 416 px and `accident_best.pt` around 8 FPS at 416 px. Overall dashboard speed will be lower because it runs vehicle tracking, accident detection, optional classification, and Streamlit rendering together; expect roughly 2-8 FPS rather than real-time 30 FPS. Use 640 or 960 px only when detail is more important than speed.

## Upload and Test a Video

1. Start the dashboard.
2. Upload a supported video.
3. Keep the detection confidence at `0.15` for an initial test.
4. Keep the alert delay at `10` and confirmation delay at `25`.
5. Click **Start video processing**.
6. Watch the vehicle counts and annotated frame.
7. Look for:
   - `ACCIDENT ALERT - waiting for confirmation`
   - `CONFIRMED ACCIDENT - SNAPSHOT SAVED`
8. Open the generated folder under `event_snapshots/` after processing.

An example video can be used from:

```text
traffic.mp4.mp4
```

## Brevo Email Alerts

Email fields are available directly in the dashboard. You can also set environment variables before launch.

### Windows PowerShell

```powershell
$env:BREVO_API_KEY = "your-brevo-api-key"
$env:BREVO_SENDER_EMAIL = "verified-sender@example.com"
$env:BREVO_RECIPIENT_EMAIL = "recipient@example.com"
python -m streamlit run dashboard.py
```

### macOS/Linux

```bash
export BREVO_API_KEY="your-brevo-api-key"
export BREVO_SENDER_EMAIL="verified-sender@example.com"
export BREVO_RECIPIENT_EMAIL="recipient@example.com"
python -m streamlit run dashboard.py
```

The sender address must be verified in Brevo. Use a Brevo API key, not an SMTP password. The dashboard also contains a **Test Brevo connection** button.

## Training the Accident Detector

The YOLO dataset is already configured in `accident_dataset.yaml` and is present under `datasets/accident/`.

Train a new detector:

```bash
python train_accident_model.py --model yolov8m.pt --epochs 150 --imgsz 960 --batch 8
```

Optional arguments include:

```text
--model
--epochs
--imgsz
--batch
--device
--dataset-root
--data
```



The training script creates YOLO runs under `runs/accident/` and copies the new best checkpoint to `accident_best.pt`. The default YOLOv8m base model has more capacity than YOLOv8s, and training enables cosine LR scheduling, mosaic/mixup augmentation, an extended patience window, and multi-scale training.

The accident dataset currently contains 415 accident label files (369 train and 46 validation). Several images do not have labels and the YAML declares classes that are not represented in the supplied label files. Detection quality will improve only when those dataset gaps are addressed; YOLO augmentations cannot replace missing or incorrect accident annotations.

## Training an Indian-Traffic Vehicle Detector

The dashboard prefers `yolov8s.pt` for vehicle detection. The accident model is separate and is not replaced by vehicle training.

For a complete custom six-class detector, the vehicle training configuration is in `vehicle_dataset.yaml`. Its classes are:

```text
0: auto-rickshaw
1: bicycle
2: car
3: motorcycle
4: bus
5: truck
```

Place your own traffic images and YOLO-format bounding-box labels in this layout:

```text
datasets/vehicles/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Each label file must have the same base filename as its image. Each annotated object uses a line in the format `class_id center_x center_y width height`, with coordinates normalized from 0 to 1. Annotate all target vehicles in each image, using the class IDs above. Include a variety of Indian road scenes, distances, lighting, and vehicle angles in both training and validation data. The current taxonomy counts small trucks as `truck`; add a separate class and relabel the dataset if they need their own count.

After adding and annotating the dataset, train the model with:

```powershell
python train_vehicle_model.py --epochs 100 --imgsz 960 --batch 8
```

The script saves training runs under `runs/vehicles/` and copies the best checkpoint to `vehicle_best.pt`, which the dashboard will load automatically. Use `--device 0` for a CUDA GPU or `--device cpu` to select the training device.

## Dataset and Class Names

The accident-detection dataset uses these classes:

```text
0: truck
1: accident
2: van
3: car
4: bike
5: bus
```

The YOLO labels use normalized bounding-box values:

```text
class_id center_x center_y width height
```

## Model Evaluation

Run the accident-model evaluation:

```bash
python evaluate_accident_model.py
```

This produces a performance report and plots under:

```text
reports/accident_model_evaluation/
```

The report includes:

- YOLO precision, recall, F1, mAP@0.50, and mAP@0.50:0.95
- Per-class detection results
- Image-level accident/no-accident metrics
- Binary confusion counts
- An image-level ROC curve and AUC

The separate general YOLO evaluator can be run with:

```bash
python evaluate_model.py --model accident_best.pt --data accident_dataset.yaml --name accident_eval --project runs/evaluation
```

## Tests

Run the main regression tests:

```bash
pytest -q tests/test_video_processor_snapshot.py tests/test_train_accident_model.py tests/test_evaluate_accident_model.py
```

## Troubleshooting

### Port 8501 is occupied

Start the dashboard on another port:

```bash
python -m streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8507
```

### No accident is detected

- Confirm `accident_best.pt` exists.
- Try clear accident footage with visible vehicle damage or collision scenes.
- Lower the dashboard detection confidence.
- Lower the frame delays while testing.
- Verify that the uploaded video is readable.
- Remember that an isolated detector result is not immediately confirmed.

### Too many false alerts

- Increase detection confidence.
- Increase the confirmation delay.
- Use clear, stable camera footage.
- Expect better results in conditions similar to the training dataset.

### No classifier status

This means the dashboard could not find a supported accident-classification checkpoint. The detector and motion logic can still run.

### No snapshot is saved

This can happen when the detector/classifier evidence does not pass the current streak or confirmation thresholds, or when no tracked vehicle reaches confirmation.

### Email is not sent

- Use a valid Brevo API key.
- Use a Brevo-verified sender address.
- Add at least one recipient.
- Select **Test Brevo connection** in the dashboard.

## Current Limitations

- Accident detection depends heavily on the quality and variety of training data.
- The classifier probability is updated only every third frame unless detector evidence triggers an immediate check.
- Vehicle speed is approximated from pixel movement and is not calibrated in real-world units.
- Stopped traffic at signals or congestion can create false movement-based evidence.
- Camera angle, weather, lighting, resolution, and video quality affect prediction accuracy.
- The system is designed as a prototype decision-support dashboard, not a replacement for emergency or traffic-control personnel.
